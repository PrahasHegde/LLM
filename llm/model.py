"""Decoder-only transformer (GPT), written from scratch in PyTorch.

Architecture: pre-norm blocks ``x + attn(norm(x))`` then ``x + mlp(norm(x))``,
causal self-attention through ``F.scaled_dot_product_attention`` (FlashAttention /
memory-efficient kernels when available), tied input/output embeddings and
GPT-2-style scaled init for residual projections.

Every architectural choice studied in the ablation is a config switch:

* ``pos_emb``:   ``"rope"`` (rotary) or ``"learned"`` (absolute, GPT-2)
* ``norm``:      ``"rms"`` (RMSNorm) or ``"layer"`` (LayerNorm)
* ``mlp``:       ``"swiglu"`` or ``"gelu"``
* ``n_kv_head``: fewer key/value heads than query heads = grouped-query attention

``gpt2_style`` (learned + layer + gelu + biases) reproduces OpenAI GPT-2 exactly,
so the official GPT-2 weights load into this class for the evaluation baseline.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    """Model hyper-parameters. ``n_kv_head=None`` means standard multi-head attention."""

    vocab_size: int = 8192
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    n_kv_head: int | None = None
    pos_emb: Literal["rope", "learned"] = "rope"
    norm: Literal["rms", "layer"] = "rms"
    mlp: Literal["swiglu", "gelu"] = "swiglu"
    mlp_hidden: int | None = None  # default: 4d for GELU, ~8/3 d (multiple of 64) for SwiGLU
    bias: bool = False
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    extra: dict = field(default_factory=dict)  # free-form metadata, ignored by the model

    def __post_init__(self) -> None:
        if self.n_kv_head is None:
            self.n_kv_head = self.n_head
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_head % self.n_kv_head:
            raise ValueError("n_head must be divisible by n_kv_head")
        if self.pos_emb == "rope" and self.head_dim % 2:
            raise ValueError("RoPE needs an even head_dim")
        if self.mlp_hidden is None:
            if self.mlp == "gelu":
                self.mlp_hidden = 4 * self.n_embd
            else:  # 2/3 rule: same params as a 4d GELU MLP with 3 matrices instead of 2
                self.mlp_hidden = 64 * math.ceil(8 * self.n_embd / 3 / 64)

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------- layers
class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * g   (no mean-centering, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).type_as(x)


class LayerNorm(nn.Module):
    """LayerNorm with optional bias (GPT-2 uses a bias)."""

    def __init__(self, dim: int, bias: bool, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


def make_norm(cfg: GPTConfig) -> nn.Module:
    if cfg.norm == "rms":
        return RMSNorm(cfg.n_embd, cfg.norm_eps)
    return LayerNorm(cfg.n_embd, cfg.bias, cfg.norm_eps)


def rope_cache(seq_len: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables of shape (seq_len, head_dim/2): angle = pos * theta^(-2i/d)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (x1_i, x2_i) by the position angle. x: (B, H, T, D); cos/sin: (T, D/2).

    Uses the "rotate-half" layout: dimension i is paired with i + D/2.
    """
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d].float(), x[..., d:].float()
    out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.type_as(x)


class KVCache:
    """Pre-allocated key/value cache for incremental decoding.

    Allocated lazily on the first update so it inherits the dtype/device the
    attention actually produces (e.g. bf16 under autocast).
    """

    def __init__(self, n_layer: int, max_len: int) -> None:
        self.n_layer = n_layer
        self.max_len = max_len
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None
        self.pos = 0  # number of positions already stored

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, H, T, D = k.shape
        if self.k is None:
            shape = (self.n_layer, B, H, self.max_len, D)
            self.k = torch.zeros(shape, dtype=k.dtype, device=k.device)
            self.v = torch.zeros(shape, dtype=v.dtype, device=v.device)
        end = self.pos + T
        if end > self.max_len:
            raise RuntimeError("KV cache overflow")
        self.k[layer, :, :, self.pos : end] = k
        self.v[layer, :, :, self.pos : end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def reset(self) -> None:
        self.pos = 0


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.n_head, self.n_kv, self.hd = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        # fused q, k, v projection; k and v have n_kv_head heads (GQA)
        self.c_attn = nn.Linear(cfg.n_embd, (cfg.n_head + 2 * cfg.n_kv_head) * self.hd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj.RESIDUAL_PROJ = True  # type: ignore[attr-defined]

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor] | None,
        cache: KVCache | None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(
            [self.n_head * self.hd, self.n_kv * self.hd, self.n_kv * self.hd], dim=-1
        )
        q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)  # (B, H, T, D)
        k = k.view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_kv, self.hd).transpose(1, 2)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        past = cache.pos if cache is not None else 0
        if cache is not None:
            k, v = cache.update(self.layer_idx, k, v)
        if self.n_kv != self.n_head:  # share each kv head across a group of query heads
            rep = self.n_head // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        S = k.shape[2]
        if past == 0:
            mask, causal = None, True  # plain causal attention over the T new positions
        elif T == 1:
            mask, causal = None, False  # a single new query may see every cached key
        else:  # chunk after a prefix: query i sees keys 0 .. past + i
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
            causal = False
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=causal,
            dropout_p=self.cfg.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.kind = cfg.mlp
        h = cfg.mlp_hidden
        assert h is not None
        # SwiGLU: gate and up projections fused into one matmul
        self.c_fc = nn.Linear(cfg.n_embd, 2 * h if self.kind == "swiglu" else h, bias=cfg.bias)
        self.c_proj = nn.Linear(h, cfg.n_embd, bias=cfg.bias)
        self.c_proj.RESIDUAL_PROJ = True  # type: ignore[attr-defined]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c_fc(x)
        if self.kind == "swiglu":
            gate, up = h.chunk(2, dim=-1)
            h = F.silu(gate) * up
        else:
            h = F.gelu(h, approximate="tanh")  # GPT-2's GELU
        return self.c_proj(h)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.ln_1 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg, layer_idx)
        self.ln_2 = make_norm(cfg)
        self.mlp = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, rope, cache: KVCache | None) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln_1(x), rope, cache))
        x = x + self.drop(self.mlp(self.ln_2(x)))
        return x


# ------------------------------------------------------------------------------ model
class GPT(nn.Module):
    """GPT language model. ``forward(idx, targets)`` returns ``(logits, loss)``."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
                drop=nn.Dropout(cfg.dropout),
                h=nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)]),
                ln_f=make_norm(cfg),
            )
        )
        if cfg.pos_emb == "learned":
            self.transformer["wpe"] = nn.Embedding(cfg.block_size, cfg.n_embd)
        else:
            cos, sin = rope_cache(cfg.block_size, cfg.head_dim, cfg.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.transformer.wte.weight  # weight tying
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """N(0, 0.02); residual output projections scaled by 1/sqrt(2*n_layer) (GPT-2)."""
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "RESIDUAL_PROJ", False):
                std = 0.02 / math.sqrt(2 * self.cfg.n_layer)
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ---------------------------------------------------------------- accounting
    def num_params(self, non_embedding: bool = False) -> int:
        """Unique parameter count (tied weights counted once).

        ``non_embedding=True`` excludes token and position embeddings (the
        convention used by scaling-law papers).
        """
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wte.weight.numel()
            if "wpe" in self.transformer:
                n -= self.transformer.wpe.weight.numel()
        return n

    def flops_per_token(self, seq_len: int | None = None) -> float:
        """Training FLOPs per token (forward + backward), PaLM-style estimate.

        6 * N_matmul for the weight matmuls (2 forward + 4 backward per weight per
        token) plus 12 * L * H * D * T for the attention scores and weighted sum.
        N_matmul counts the tied embedding once because the lm_head matmul uses it;
        a learned position table is a lookup, not a matmul, so it is excluded.
        Causal masking is ignored (the standard convention), so this is an upper
        bound that matches how MFU is usually reported.
        """
        T = seq_len or self.cfg.block_size
        n = self.num_params()
        if "wpe" in self.transformer:
            n -= self.transformer.wpe.weight.numel()
        c = self.cfg
        return 6 * n + 12 * c.n_layer * c.n_head * c.head_dim * T

    def estimate_mfu(self, tokens_per_sec: float, peak_flops: float, seq_len: int | None = None) -> float:
        """Model FLOPs utilization = achieved FLOP/s / hardware peak FLOP/s."""
        return self.flops_per_token(seq_len) * tokens_per_sec / peak_flops

    # ------------------------------------------------------------------- forward
    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        last_only: bool = False,
        loss_reduction: str = "mean",
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the model.

        Args:
            idx: (B, T) token ids.
            targets: (B, T) next-token ids; ``-100`` positions are ignored (SFT masking).
            kv_cache: if given, ``idx`` continues the cached sequence.
            last_only: return logits for the last position only (generation).
            loss_reduction: ``"mean"`` over unmasked targets, or ``"sum"`` (0 when every target is masked:
                the trainer divides by the token count of the whole optimizer step).

        Returns:
            ``(logits, loss)``; loss is None without targets.
        """
        B, T = idx.shape
        start = kv_cache.pos if kv_cache is not None else 0
        if start + T > self.cfg.block_size:
            raise ValueError(f"sequence length {start + T} > block_size {self.cfg.block_size}")
        x = self.transformer.wte(idx)
        rope = None
        if self.cfg.pos_emb == "learned":
            pos = torch.arange(start, start + T, device=idx.device)
            x = x + self.transformer.wpe(pos)
        else:
            rope = (self.rope_cos[start : start + T], self.rope_sin[start : start + T])
        x = self.transformer.drop(x)
        for block in self.transformer.h:
            x = block(x, rope, kv_cache)
        if kv_cache is not None:
            kv_cache.pos += T
        x = self.transformer.ln_f(x)
        if last_only and targets is None:
            x = x[:, -1:, :]
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100,
                reduction=loss_reduction,
            )
        return logits, loss

    # ------------------------------------------------------------------ optimizer
    def configure_optimizer(
        self,
        weight_decay: float,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        device_type: str = "cuda",
    ) -> torch.optim.AdamW:
        """AdamW with two parameter groups: weight decay only on >=2D tensors
        (matmul weights and embeddings); none on norms' gains and biases."""
        params = {n: p for n, p in self.named_parameters() if p.requires_grad}
        decay = [p for p in params.values() if p.dim() >= 2]
        no_decay = [p for p in params.values() if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        use_fused = device_type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters
        extra = {"fused": True} if use_fused else {}
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, **extra)

    # ----------------------------------------------------------------- generation
    @torch.no_grad()
    def stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        use_cache: bool = True,
        stop_ids: set[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> Iterator[torch.Tensor]:
        """Yield sampled tokens one step at a time, shape (B,).

        ``temperature=0`` means greedy decoding. With ``use_cache`` the prompt is
        processed once (prefill) and every next step feeds a single token, so a
        step costs O(T) attention instead of O(T^2) for a full recompute.
        When the context window fills up, the cache is rebuilt from the most
        recent half window (RoPE/learned positions are absolute).
        """
        bs = self.cfg.block_size
        cache = KVCache(self.cfg.n_layer, bs) if use_cache else None
        seq = idx[:, -bs:]
        next_input = seq
        for _ in range(max_new_tokens):
            if cache is not None:
                if cache.pos + next_input.shape[1] > bs:  # window full: re-prefill
                    cache.reset()
                    next_input = seq[:, -(bs // 2):]
                logits, _ = self(next_input, kv_cache=cache, last_only=True)
            else:
                logits, _ = self(seq[:, -bs:], last_only=True)
            tok = sample_next(logits[:, -1, :], temperature, top_k, top_p, generator)
            yield tok
            if stop_ids is not None and tok.numel() == 1 and int(tok) in stop_ids:
                return
            seq = torch.cat([seq, tok[:, None]], dim=1)
            next_input = tok[:, None]

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, **kw) -> torch.Tensor:
        """Return ``idx`` extended by up to ``max_new_tokens`` sampled tokens."""
        out = [t[:, None] for t in self.stream(idx, max_new_tokens, **kw)]
        return torch.cat([idx] + out, dim=1) if out else idx

    # ------------------------------------------------------------------ GPT-2 load
    @classmethod
    def from_gpt2_state_dict(cls, sd: dict[str, torch.Tensor]) -> GPT:
        """Build GPT-2 124M from OpenAI's weights (HF ``model.safetensors`` layout).

        Used only as the evaluation baseline. HF stores GPT-2's linear layers as
        Conv1D with (in, out) weights, so those are transposed.
        """
        sd = {k.removeprefix("transformer."): v for k, v in sd.items()}
        n_layer = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("h."))
        n_embd = sd["wte.weight"].shape[1]
        cfg = GPTConfig(
            vocab_size=sd["wte.weight"].shape[0], block_size=sd["wpe.weight"].shape[0],
            n_layer=n_layer, n_head=n_embd // 64, n_embd=n_embd,
            pos_emb="learned", norm="layer", mlp="gelu", bias=True,
        )
        model = cls(cfg)
        own = model.state_dict()
        transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
        for k, v in sd.items():
            if k.endswith(".attn.bias") or k.endswith(".attn.masked_bias"):
                continue  # causal-mask buffers, not parameters
            target = "transformer." + k
            if any(k.endswith(t) for t in transposed):
                v = v.t()
            if own[target].shape != v.shape:
                raise ValueError(f"shape mismatch for {k}: {tuple(v.shape)} vs {tuple(own[target].shape)}")
            with torch.no_grad():
                own[target].copy_(v)
        return model


def sample_next(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample next-token ids from (B, V) logits.

    * ``temperature=0``: greedy (argmax).
    * ``top_k``: keep the k most likely tokens.
    * ``top_p``: keep the smallest set whose probability mass reaches p (nucleus).
    """
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits.float() / temperature
    if top_k is not None and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = sorted_logits.softmax(dim=-1)
        # drop a token if the mass *before* it already reaches top_p (always keeps the top-1)
        drop = probs.cumsum(dim=-1) - probs >= top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)
