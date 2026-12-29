"""Model tests: shapes for every variant, causality, KV cache, tying, sampling, overfit."""

from __future__ import annotations

import pytest
import torch

from llm.model import GPT, GPTConfig, KVCache, sample_next

VARIANTS = {
    "baseline": {},
    "learned_pos": {"pos_emb": "learned"},
    "layernorm": {"norm": "layer"},
    "gelu_mlp": {"mlp": "gelu"},
    "gpt2_style": {"pos_emb": "learned", "norm": "layer", "mlp": "gelu", "bias": True},
    "gqa": {"n_kv_head": 2},
}


def tiny(**kw) -> GPTConfig:
    base = dict(vocab_size=97, block_size=32, n_layer=2, n_head=4, n_embd=32)
    base.update(kw)
    return GPTConfig(**base)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.mark.parametrize("name", VARIANTS)
def test_forward_shapes(name):
    m = GPT(tiny(**VARIANTS[name]))
    idx = torch.randint(0, 97, (3, 16))
    tgt = torch.randint(0, 97, (3, 16))  # independent of idx: tied embeddings favour copying idx
    logits, loss = m(idx, tgt)
    assert logits.shape == (3, 16, 97)
    assert loss.ndim == 0 and torch.isfinite(loss)
    # fresh init should predict roughly uniform: loss ~ ln(vocab)
    assert abs(loss.item() - torch.log(torch.tensor(97.0)).item()) < 0.5
    logits, loss = m(idx, last_only=True)
    assert logits.shape == (3, 1, 97) and loss is None


@pytest.mark.parametrize("name", VARIANTS)
def test_causality(name):
    m = GPT(tiny(**VARIANTS[name])).eval()
    idx = torch.randint(0, 97, (1, 20))
    base, _ = m(idx)
    t = 11
    idx2 = idx.clone()
    idx2[0, t] = (idx2[0, t] + 1) % 97
    out, _ = m(idx2)
    assert torch.allclose(base[0, :t], out[0, :t], atol=1e-5)  # past unaffected
    assert not torch.allclose(base[0, t:], out[0, t:], atol=1e-5)  # future affected


@pytest.mark.parametrize("name", VARIANTS)
def test_kv_cache_matches_full_recompute(name):
    m = GPT(tiny(**VARIANTS[name])).eval()
    idx = torch.randint(0, 97, (2, 24))
    full, _ = m(idx)
    cache = KVCache(m.cfg.n_layer, m.cfg.block_size)
    parts = []
    # prefill 10, then a 5-token chunk (exercises the offset mask), then 1 at a time
    for a, b in [(0, 10), (10, 15)] + [(i, i + 1) for i in range(15, 24)]:
        logits, _ = m(idx[:, a:b], kv_cache=cache)
        parts.append(logits)
    assert torch.allclose(torch.cat(parts, dim=1), full, atol=1e-5)


def test_generate_cache_equals_no_cache_greedy():
    m = GPT(tiny()).eval()
    prompt = torch.randint(0, 97, (1, 5))
    a = m.generate(prompt, 40, temperature=0, use_cache=True)  # runs past block_size=32
    b = m.generate(prompt, 40, temperature=0, use_cache=False)
    assert a.shape == (1, 45)
    # identical until the window first fills; afterwards the cached version
    # re-prefills from a half window, so only the pre-overflow part must match.
    assert torch.equal(a[:, :32], b[:, :32])


def test_weight_tying():
    m = GPT(tiny())
    assert m.lm_head.weight is m.transformer.wte.weight
    idx = torch.randint(0, 97, (2, 8))
    _, loss = m(idx, idx)
    loss.backward()
    assert m.transformer.wte.weight.grad is not None
    untied = GPT(tiny(tie_embeddings=False))
    assert untied.num_params() == m.num_params() + 97 * 32


def test_gpt2_param_count():
    # The canonical number for OpenAI GPT-2 small with tied embeddings.
    cfg = GPTConfig(vocab_size=50257, block_size=1024, n_layer=12, n_head=12, n_embd=768,
                    pos_emb="learned", norm="layer", mlp="gelu", bias=True)
    with torch.device("meta"):
        m = GPT(cfg)
    assert m.num_params() == 124_439_808


def test_swiglu_two_thirds_rule():
    g = GPT(tiny(n_embd=96, n_head=4, mlp="gelu"))
    s = GPT(tiny(n_embd=96, n_head=4, mlp="swiglu"))
    pg = sum(p.numel() for p in g.transformer.h[0].mlp.parameters())
    ps = sum(p.numel() for p in s.transformer.h[0].mlp.parameters())
    assert abs(ps - pg) / pg < 0.05


def test_gqa_reduces_kv_params():
    full = GPT(tiny())
    gqa = GPT(tiny(n_kv_head=1))
    assert gqa.num_params() < full.num_params()


def test_scaled_residual_init():
    m = GPT(tiny(n_layer=8, n_embd=128))
    std_proj = m.transformer.h[0].attn.c_proj.weight.std().item()
    std_fc = m.transformer.h[0].mlp.c_fc.weight.std().item()
    assert abs(std_fc - 0.02) < 0.003
    assert abs(std_proj - 0.02 / (2 * 8) ** 0.5) < 0.002


def test_optimizer_groups():
    m = GPT(tiny(bias=True, norm="layer"))
    opt = m.configure_optimizer(0.1, 1e-3, device_type="cpu")
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() < 2 for p in no_decay["params"])
    n = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n == m.num_params()


def test_flops_per_token():
    m = GPT(tiny())
    c = m.cfg
    assert m.flops_per_token(16) == 6 * m.num_params() + 12 * c.n_layer * c.n_head * c.head_dim * 16


def test_sampling():
    logits = torch.tensor([[1.0, 3.0, 2.0, -1.0]])
    assert sample_next(logits, temperature=0).item() == 1
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        assert sample_next(logits, top_k=1, generator=g).item() == 1
        assert sample_next(logits, top_p=0.01, generator=g).item() == 1
        assert sample_next(logits, top_k=2, generator=g).item() in (1, 2)
    # top_p=0.9 keeps tokens until 90% mass; the -1.0 logit token (p~1%) is cut
    seen = {sample_next(logits, top_p=0.9, generator=g).item() for _ in range(300)}
    assert 3 not in seen


def test_overfit_one_batch():
    m = GPT(tiny(n_layer=2, n_embd=64))
    idx = torch.randint(0, 97, (4, 32))
    opt = m.configure_optimizer(0.0, 3e-3, device_type="cpu")
    for _ in range(150):
        _, loss = m(idx[:, :-1], idx[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_ignore_index_masks_loss():
    m = GPT(tiny())
    idx = torch.randint(0, 97, (2, 8))
    tgt = idx.clone()
    tgt[:, :4] = -100
    _, masked = m(idx, tgt)
    logits, _ = m(idx)
    ref = torch.nn.functional.cross_entropy(logits[:, 4:].reshape(-1, 97), idx[:, 4:].reshape(-1))
    assert torch.allclose(masked, ref, atol=1e-5)
