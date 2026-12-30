"""Training loop: presets, LR schedule, AMP, grad accumulation, DDP, exact resume, cost control.

Everything the CLI (``scripts/train.py``) does lives here so it can be tested.

Cost model: the run is billed for wall-clock time of the *process* (setup and
compilation included), so ``elapsed`` is measured from :data:`PROCESS_START` and
accumulated across resumed sessions via the checkpoint. ``--max_budget_usd``
caps the cumulative estimated cost of the run; ``--max_hours`` caps this session.
When either limit (or SIGTERM / Ctrl-C) is hit, the trainer finishes the current
step, writes ``last.pt`` and exits cleanly; ``--resume`` continues bit-exactly.
"""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import json
import math
import os
import random
import shutil
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from llm.data import TokenLoader, list_shards
from llm.model import GPT, GPTConfig

PROCESS_START = time.time()

# Dense bf16/fp16 tensor-core peak FLOP/s used for MFU. Substring match on the device name.
# The laptop figure is an estimate (20 SMs x 512 FLOP/clk x ~1.5 GHz, fp32 accumulate);
# override with --peak_flops when a better number is known.
PEAK_FLOPS = {
    "H100": 989e12,
    "A100": 312e12,
    "L40S": 362e12,
    "A10G": 70e12,
    "A10": 125e12,
    "L4": 121e12,
    "RTX 3050 Ti Laptop": 15e12,
}


@dataclass
class TrainConfig:
    """All knobs of a training run. Presets override a subset; CLI flags override presets."""

    # data / io
    data_dir: str = "data/tinystories"
    train_split: str = "train"
    val_split: str = "val"
    out_dir: str = "checkpoints/run"
    init_from: str = "scratch"  # scratch | resume | <path.pt> | hf:<repo>/<file.pt>
    # model (vocab_size is taken from data_dir/meta.json when present)
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    n_kv_head: int | None = None
    block_size: int = 512
    pos_emb: str = "rope"
    norm: str = "rms"
    mlp: str = "swiglu"
    dropout: float = 0.0
    bias: bool = False
    # optimisation
    micro_batch_size: int = 16
    total_batch_tokens: int = 65_536  # per optimizer step, across ranks and accumulation
    max_steps: int = 2000
    max_tokens: float = 0.0  # if > 0, overrides max_steps (= max_tokens / total_batch_tokens)
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    seed: int = 1337
    # systems
    device: str = "auto"  # auto | cpu | cuda
    dtype: str = "auto"  # auto | bf16 | fp16 | fp32
    compile: bool = False
    # eval / logging
    eval_interval: int = 250
    eval_iters: int = 20
    log_interval: int = 10
    sample_tokens: int = 64  # sample generated at each eval (0 disables)
    sample_prompt: str = "Once upon a time"
    wandb_project: str = ""
    run_name: str = ""
    # checkpointing / cost
    ckpt_interval_minutes: float = 30.0
    hub_repo: str = ""  # push checkpoints here (private model repo) if set
    gpu_price_per_hour: float = 1.68
    max_budget_usd: float = 0.0  # 0 = no limit; cumulative over resumed sessions
    max_hours: float = 0.0  # 0 = no limit; this session's wall-clock
    stop_after_steps: int = 0  # > 0: save and exit after this many steps in this session (resume tests)
    budget_remaining_usd: float = 50.0  # project budget left, for the smoke-test report
    smoke_minutes: float = 0.0  # > 0: train this long, print a cost projection, exit
    hellaswag_every_tokens: float = 0.0  # > 0: HellaSwag acc_norm every this many training tokens
    hellaswag_limit: int = 0  # examples per HellaSwag eval (0 = all 10,042)
    hellaswag_file: str = ""  # local .jsonl instead of the HF Hub copy (tests, offline)
    peak_flops: float = 0.0  # 0 = look up from the GPU name

    def model_config(self, vocab_size: int) -> GPTConfig:
        return GPTConfig(
            vocab_size=vocab_size, block_size=self.block_size, n_layer=self.n_layer,
            n_head=self.n_head, n_embd=self.n_embd, n_kv_head=self.n_kv_head,
            pos_emb=self.pos_emb, norm=self.norm, mlp=self.mlp, bias=self.bias,  # type: ignore[arg-type]
            dropout=self.dropout,
        )


PRESETS: dict[str, dict[str, Any]] = {
    # ~1 minute on a laptop CPU: proves the whole loop end to end.
    "debug": dict(
        device="cpu", n_layer=2, n_head=2, n_embd=64, block_size=64, micro_batch_size=8,
        total_batch_tokens=1024, max_steps=60, warmup_steps=10, lr=3e-3, eval_interval=20,
        eval_iters=4, log_interval=5, sample_tokens=24, out_dir="checkpoints/debug", gpu_price_per_hour=0.0,
    ),
    # Tier 1: ~14M params on TinyStories, sized for a 4 GB laptop GPU.
    "laptop_small": dict(
        n_layer=6, n_head=6, n_embd=384, block_size=512, micro_batch_size=16,
        total_batch_tokens=65_536, max_steps=5000, warmup_steps=200, lr=1e-3,
        eval_interval=250, out_dir="checkpoints/laptop_small", gpu_price_per_hour=0.0,
    ),
    # Ablations: ~10M params, short fixed budget; ablate.py changes one field per variant.
    # 8000 x 32,768 = 262M tokens (~26 tokens/param, past Chinchilla-optimal for 10M params);
    # measured 138k tok/s compiled in WSL -> ~33 min per run, 12 runs (6 variants x 2 seeds) ~6.6 h.
    "ablation": dict(
        n_layer=6, n_head=4, n_embd=320, block_size=256, micro_batch_size=32,
        total_batch_tokens=32_768, max_steps=8000, warmup_steps=200, lr=1e-3,
        eval_interval=250, eval_iters=40, sample_tokens=0, out_dir="checkpoints/ablation", gpu_price_per_hour=0.0,
    ),
    # Tier 2: GPT-2-small shape on FineWeb-Edu, ~0.5M tokens per step.
    "gpt2_124m": dict(
        data_dir="data/fineweb", n_layer=12, n_head=12, n_embd=768, block_size=1024,
        micro_batch_size=32, total_batch_tokens=524_288, max_tokens=2.5e9, warmup_steps=300,
        lr=6e-4, eval_interval=250, eval_iters=20, compile=True, sample_prompt="The meaning of",
        hellaswag_every_tokens=250e6, out_dir="checkpoints/gpt2_124m",
    ),
    # Tier 3: SFT on top of a Tier 2 checkpoint (pass --init_from).
    "sft": dict(
        data_dir="data/sft", train_split="sft_train", val_split="sft_val", init_from="",
        micro_batch_size=16, total_batch_tokens=65_536, max_steps=1000, warmup_steps=50,
        lr=5e-5, min_lr_ratio=0.0, weight_decay=0.0, eval_interval=100, sample_tokens=0,
        out_dir="checkpoints/sft",
    ),
}

MODEL_FIELDS = ("n_layer", "n_head", "n_embd", "n_kv_head", "block_size", "pos_emb", "norm", "mlp", "bias")


def make_config(preset: str | None = None, **overrides: Any) -> TrainConfig:
    """Defaults <- preset <- overrides."""
    kw: dict[str, Any] = dict(PRESETS[preset]) if preset else {}
    kw.update({k: v for k, v in overrides.items() if v is not None})
    return TrainConfig(**kw)


def lr_at(step: int, max_steps: int, lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    """Linear warmup to ``lr`` over ``warmup_steps``, then cosine decay to ``lr * min_lr_ratio``."""
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return lr * min_lr_ratio
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr * (min_lr_ratio + (1.0 - min_lr_ratio) * coeff)


def peak_flops_for(device: torch.device, override: float = 0.0) -> float:
    """Peak FLOP/s of the device for MFU (0 if unknown, e.g. CPU)."""
    if override > 0:
        return override
    if device.type != "cuda":
        return 0.0
    name = torch.cuda.get_device_name(device)
    for key, flops in PEAK_FLOPS.items():
        if key in name:
            return flops
    return 0.0


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "auto":
        if device.type != "cuda":
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def mask_files(shards: list[Path]) -> list[Path] | None:
    """SFT loss masks live next to the token files as ``<name>_mask.bin``."""
    masks = [s.with_name(s.stem + "_mask.bin") for s in shards]
    if all(m.exists() for m in masks):
        return masks
    return None


def load_meta(data_dir: str) -> dict:
    p = Path(data_dir) / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def resolve_checkpoint_path(spec: str) -> Path:
    """Local path, or ``hf:<user>/<repo>/<file>`` downloaded from the Hub."""
    if spec.startswith("hf:"):
        from huggingface_hub import hf_hub_download

        repo_and_file = spec[3:]
        user, repo, filename = repo_and_file.split("/", 2)
        return Path(hf_hub_download(f"{user}/{repo}", filename))
    return Path(spec)


# ----------------------------------------------------------------------- checkpointing
def rng_state() -> dict[str, Any]:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict[str, Any]) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def atomic_save(obj: Any, path: Path) -> None:
    """``torch.save`` to a temp file then rename: a crash never leaves a half-written checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class HubPusher:
    """Uploads files to a private HF model repo in a background thread (GPU keeps training)."""

    def __init__(self, repo: str) -> None:
        from huggingface_hub import HfApi

        self.api, self.repo = HfApi(), repo
        self.api.create_repo(repo, private=True, exist_ok=True)
        self._thread: threading.Thread | None = None

    def push(self, files: list[Path], message: str) -> None:
        self.wait()  # never two uploads at once; the previous one is usually long done

        def run() -> None:
            for f in files:
                try:
                    self.api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name, repo_id=self.repo,
                                         commit_message=message)
                except Exception as e:  # network trouble must not kill a paid run
                    print(f"[hub] upload of {f.name} failed: {e}")

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None


# ---------------------------------------------------------------------------- trainer
@dataclass
class StepLog:
    step: int
    tokens: int
    loss: float
    lr: float
    grad_norm: float
    dt_ms: float
    tok_per_s: float
    mfu: float
    peak_mem_gb: float
    elapsed_h: float
    est_cost_usd: float
    val_loss: float = float("nan")
    hellaswag: float = float("nan")


@dataclass
class TrainResult:
    step: int
    stop_reason: str
    last_val_loss: float
    best_val_loss: float
    history: list[StepLog] = field(default_factory=list)
    smoke_report: dict | None = None


class Trainer:
    """Owns model, optimizer, data and state for one run. ``run()`` trains until done or stopped.

    Args:
        cfg: run configuration.
        on_step: optional hook ``f(trainer, step)`` called after every optimizer step
            (tests use it to simulate a preemption via :meth:`request_stop`).
    """

    def __init__(self, cfg: TrainConfig, on_step: Callable[[Trainer, int], None] | None = None) -> None:
        self.cfg = cfg
        self.on_step = on_step
        self._stop_reason = ""
        self._setup_distributed()
        self.out = Path(cfg.out_dir)
        if self.master:
            self.out.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(cfg.seed + self.rank)
        random.seed(cfg.seed + self.rank)
        np.random.seed(cfg.seed + self.rank)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.ptdtype = resolve_dtype(cfg.dtype, self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.ptdtype == torch.float16)

        # ---- model (scratch / resume / init_from)
        self.meta = load_meta(cfg.data_dir)
        ckpt: dict | None = None
        if not cfg.init_from:
            raise ValueError("this preset needs --init_from <checkpoint.pt | hf:user/repo/file.pt>")
        if cfg.init_from == "resume":
            ckpt = torch.load(self.out / "last.pt", map_location="cpu", weights_only=False)
            mcfg = GPTConfig(**ckpt["model_config"])
        elif cfg.init_from == "scratch":
            mcfg = cfg.model_config(int(self.meta.get("vocab_size", 8192)))
        else:  # fine-tune from another run's weights (SFT): architecture comes from the checkpoint
            src = torch.load(resolve_checkpoint_path(cfg.init_from), map_location="cpu", weights_only=False)
            mcfg = GPTConfig(**src["model_config"])
            mcfg.dropout = cfg.dropout
        if "vocab_size" in self.meta and self.meta["vocab_size"] != mcfg.vocab_size:
            raise ValueError(f"data vocab {self.meta['vocab_size']} != model vocab {mcfg.vocab_size}")
        self.model_cfg = mcfg
        self.raw_model = GPT(mcfg).to(self.device)
        if cfg.init_from not in ("scratch", "resume"):
            self.raw_model.load_state_dict(src["model"])
            del src

        self.optimizer = self.raw_model.configure_optimizer(
            cfg.weight_decay, cfg.lr, (cfg.beta1, cfg.beta2), device_type=self.device.type
        )
        self.model: torch.nn.Module = self.raw_model
        if cfg.compile:
            if os.name == "nt":
                print("[warn] torch.compile needs Triton (Linux); running eagerly")
            else:
                self.model = torch.compile(self.model)  # type: ignore[assignment]
        if self.ddp:
            self.model = DDP(self.model, device_ids=[self.local_rank] if self.device.type == "cuda" else None)

        # ---- batch geometry
        per_micro = cfg.micro_batch_size * mcfg.block_size * self.world
        if cfg.total_batch_tokens % per_micro:
            raise ValueError(f"total_batch_tokens {cfg.total_batch_tokens} not divisible by "
                             f"micro_batch_size*block_size*world = {per_micro}")
        self.grad_accum = cfg.total_batch_tokens // per_micro
        self.max_steps = int(cfg.max_tokens // cfg.total_batch_tokens) if cfg.max_tokens > 0 else cfg.max_steps

        # ---- data
        train_shards = list_shards(cfg.data_dir, cfg.train_split)
        val_shards = list_shards(cfg.data_dir, cfg.val_split)
        self.train_loader = TokenLoader(train_shards, cfg.micro_batch_size, mcfg.block_size, self.rank,
                                        self.world, self.device, mask_shards=mask_files(train_shards))
        self.val_shards, self.val_masks = val_shards, mask_files(val_shards)

        # ---- state
        self.step = 0
        self.best_val = float("inf")
        self.prior_seconds = 0.0  # paid seconds of earlier sessions of this run
        if ckpt is not None:
            self.raw_model.load_state_dict(ckpt["model"])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            if ckpt.get("scaler"):
                self.scaler.load_state_dict(ckpt["scaler"])
            self.train_loader.load_state_dict(ckpt["loader"])
            self.step = ckpt["step"]
            self.best_val = ckpt["best_val_loss"]
            self.prior_seconds = ckpt["elapsed_seconds"]
            if ckpt.get("rng") and self.rank == 0:
                set_rng_state(ckpt["rng"])
            if self.master:
                print(f"resumed from {self.out / 'last.pt'} at step {self.step}")
            del ckpt

        self.peak = peak_flops_for(self.device, cfg.peak_flops)
        self.flops_per_token = self.raw_model.flops_per_token()
        self.hub = HubPusher(cfg.hub_repo) if cfg.hub_repo and self.master else None
        self.tokenizer = self._load_tokenizer()
        self._hellaswag: list[dict] | None = None
        self._wandb = self._init_wandb()

    # ------------------------------------------------------------------ setup helpers
    def autocast(self) -> contextlib.AbstractContextManager:
        """Mixed-precision context (a fresh one per use; no-op in fp32)."""
        if self.ptdtype == torch.float32:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.ptdtype)

    def _setup_distributed(self) -> None:
        self.ddp = int(os.environ.get("RANK", -1)) != -1
        if self.ddp:
            self.rank = int(os.environ["RANK"])
            self.local_rank = int(os.environ["LOCAL_RANK"])
            self.world = int(os.environ["WORLD_SIZE"])
            use_cuda = torch.cuda.is_available() and self.cfg.device != "cpu"
            dist.init_process_group(backend="nccl" if use_cuda else "gloo")
            if use_cuda:
                self.device = torch.device(f"cuda:{self.local_rank}")
                torch.cuda.set_device(self.device)
            else:
                self.device = torch.device("cpu")
        else:
            self.rank, self.local_rank, self.world = 0, 0, 1
            dev = self.cfg.device
            if dev == "auto":
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = torch.device(dev)
        self.master = self.rank == 0

    def _load_tokenizer(self) -> Any:
        """The data's tokenizer (needed for samples and HellaSwag); copied next to the checkpoints."""
        p = Path(self.cfg.data_dir) / "tokenizer.json"
        if not p.exists():
            return None
        if self.master:
            shutil.copyfile(p, self.out / "tokenizer.json")
        if not (self.cfg.sample_tokens > 0 or self.cfg.hellaswag_every_tokens > 0):
            return None
        from llm.bpe import Tokenizer

        return Tokenizer.load(p)

    def _init_wandb(self) -> Any:
        if not (self.master and self.cfg.wandb_project):
            return None
        try:
            import wandb
        except ImportError:
            print("[warn] wandb not installed; logging to CSV only")
            return None
        return wandb.init(project=self.cfg.wandb_project, name=self.cfg.run_name or None,
                          config=dataclasses.asdict(self.cfg), resume="allow")

    # ------------------------------------------------------------------ accounting
    def elapsed_seconds(self) -> float:
        """Paid wall-clock seconds of this run, all sessions."""
        return self.prior_seconds + (time.time() - PROCESS_START)

    def cost_usd(self, seconds: float | None = None) -> float:
        s = self.elapsed_seconds() if seconds is None else seconds
        return s / 3600 * self.cfg.gpu_price_per_hour * self.world

    def request_stop(self, reason: str) -> None:
        """Ask the loop to save and exit after the current step (signal-safe)."""
        if not self._stop_reason:
            self._stop_reason = reason

    def _limit_reason(self, step_seconds: float) -> str:
        """Would one more step (plus a checkpoint) cross a limit? Leave 2 steps of headroom."""
        headroom = 2 * step_seconds
        if self.cfg.max_hours > 0 and (time.time() - PROCESS_START + headroom) / 3600 >= self.cfg.max_hours:
            return "max_hours"
        if self.cfg.max_budget_usd > 0 and self.cost_usd(self.elapsed_seconds() + headroom) >= self.cfg.max_budget_usd:
            return "max_budget_usd"
        return ""

    def _sync_flag(self, flag: bool) -> bool:
        """All ranks must agree on stop/save decisions; rank 0 decides."""
        if not self.ddp:
            return flag
        t = torch.tensor([int(flag)], device=self.device)
        dist.broadcast(t, src=0)
        return bool(t.item())

    # ------------------------------------------------------------------ eval / ckpt
    @torch.no_grad()
    def evaluate(self) -> float:
        """Mean loss over ``eval_iters`` batches from the start of the val split (same batches every time)."""
        self.model.eval()
        loader = TokenLoader(self.val_shards, self.cfg.micro_batch_size, self.model_cfg.block_size,
                             self.rank, self.world, self.device, mask_shards=self.val_masks)
        # token-weighted like train_step: fully masked SFT batches add nothing instead of NaN
        stats = torch.zeros(2, device=self.device)  # (summed loss, trained tokens)
        for _ in range(self.cfg.eval_iters):
            x, y = loader.next_batch()
            with self.autocast():
                _, loss = self.model(x, y, loss_reduction="sum")
            stats[0] += loss.float()
            stats[1] += (y != -100).sum()
        if self.ddp:
            dist.all_reduce(stats)  # SUM: Gloo (CPU DDP) has no AVG
        self.model.train()
        return float(stats[0] / stats[1].clamp(min=1.0))

    def _hellaswag_due(self) -> bool:
        """True when this step crossed a multiple of ``hellaswag_every_tokens`` (or is the last step)."""
        every = self.cfg.hellaswag_every_tokens
        if every <= 0 or self.tokenizer is None:
            return False
        tbt = self.cfg.total_batch_tokens
        crossed = (self.step * tbt) // every > ((self.step - 1) * tbt) // every
        return bool(crossed or self.step == self.max_steps)

    def run_hellaswag(self) -> float:
        """HellaSwag acc_norm, examples split across DDP ranks; logged as its own CSV row."""
        from llm.evaluate import hellaswag_eval, load_hellaswag

        if self._hellaswag is None:
            self._hellaswag = load_hellaswag(self.cfg.hellaswag_file or None, self.cfg.hellaswag_limit)
        t0 = time.time()
        r = hellaswag_eval(self.raw_model, self.tokenizer, self._hellaswag, self.device, rank=self.rank,
                           world=self.world)
        counts = torch.tensor([r["correct_norm"], r["n"]], device=self.device, dtype=torch.float64)
        if self.ddp:
            dist.all_reduce(counts)
        acc = float(counts[0] / counts[1])
        tokens = self.step * self.cfg.total_batch_tokens
        if self.master:
            print(f"step {self.step:>6} | HellaSwag acc_norm {acc:.4f} (n={int(counts[1])}, "
                  f"{tokens/1e6:,.0f}M tokens) | {time.time() - t0:.1f}s")
        self._log(StepLog(self.step, tokens, *[float("nan")] * 7, elapsed_h=self.elapsed_seconds() / 3600,
                          est_cost_usd=self.cost_usd(), hellaswag=acc))
        return acc

    @torch.no_grad()
    def sample(self) -> str:
        if self.tokenizer is None:
            return ""
        tok = self.tokenizer
        ids = [tok.eot_id] + tok.encode_ordinary(self.cfg.sample_prompt)
        g = torch.Generator(device=self.device).manual_seed(0)  # own RNG: training RNG untouched
        self.raw_model.eval()
        with self.autocast():
            out = self.raw_model.generate(torch.tensor([ids], device=self.device), self.cfg.sample_tokens,
                                          temperature=0.8, top_k=50, generator=g)
        self.raw_model.train()
        return tok.decode(out[0, 1:].tolist())

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler.is_enabled() else None,
            "loader": self.train_loader.state_dict(),
            "rng": rng_state(),
            "step": self.step,
            "best_val_loss": self.best_val,
            "elapsed_seconds": self.elapsed_seconds(),
            "model_config": self.model_cfg.to_dict(),
            "train_config": dataclasses.asdict(self.cfg),
            "tokens_seen": self.step * self.cfg.total_batch_tokens,
        }

    def save_last(self) -> None:
        if not self.master:
            return
        if self.hub is not None:
            self.hub.wait()  # don't overwrite a file that is being uploaded
        atomic_save(self.checkpoint_state(), self.out / "last.pt")
        (self.out / "config.json").write_text(json.dumps({"model": self.model_cfg.to_dict(),
                                                          "train": dataclasses.asdict(self.cfg)}, indent=2))
        if self.hub is not None:
            files = [self.out / n for n in ("last.pt", "best.pt", "config.json", "log.csv", "tokenizer.json")]
            self.hub.push([f for f in files if f.exists()], f"step {self.step}")

    def save_best(self, val_loss: float) -> None:
        if not self.master:
            return
        if self.hub is not None:
            self.hub.wait()
        atomic_save({"model": self.raw_model.state_dict(), "model_config": self.model_cfg.to_dict(),
                     "train_config": dataclasses.asdict(self.cfg),
                     "step": self.step, "val_loss": val_loss,
                     "tokens_seen": self.step * self.cfg.total_batch_tokens}, self.out / "best.pt")

    # ------------------------------------------------------------------ logging
    def _log(self, row: StepLog) -> None:
        if not self.master:
            return
        path = self.out / "log.csv"
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow([fl.name for fl in dataclasses.fields(StepLog)])
            w.writerow([round(v, 6) if isinstance(v, float) else v for v in dataclasses.astuple(row)])
        if self._wandb is not None:
            self._wandb.log({k: v for k, v in dataclasses.asdict(row).items() if not math.isnan(v)}, step=row.step)

    # ------------------------------------------------------------------ main loop
    def train_step(self) -> tuple[float, float]:
        """One optimizer step over ``grad_accum`` micro-batches; returns (mean loss, grad norm)."""
        cfg = self.cfg
        lr = lr_at(self.step, self.max_steps, cfg.lr, cfg.warmup_steps, cfg.min_lr_ratio)
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        # Average over every trained token of the step (all micro-batches, all ranks), not a mean of
        # per-micro-batch means: with SFT masks a micro-batch can hold few or zero trained tokens
        # (0/0 = NaN), and a mean of means would over-weight sparse batches. Unmasked data: identical.
        batches = [self.train_loader.next_batch() for _ in range(self.grad_accum)]
        n_tok = sum((y != -100).sum() for _, y in batches).float()
        if self.ddp:
            dist.all_reduce(n_tok)
        # DDP averages gradients over ranks, so scale by world to get sum / global token count
        denom = n_tok.clamp(min=1.0) / self.world
        loss_acc = torch.zeros((), device=self.device)
        for micro, (x, y) in enumerate(batches):
            last = micro == self.grad_accum - 1
            # Skip the DDP gradient all-reduce on all but the last micro-batch.
            sync = self.model.no_sync() if (self.ddp and not last) else contextlib.nullcontext()
            with sync:
                with self.autocast():
                    _, loss = self.model(x, y, loss_reduction="sum")
                loss = loss / denom
                loss_acc += loss.detach()
                self.scaler.scale(loss).backward()
        if self.ddp:
            dist.all_reduce(loss_acc)
            loss_acc /= self.world
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), cfg.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.step += 1
        return float(loss_acc), float(norm)

    def run(self) -> TrainResult:
        cfg = self.cfg
        if self.master:
            n = self.raw_model.num_params()
            print(f"model: {n/1e6:.2f}M params ({self.raw_model.num_params(True)/1e6:.2f}M non-embedding) | "
                  f"device {self.device} {self.ptdtype} x{self.world} | grad_accum {self.grad_accum} | "
                  f"{cfg.total_batch_tokens:,} tok/step | max_steps {self.max_steps:,} "
                  f"({self.max_steps * cfg.total_batch_tokens / 1e6:,.1f}M tokens)")
        old_handlers = self._install_signal_handlers()
        history: list[StepLog] = []
        last_val = float("nan")
        last_ckpt = time.time()
        session_start_step = self.step
        step_times: list[float] = []
        smoke_t0: float | None = None
        smoke_tokens0 = 0
        eval_seconds = 0.0
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        try:
            while True:
                # ---- eval (also at step 0: initial loss should be ~ln(vocab))
                if self.step % cfg.eval_interval == 0 or self.step == self.max_steps:
                    te = time.time()
                    last_val = self.evaluate()
                    eval_seconds = time.time() - te
                    improved = last_val < self.best_val
                    if improved:
                        self.best_val = last_val
                        if self.step > 0:
                            self.save_best(last_val)
                    if self.master:
                        print(f"step {self.step:>6} | val loss {last_val:.4f} | ppl {math.exp(min(last_val, 20)):.2f}"
                              f"{' (best)' if improved else ''} | eval {eval_seconds:.1f}s")
                        if s := self.sample():
                            print(f"  sample: {s!r}")
                    self._log(StepLog(self.step, self.step * cfg.total_batch_tokens, *[float("nan")] * 7,
                                      elapsed_h=self.elapsed_seconds() / 3600, est_cost_usd=self.cost_usd(),
                                      val_loss=last_val))
                if self.step >= self.max_steps:
                    self._stop_reason = self._stop_reason or "done"
                    break

                # ---- one optimizer step
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                t0 = time.perf_counter()
                loss, norm = self.train_step()
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                dt = max(time.perf_counter() - t0, 1e-9)  # time.time() ticks ~16 ms on Windows
                if not math.isfinite(loss):
                    raise FloatingPointError(f"loss is {loss} at step {self.step}")
                step_times.append(dt)
                if self.on_step is not None:
                    self.on_step(self, self.step)
                if self._hellaswag_due():
                    self.run_hellaswag()

                if self.step % cfg.log_interval == 0 and self.master:
                    tps = cfg.total_batch_tokens / dt
                    mfu = self.flops_per_token * tps / self.world / self.peak if self.peak else 0.0
                    mem = torch.cuda.max_memory_allocated(self.device) / 1e9 if self.device.type == "cuda" else 0.0
                    row = StepLog(self.step, self.step * cfg.total_batch_tokens, loss,
                                  self.optimizer.param_groups[0]["lr"], norm, dt * 1000, tps, mfu, mem,
                                  self.elapsed_seconds() / 3600, self.cost_usd())
                    history.append(row)
                    self._log(row)
                    print(f"step {self.step:>6} | loss {loss:.4f} | lr {row.lr:.2e} | norm {norm:.2f} | "
                          f"{dt*1000:.0f} ms | {tps:,.0f} tok/s | MFU {mfu*100:.1f}% | mem {mem:.2f} GB | "
                          f"${row.est_cost_usd:.2f}")

                # ---- smoke test: measure after the first steps (compile/warmup), then project
                if cfg.smoke_minutes > 0:
                    if smoke_t0 is None and len(step_times) >= 5:
                        smoke_t0, smoke_tokens0 = time.time(), self.step
                    if smoke_t0 is not None and time.time() - smoke_t0 >= cfg.smoke_minutes * 60:
                        report = self._smoke_report(smoke_t0, smoke_tokens0, eval_seconds)
                        return TrainResult(self.step, "smoke", last_val, self.best_val, history, report)

                # ---- stop / checkpoint decisions (rank 0 decides, all ranks follow)
                reason = self._stop_reason or self._limit_reason(float(np.mean(step_times[-20:])))
                if not reason and cfg.stop_after_steps and self.step - session_start_step >= cfg.stop_after_steps:
                    reason = "stop_after_steps"
                stop = self._sync_flag(bool(reason))
                due = (time.time() - last_ckpt) / 60 >= cfg.ckpt_interval_minutes
                if stop:
                    self._stop_reason = reason or "stop requested by rank 0"
                    break
                if self._sync_flag(due):
                    self.save_last()
                    last_ckpt = time.time()
            self.save_last()
            if self.master:
                print(f"stopped at step {self.step}: {self._stop_reason} | elapsed "
                      f"{self.elapsed_seconds()/3600:.3f} h | est ${self.cost_usd():.2f} | "
                      f"checkpoint {self.out / 'last.pt'}")
                if self.hub is not None:
                    print("[hub] waiting for upload to finish ...")
                    self.hub.wait()
            return TrainResult(self.step, self._stop_reason, last_val, self.best_val, history)
        finally:
            self._restore_signal_handlers(old_handlers)
            if self._wandb is not None:
                self._wandb.finish()

    def _smoke_report(self, t0: float, step0: int, eval_seconds: float) -> dict:
        cfg = self.cfg
        secs = time.time() - t0
        steps = self.step - step0
        step_s = secs / max(1, steps)
        tps = steps * cfg.total_batch_tokens / secs
        mfu = self.flops_per_token * tps / self.world / self.peak if self.peak else 0.0
        n_evals = self.max_steps // cfg.eval_interval + 1
        hours = (self.max_steps * step_s + n_evals * eval_seconds) / 3600
        cost = hours * cfg.gpu_price_per_hour * self.world
        mem = torch.cuda.max_memory_allocated(self.device) / 1e9 if self.device.type == "cuda" else 0.0
        rep = {
            "tokens_per_s": round(tps), "mfu": round(mfu, 4), "step_seconds": round(step_s, 3),
            "peak_mem_gb": round(mem, 2), "max_steps": self.max_steps, "est_hours": round(hours, 2),
            "est_cost_usd": round(cost, 2), "smoke_cost_usd": round(self.cost_usd(), 2),
            "budget_remaining_usd": cfg.budget_remaining_usd,
            "remaining_after_run_usd": round(cfg.budget_remaining_usd - self.cost_usd() - cost, 2),
            "within_max_budget": cfg.max_budget_usd <= 0 or cost <= cfg.max_budget_usd,
        }
        if self.master:
            print("\n========== SMOKE TEST REPORT ==========")
            print(f"tokens/s           {tps:,.0f} ({self.world} GPU)")
            print(f"MFU                {mfu*100:.1f}% (peak {self.peak/1e12:.0f} TFLOP/s)")
            print(f"step time          {step_s:.2f} s ({cfg.total_batch_tokens:,} tokens)")
            print(f"peak memory        {mem:.1f} GB")
            print(f"full run           {self.max_steps:,} steps -> {hours:.2f} h (incl. {n_evals} evals)")
            print(f"estimated cost     ${cost:.2f} at ${cfg.gpu_price_per_hour}/h x {self.world}")
            print(f"smoke test so far  ${self.cost_usd():.2f}")
            print(f"budget remaining   ${cfg.budget_remaining_usd:.2f} -> ${rep['remaining_after_run_usd']:.2f} after the run")
            if cfg.max_budget_usd > 0:
                print(f"--max_budget_usd   ${cfg.max_budget_usd:.2f}: {'OK' if rep['within_max_budget'] else 'RUN WOULD BE CUT SHORT'}")
            print("=======================================")
            (self.out / "smoke_report.json").write_text(json.dumps(rep, indent=2))
        return rep

    # ------------------------------------------------------------------ signals
    def _install_signal_handlers(self) -> dict:
        if threading.current_thread() is not threading.main_thread():
            return {}
        old = {}
        for sig in (signal.SIGTERM, signal.SIGINT):
            old[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda s, _f: self.request_stop(f"signal {signal.Signals(s).name}"))
        return old

    @staticmethod
    def _restore_signal_handlers(old: dict) -> None:
        for sig, h in old.items():
            signal.signal(sig, h)

    def close(self) -> None:
        if self.ddp and dist.is_initialized():
            dist.destroy_process_group()


def train(cfg: TrainConfig, on_step: Callable[[Trainer, int], None] | None = None) -> TrainResult:
    """Build a :class:`Trainer` and run it."""
    t = Trainer(cfg, on_step)
    try:
        return t.run()
    finally:
        t.close()
