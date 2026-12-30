"""Trainer: LR schedule, exact resume, stop conditions, grad accumulation, init_from, CLI."""

from __future__ import annotations

import json
import signal
from pathlib import Path

import numpy as np
import pytest
import torch

from llm.trainer import Trainer, TrainConfig, lr_at, make_config, train

VOCAB = 256


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    """Tiny corpus with structure (repeating ramps) so the loss can actually fall."""
    rng = np.random.default_rng(0)
    d = tmp_path / "data"
    d.mkdir()
    for split, n in (("train", 40_000), ("val", 4_000)):
        starts = rng.integers(0, VOCAB, size=n // 16)
        toks = ((starts[:, None] + np.arange(16)[None, :]) % VOCAB).reshape(-1)
        toks.astype(np.uint16).tofile(d / f"{split}.bin")
    (d / "meta.json").write_text(json.dumps({"vocab_size": VOCAB}))
    return d


def tiny_cfg(data_dir: Path, out: Path, **kw) -> TrainConfig:
    base = dict(
        data_dir=str(data_dir), out_dir=str(out), device="cpu", n_layer=2, n_head=2, n_embd=32,
        block_size=32, micro_batch_size=4, total_batch_tokens=256, max_steps=12, warmup_steps=3,
        lr=3e-3, eval_interval=4, eval_iters=2, log_interval=1, sample_tokens=0, dropout=0.1,
    )
    base.update(kw)
    return TrainConfig(**base)


def params(t: Trainer | dict) -> dict[str, torch.Tensor]:
    sd = t.raw_model.state_dict() if isinstance(t, Trainer) else t
    return {k: v.clone() for k, v in sd.items()}


# --------------------------------------------------------------------------- schedule
def test_lr_schedule_shape() -> None:
    lrs = [lr_at(s, 100, 1.0, 10, 0.1) for s in range(120)]
    assert lrs[0] == pytest.approx(0.1)  # warmup starts above zero
    assert lrs[9] == pytest.approx(1.0)  # peak at the end of warmup
    assert all(a >= b for a, b in zip(lrs[10:100], lrs[11:100]))  # cosine is non-increasing
    assert lrs[100] == pytest.approx(0.1) and lrs[119] == pytest.approx(0.1)  # floor after the end


def test_presets_build() -> None:
    for name in ("debug", "laptop_small", "ablation", "gpt2_124m", "sft"):
        cfg = make_config(name)
        assert cfg.total_batch_tokens % (cfg.micro_batch_size * cfg.block_size) == 0, name


# ----------------------------------------------------------------------------- resume
def test_resume_is_bit_exact(data_dir: Path, tmp_path: Path) -> None:
    """Interrupted at step 5 then resumed == uninterrupted, bit for bit (dropout on, so RNG matters)."""
    torch.manual_seed(0)
    full = Trainer(tiny_cfg(data_dir, tmp_path / "full"))
    res_full = full.run()
    assert res_full.stop_reason == "done" and res_full.step == 12

    def stop_at_5(t: Trainer, step: int) -> None:
        if step == 5:
            t.request_stop("test preemption")

    part = Trainer(tiny_cfg(data_dir, tmp_path / "part"), on_step=stop_at_5)
    r1 = part.run()
    assert (r1.stop_reason, r1.step) == ("test preemption", 5)
    assert (tmp_path / "part" / "last.pt").exists()

    resumed = Trainer(tiny_cfg(data_dir, tmp_path / "part", init_from="resume"))
    assert resumed.step == 5
    r2 = resumed.run()
    assert r2.step == 12
    a, b = params(full), params(resumed)
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k
    assert full.train_loader.state_dict() == resumed.train_loader.state_dict()
    assert r2.last_val_loss == res_full.last_val_loss


def test_sigterm_saves_checkpoint(data_dir: Path, tmp_path: Path) -> None:
    def send_sigterm(t: Trainer, step: int) -> None:
        if step == 3:
            signal.raise_signal(signal.SIGTERM)

    res = train(tiny_cfg(data_dir, tmp_path / "sig"), on_step=send_sigterm)
    assert res.stop_reason == "signal SIGTERM" and res.step == 3
    ck = torch.load(tmp_path / "sig" / "last.pt", weights_only=False)
    assert ck["step"] == 3 and ck["loader"]["pos"] > 0
    assert signal.getsignal(signal.SIGTERM) is not None  # handler restored


def test_budget_limit_stops_cleanly(data_dir: Path, tmp_path: Path) -> None:
    # Absurd price: the first steps already cross a 1-cent budget.
    cfg = tiny_cfg(data_dir, tmp_path / "b", max_steps=1000, gpu_price_per_hour=1e6, max_budget_usd=0.01)
    res = train(cfg)
    assert res.stop_reason == "max_budget_usd" and res.step < 1000
    ck = torch.load(tmp_path / "b" / "last.pt", weights_only=False)
    assert ck["step"] == res.step and ck["elapsed_seconds"] > 0


def test_loss_decreases(data_dir: Path, tmp_path: Path) -> None:
    res = train(tiny_cfg(data_dir, tmp_path / "l", max_steps=40, dropout=0.0, eval_interval=40))
    first, last = res.history[0].loss, res.history[-1].loss
    assert last < first - 1.0, (first, last)
    rows = (tmp_path / "l" / "log.csv").read_text().splitlines()
    assert rows[0].startswith("step,tokens,loss") and len(rows) > 40
    assert (tmp_path / "l" / "best.pt").exists()


# ---------------------------------------------------------------- grad accumulation
def test_grad_accumulation_matches_big_batch(data_dir: Path, tmp_path: Path) -> None:
    """2 micro-batches of 4 == 1 batch of 8 (same tokens, same update) up to float error."""
    kw = dict(max_steps=1, dropout=0.0, eval_interval=1000)
    a = Trainer(tiny_cfg(data_dir, tmp_path / "a", micro_batch_size=4, total_batch_tokens=256, **kw))
    b = Trainer(tiny_cfg(data_dir, tmp_path / "b2", micro_batch_size=8, total_batch_tokens=256, **kw))
    assert (a.grad_accum, b.grad_accum) == (2, 1)
    b.raw_model.load_state_dict(a.raw_model.state_dict())
    la, na = a.train_step()
    lb, nb = b.train_step()
    assert la == pytest.approx(lb, rel=1e-5) and na == pytest.approx(nb, rel=1e-4)
    for k, v in params(a).items():
        torch.testing.assert_close(v, params(b)[k], rtol=1e-4, atol=1e-6)


def test_batch_geometry_validation(data_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not divisible"):
        Trainer(tiny_cfg(data_dir, tmp_path / "g", total_batch_tokens=300))


# --------------------------------------------------------------------- init_from (SFT)
def test_init_from_checkpoint_loads_weights(data_dir: Path, tmp_path: Path) -> None:
    train(tiny_cfg(data_dir, tmp_path / "base", max_steps=4))
    base = torch.load(tmp_path / "base" / "last.pt", weights_only=False)
    # Different model flags on purpose: the architecture must come from the checkpoint.
    ft = Trainer(tiny_cfg(data_dir, tmp_path / "ft", init_from=str(tmp_path / "base" / "last.pt"), n_layer=5))
    assert ft.model_cfg.n_layer == 2 and ft.step == 0
    for k, v in ft.raw_model.state_dict().items():
        assert torch.equal(v, base["model"][k]), k


def test_sft_preset_requires_init_from(data_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="init_from"):
        Trainer(tiny_cfg(data_dir, tmp_path / "s", init_from=""))


# ------------------------------------------------------------------------------- CLI
def test_cli_resume_uses_saved_config(data_dir: Path, tmp_path: Path) -> None:
    from scripts.train import config_from_args

    out = tmp_path / "cli"
    train(tiny_cfg(data_dir, out, max_steps=3))
    cfg = config_from_args(["--resume", "--out_dir", str(out), "--max_steps", "6"])
    assert cfg.init_from == "resume" and cfg.n_embd == 32 and cfg.max_steps == 6 and cfg.device == "cpu"
    cfg2 = config_from_args(["--preset", "debug", "--compile", "false", "--n_kv_head", "1"])
    assert cfg2.compile is False and cfg2.n_kv_head == 1 and cfg2.n_layer == make_config("debug").n_layer


def test_stop_after_steps(data_dir: Path, tmp_path: Path) -> None:
    res = train(tiny_cfg(data_dir, tmp_path / "s", stop_after_steps=3))
    assert (res.stop_reason, res.step) == ("stop_after_steps", 3)
    res2 = train(tiny_cfg(data_dir, tmp_path / "s", init_from="resume", stop_after_steps=4))
    assert (res2.stop_reason, res2.step) == ("stop_after_steps", 7)  # counted per session


# --------------------------------------------------------------------------- SFT masking
def test_fully_masked_micro_batches_do_not_give_nan(data_dir: Path, tmp_path: Path) -> None:
    """Regression: 11.7% of real SFT windows have no trained token; a per-micro-batch mean was 0/0 = NaN."""
    n = len(np.fromfile(data_dir / "train.bin", dtype=np.uint16))
    mask = np.ones(n, dtype=np.uint8)
    mask[: 32 * 4 * 6] = 0  # the first 6 micro-batches (4 x 32 tokens each) train on nothing
    mask.tofile(data_dir / "train_mask.bin")
    res = train(tiny_cfg(data_dir, tmp_path / "o", max_steps=6, dropout=0.0, eval_interval=100))
    assert all(np.isfinite(r.loss) for r in res.history if not np.isnan(r.lr))


def test_step_loss_is_token_weighted(data_dir: Path, tmp_path: Path) -> None:
    """The step loss averages over all trained tokens of the step, not over micro-batch means."""
    t = Trainer(tiny_cfg(data_dir, tmp_path / "o", dropout=0.0))
    assert t.grad_accum == 2
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, VOCAB, (2, 4, 32), generator=g)
    y = torch.randint(0, VOCAB, (2, 4, 32), generator=g)
    y[0] = -100
    y[0, 0, 0] = 7  # micro-batch 0: one trained token; micro-batch 1: 128
    it = iter([(x[0], y[0]), (x[1], y[1])])
    t.train_loader.next_batch = lambda: next(it)  # type: ignore[method-assign]
    with torch.no_grad():
        _, ref = t.raw_model(x.reshape(8, 32), y.reshape(8, 32))  # one mean over all 129 tokens
    loss, _ = t.train_step()
    assert loss == pytest.approx(float(ref), rel=1e-5)
