"""Mini scaling-law study: 4 model sizes on the laptop, fit a law, predict the Tier 2 cloud run.

Every run is ``scripts/train.py`` on FineWeb-Edu with the Tier 2 recipe except the model size:
same tokenizer (32,768), context (1024), data order, LR schedule shape, and the Tier 2 ratio of
training tokens to parameters (2.49B / 110.1M = 22.6). Smaller models get a larger LR
(``6e-4 * 768 / d``, capped at 3e-3) and a smaller batch (65,536 tokens) so they take enough steps.

After training, every checkpoint is scored with the same code as Tier 2 (full FineWeb-Edu val split,
10.5M tokens, plus HellaSwag on all 10,042). The laws are fitted on the 4 laptop runs only; the Tier 2
point (READ/results/tier2/results.json) is held out and predicted.

Resumable like ablate.py: finished runs are skipped, interrupted runs resumed, evals cached.

Examples:
    python scripts/scaling.py -- --compile true          # (in WSL) train + evaluate all sizes
    python scripts/scaling.py --sizes s1 --max_steps 30  # quick check
    python scripts/scaling.py --summarize_only           # refit + rewrite the report from cached evals
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOKENS_PER_PARAM = 2_489_368_000 / 110_119_680  # Tier 2: tokens seen at its best checkpoint / params
VOCAB, BLOCK, BATCH_TOKENS = 32768, 1024, 65_536


@dataclass(frozen=True)
class Size:
    n_layer: int
    n_embd: int
    n_head: int
    micro_batch_size: int  # fits the 4 GB laptop GPU

    @property
    def lr(self) -> float:
        return min(3e-3, 6e-4 * 768 / self.n_embd)


SIZES: dict[str, Size] = {
    "s1": Size(4, 128, 2, 8),
    "s2": Size(6, 192, 3, 8),
    "s3": Size(8, 256, 4, 8),
    "s4": Size(8, 384, 6, 8),
}


def model_stats(s: Size) -> dict[str, float]:
    """Params (total / non-embedding), training tokens, steps and training FLOPs of one size."""
    from llm.model import GPT, GPTConfig

    m = GPT(GPTConfig(vocab_size=VOCAB, block_size=BLOCK, n_layer=s.n_layer, n_head=s.n_head, n_embd=s.n_embd))
    n = m.num_params()
    steps = round(TOKENS_PER_PARAM * n / BATCH_TOKENS)
    tokens = steps * BATCH_TOKENS
    return {"params": n, "params_nonemb": m.num_params(non_embedding=True), "steps": steps, "tokens": tokens,
            "flops": m.flops_per_token() * tokens}


def train_cmd(name: str, s: Size, out: Path, max_steps: int = 0) -> list[str]:
    st = model_stats(s)
    steps = max_steps or int(st["steps"])
    return [sys.executable, "scripts/train.py", "--data_dir", "data/fineweb", "--out_dir", str(out / name),
            "--run_name", f"scaling_{name}", "--n_layer", str(s.n_layer), "--n_embd", str(s.n_embd),
            "--n_head", str(s.n_head), "--block_size", str(BLOCK), "--micro_batch_size", str(s.micro_batch_size),
            "--total_batch_tokens", str(BATCH_TOKENS), "--max_steps", str(steps),
            "--warmup_steps", str(max(50, steps // 20)), "--lr", f"{s.lr:.6g}", "--eval_interval", "500",
            "--eval_iters", "20", "--sample_tokens", "0", "--gpu_price_per_hour", "0", "--seed", "1337"]


# ------------------------------------------------------------------------------------------------ fitting
def fit_power(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Least squares in log space for ``y = A * x**-alpha``."""
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    return {"E": 0.0, "A": float(np.exp(intercept)), "alpha": float(-slope)}


def fit_saturating(x: np.ndarray, y: np.ndarray, grid: int = 4000) -> dict[str, float]:
    """``y = E + A * x**-alpha``: scan the irreducible loss E, fit (A, alpha) in log space, keep the
    E with the smallest squared error in y."""
    best: dict[str, float] | None = None
    for E in np.linspace(0.0, float(y.min()) - 1e-3, grid):
        p = fit_power(x, y - E)
        sse = float(((predict(p, x) + E - y) ** 2).sum())
        if best is None or sse < best["sse"]:
            best = {"E": float(E), "A": p["A"], "alpha": p["alpha"], "sse": sse}
    assert best is not None
    return best


def predict(p: dict[str, float], x: np.ndarray | float) -> np.ndarray | float:
    return p["E"] + p["A"] * np.asarray(x, dtype=float) ** -p["alpha"]


# ------------------------------------------------------------------------------------------------ eval
def evaluate_run(d: Path, device: str) -> dict:
    """Full-val loss/bits-per-byte + HellaSwag of ``d/best.pt``, cached in ``d/eval.json``."""
    cache = d / "eval.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import torch

    from llm.evaluate import hellaswag_eval, lm_metrics, load_checkpoint, load_hellaswag, val_text_docs

    lm = load_checkpoint(str(d / "best.pt"), device)
    res = lm_metrics(lm, val_text_docs("data/fineweb", lm.tok), device, batch_size=16)
    res.update(hellaswag_eval(lm.model, lm.tok, load_hellaswag(), device))
    ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
    res["step"] = ck["step"]
    cache.write_text(json.dumps(res, indent=2))
    return res


def summarize(out: Path, names: list[str], md: Path) -> dict:
    rows = []
    for name in names:
        d = out / name
        if not (d / "eval.json").exists():
            continue
        st = model_stats(SIZES[name])
        ev = json.loads((d / "eval.json").read_text())
        rows.append({"name": name, **st, **{k: ev[k] for k in ("val_loss", "bits_per_byte", "hellaswag_acc_norm")},
                     "hours": _hours(d)})
    t2 = next(r for r in json.loads(Path("READ/results/tier2/results.json").read_text()) if "fineweb" in r["model"])
    from llm.model import GPT, GPTConfig

    m2 = GPT(GPTConfig(vocab_size=VOCAB, block_size=BLOCK, n_layer=12, n_head=12, n_embd=768))
    tier2 = {"name": "tier2 (held out)", "params": m2.num_params(), "params_nonemb": m2.num_params(True),
             "tokens": t2["tokens_seen"], "flops": m2.flops_per_token() * t2["tokens_seen"], "val_loss": t2["val_loss"],
             "bits_per_byte": t2["bits_per_byte"], "hellaswag_acc_norm": t2["hellaswag_acc_norm"], "hours": 3.27}
    result: dict = {"runs": rows, "tier2": tier2, "fits": {}}
    if len(rows) >= 3:
        y = np.array([r["val_loss"] for r in rows])
        for axis in ("params_nonemb", "flops"):
            x = np.array([r[axis] for r in rows], dtype=float)
            for kind, fn in (("power", fit_power), ("saturating", fit_saturating)):
                p = fn(x, y)
                pred = float(predict(p, tier2[axis]))
                result["fits"][f"{kind}_{axis}"] = {**p, "tier2_pred": pred,
                                                    "tier2_err_pct": 100 * (pred - tier2["val_loss"]) / tier2["val_loss"]}
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(report(result), encoding="utf-8")
    print(report(result))
    return result


def _hours(d: Path) -> float:
    import csv

    p = d / "log.csv"
    rows = list(csv.DictReader(open(p))) if p.exists() else []
    return float(rows[-1]["elapsed_h"]) if rows else float("nan")


def report(r: dict) -> str:
    L = ["# Scaling-law study", "",
         "Four model sizes trained on the laptop GPU (RTX 3050 Ti 4 GB, WSL, torch.compile) with the Tier 2 recipe "
         f"except size: FineWeb-Edu, 32,768-token vocabulary, 1024 context, {TOKENS_PER_PARAM:.1f} training tokens "
         "per parameter (the Tier 2 ratio), batch 65,536 tokens, LR `6e-4 * 768 / d` (cap 3e-3), cosine to 10%. "
         "Loss = full FineWeb-Edu val split (10.5M tokens), same code as Tier 2. Laws are fitted on the 4 laptop "
         "runs only; the Tier 2 cloud run is held out and predicted. One seed per size.", "",
         "| run | layers x width | params | non-emb params | tokens | train FLOPs | val loss | bits/byte | HellaSwag | hours |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for x in r["runs"] + [r["tier2"]]:
        s = SIZES.get(x["name"])
        shape = f"{s.n_layer} x {s.n_embd}" if s else "12 x 768"
        L.append(f"| {x['name']} | {shape} | {x['params'] / 1e6:.1f}M | {x['params_nonemb'] / 1e6:.2f}M | "
                 f"{x['tokens'] / 1e6:,.0f}M | {x['flops']:.2e} | {x['val_loss']:.4f} | {x['bits_per_byte']:.4f} | "
                 f"{x['hellaswag_acc_norm']:.4f} | {x['hours']:.2f} |")
    if r["fits"]:
        L += ["", "## Fits and the held-out prediction", "",
              f"Measured Tier 2 val loss: **{r['tier2']['val_loss']:.4f}**.", "",
              "| law | fitted on | E | A | alpha | predicted Tier 2 loss | error |", "|---|---|---|---|---|---|---|"]
        names = {"params_nonemb": "non-embedding params N", "flops": "training compute C (FLOPs)"}
        for key, p in r["fits"].items():
            kind, axis = key.split("_", 1)
            law = "L = A x^-alpha" if kind == "power" else "L = E + A x^-alpha"
            L.append(f"| {law} | {names[axis]} | {p['E']:.3f} | {p['A']:.4g} | {p['alpha']:.4f} | "
                     f"{p['tier2_pred']:.4f} | {p['tier2_err_pct']:+.2f}% |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default=",".join(SIZES))
    ap.add_argument("--out_dir", type=Path, default=Path("checkpoints/scaling"))
    ap.add_argument("--max_steps", type=int, default=0, help="override every run's steps (quick checks)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--md", type=Path, default=Path("READ/results/scaling.md"))
    ap.add_argument("--summarize_only", action="store_true")
    ap.add_argument("--no_eval", action="store_true", help="train only")
    ap.add_argument("--eval_dir", type=Path, help="internal: evaluate one run directory and exit")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="after --: more train.py flags for every run")
    args = ap.parse_args(argv)
    if args.eval_dir:
        evaluate_run(args.eval_dir, args.device)
        return
    names = [n for n in args.sizes.split(",") if n]
    extra = [a for a in args.extra if a != "--"]
    if not args.summarize_only:
        t0 = time.time()
        for i, name in enumerate(names, 1):
            d = args.out_dir / name
            done = (d / "log.csv").exists() and _finished(d)
            if not done:
                cmd = ([sys.executable, "scripts/train.py", "--resume", "--out_dir", str(d)] if (d / "last.pt").exists()
                       else train_cmd(name, SIZES[name], args.out_dir, args.max_steps) + extra)
                print(f"[{i}/{len(names)}] {name}: {' '.join(cmd[1:])}  (elapsed {(time.time() - t0) / 3600:.2f} h)",
                      flush=True)
                subprocess.run(cmd, check=True)
            if not args.no_eval:
                if not (d / "eval.json").exists():  # own process: its GPU memory is freed before the next run
                    subprocess.run([sys.executable, "scripts/scaling.py", "--eval_dir", str(d), "--device", args.device],
                                   check=True)
                ev = json.loads((d / "eval.json").read_text())
                print(f"[{i}/{len(names)}] {name}: val {ev['val_loss']:.4f}  bpb {ev['bits_per_byte']:.4f}  "
                      f"HellaSwag {ev['hellaswag_acc_norm']:.4f}", flush=True)
    summarize(args.out_dir, names, args.md)


def _finished(d: Path) -> bool:
    import torch

    p = d / "last.pt"
    if not p.exists():
        return False
    ck = torch.load(p, map_location="cpu", weights_only=False)
    return ck["step"] >= ck["train_config"]["max_steps"]


if __name__ == "__main__":
    main()
