"""Architecture ablations: ONE change per variant vs a baseline, same data, budget and seeds.

Each run is ``scripts/train.py --preset ablation`` plus the variant's overrides, in its
own process (clean GPU memory). Finished runs are skipped and interrupted runs are
resumed, so the whole sweep can be restarted at any time. Results:
``<out_dir>/summary.json`` and ``READ/results/ablation.md`` (mean +- std over seeds).

Examples:
    python scripts/ablate.py                                  # all variants, seeds 1 2
    python scripts/ablate.py --variants baseline,gqa --seeds 1 --max_steps 200   # quick check
    python scripts/ablate.py --summarize_only
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

# One change each (gpt2_style deliberately bundles the GPT-2 choices for an end-to-end comparison).
VARIANTS: dict[str, dict[str, str]] = {
    "baseline": {},  # RoPE, RMSNorm, SwiGLU, full multi-head attention
    "learned_pos": {"pos_emb": "learned"},
    "layernorm": {"norm": "layer"},
    "gelu_mlp": {"mlp": "gelu"},
    "gpt2_style": {"pos_emb": "learned", "norm": "layer", "mlp": "gelu", "bias": "true"},
    "gqa": {"n_kv_head": "2"},  # 4 query heads share 2 key/value heads
}


def run_dir(out: Path, variant: str, seed: int) -> Path:
    return out / f"{variant}_s{seed}"


def run_state(d: Path) -> tuple[int, int] | None:
    """(step, max_steps) of a run's last checkpoint, or None if it never saved."""
    p = d / "last.pt"
    if not p.exists():
        return None
    ck = torch.load(p, map_location="cpu", weights_only=False)
    tc = ck["train_config"]
    return ck["step"], int(tc["max_tokens"] // tc["total_batch_tokens"]) if tc["max_tokens"] > 0 else tc["max_steps"]


def final_metrics(d: Path) -> dict | None:
    """Last validation loss, params and throughput from a run's log.csv."""
    p = d / "log.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(open(p)))
    vals = [r for r in rows if r["val_loss"] != "nan"]
    trains = [r for r in rows if r["loss"] != "nan"]
    if not vals:
        return None
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
    tps = [float(r["tok_per_s"]) for r in trains[len(trains) // 2 :]]  # second half: steady state
    return {"step": int(vals[-1]["step"]), "val_loss": float(vals[-1]["val_loss"]),
            "tok_per_s": statistics.median(tps) if tps else float("nan"),
            "hours": float(rows[-1]["elapsed_h"]), "model": cfg.get("model", {})}


def summarize(out: Path, variants: list[str], seeds: list[int], md_path: Path) -> dict:
    from llm.model import GPT, GPTConfig

    summary: dict[str, dict] = {}
    for v in variants:
        ms = [m for s in seeds if (m := final_metrics(run_dir(out, v, s)))]
        if not ms:
            continue
        losses = [m["val_loss"] for m in ms]
        params = GPT(GPTConfig(**ms[0]["model"])).num_params() if ms[0]["model"] else None
        summary[v] = {
            "val_loss_mean": statistics.mean(losses),
            "val_loss_std": statistics.stdev(losses) if len(losses) > 1 else float("nan"),
            "val_losses": losses, "seeds": len(ms), "step": ms[0]["step"], "params": params,
            # max over seeds: a run that shared the GPU with other work is slower, not representative
            "tok_per_s": max(m["tok_per_s"] for m in ms), "hours": sum(m["hours"] for m in ms),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    base = summary.get("baseline", {}).get("val_loss_mean")
    lines = ["# Ablations", "", "Preset `ablation` (scripts/train.py); one change per variant; same data order, "
             "token budget and seeds. Val loss = last evaluation of each run; mean +- std over seeds. tokens/s = steady-state median of the faster seed (losses do not depend on speed; throughput does on other load). "
             "Hours = wall time summed over seeds.", "",
             "| variant | change | params | steps | val loss | per seed | delta vs baseline | tokens/s | hours |",
             "|---|---|---|---|---|---|---|---|---|"]
    for v, s in summary.items():
        change = ", ".join(f"{k}={x}" for k, x in VARIANTS[v].items()) or "-"
        std = "" if math.isnan(s["val_loss_std"]) else f" +- {s['val_loss_std']:.4f}"
        delta = "-" if base is None or v == "baseline" else f"{s['val_loss_mean'] - base:+.4f}"
        params = f"{s['params'] / 1e6:.2f}M" if s["params"] else "?"
        seeds = " / ".join(f"{x:.4f}" for x in s["val_losses"])
        lines.append(f"| {v} | {change} | {params} | {s['step']} | {s['val_loss_mean']:.4f}{std} | {seeds} | {delta} | "
                     f"{s['tok_per_s']:,.0f} | {s['hours']:.2f} |")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--out_dir", type=Path, default=Path("checkpoints/ablation"))
    ap.add_argument("--max_steps", type=int, help="override the preset's step budget (all runs)")
    ap.add_argument("--md", type=Path, default=Path("READ/results/ablation.md"))
    ap.add_argument("--summarize_only", action="store_true")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="after --: more train.py flags for every run")
    args = ap.parse_args(argv)
    variants = [v for v in args.variants.split(",") if v]
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"unknown variants: {sorted(unknown)}; choose from {list(VARIANTS)}")
    extra = [a for a in args.extra if a != "--"]

    if not args.summarize_only:
        jobs = [(v, s) for s in args.seeds for v in variants]  # seed-major: a full comparison exists early
        t_start = time.time()
        for i, (v, seed) in enumerate(jobs, 1):
            d = run_dir(args.out_dir, v, seed)
            st = run_state(d)
            if st is not None and st[0] >= st[1]:
                print(f"[{i}/{len(jobs)}] {d.name}: done, skipping")
                continue
            cmd = [sys.executable, "scripts/train.py"]
            if st is not None:
                cmd += ["--resume", "--out_dir", str(d)]
            else:
                cmd += ["--preset", "ablation", "--out_dir", str(d), "--seed", str(seed), "--run_name", d.name]
                for k, x in VARIANTS[v].items():
                    cmd += [f"--{k}", x]
                if args.max_steps:
                    cmd += ["--max_steps", str(args.max_steps)]
                cmd += extra
            print(f"[{i}/{len(jobs)}] {d.name}: {' '.join(cmd[1:])}  (sweep elapsed {(time.time() - t_start) / 3600:.2f} h)",
                  flush=True)
            subprocess.run(cmd, check=True)
    summarize(args.out_dir, variants, args.seeds, args.md)


if __name__ == "__main__":
    main()
