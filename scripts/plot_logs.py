"""Plots from training logs (log.csv written by the trainer).

    loss      one run: train loss (raw + smoothed) and val loss vs tokens, LR in its own panel
    compare   val loss vs tokens for several runs (e.g. Tier 1 vs Tier 2)
    ablation  val loss vs tokens per ablation variant (mean over seeds) + final-loss bars
    hellaswag HellaSwag acc_norm vs tokens, with OpenAI GPT-2 124M as a reference line
    scaling   scaling study (scripts/scaling.py summary.json): loss vs compute with the fitted laws and the
              held-out Tier 2 point, HellaSwag vs compute

Examples:
    python scripts/plot_logs.py loss checkpoints/laptop_small --out docs/img/tier1_loss.png
    python scripts/plot_logs.py ablation checkpoints/ablation --out docs/img/ablation.png
    python scripts/plot_logs.py hellaswag checkpoints/gpt2_124m --out docs/img/hellaswag.png \
        --baseline READ/results/gpt2_baseline/results.json
    python scripts/plot_logs.py scaling checkpoints/scaling --out docs/img/scaling.png
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical palette (light mode), assigned in this fixed order by entity, never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
ABLATION_ORDER = ["baseline", "learned_pos", "layernorm", "gelu_mlp", "gpt2_style", "gqa"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 12, "axes.titlecolor": TEXT, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "font.size": 10, "legend.frameon": False, "lines.linewidth": 2,
    "legend.labelcolor": TEXT,
})


def read_log(run: Path) -> dict[str, list[tuple[float, float]]]:
    """``{column: [(tokens, value), ...]}`` for loss, val_loss, lr, hellaswag (NaN rows skipped)."""
    out: dict[str, list[tuple[float, float]]] = defaultdict(list)
    with open(run / "log.csv") as f:
        for r in csv.DictReader(f):
            for col in ("loss", "val_loss", "lr", "hellaswag"):
                v = float(r.get(col, "nan") or "nan")
                if not math.isnan(v):
                    out[col].append((float(r["tokens"]), v))
    return out


def ema(values: list[float], alpha: float | None = None) -> list[float]:
    """Exponential moving average with bias correction (no warm-up dip).

    Default span ~2% of the points, so the smoothed curve doesn't lag on short logs.
    """
    if alpha is None:
        alpha = 2 / (max(1, len(values) // 50) + 1)
    out, m = [], 0.0
    for i, v in enumerate(values, 1):
        m = (1 - alpha) * m + alpha * v
        out.append(m / (1 - (1 - alpha) ** i))
    return out


def _tokens_axis(ax: plt.Axes) -> None:
    ax.set_xlabel("training tokens")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: f"{x / 1e9:.1f}B" if x >= 1e9 else f"{x / 1e6:.0f}M" if x >= 1e6 else f"{x / 1e3:.0f}k"))


def _end_label(ax: plt.Axes, x: float, y: float, text: str, dy: float = 0) -> None:
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", color=TEXT, fontsize=9)


def plot_loss(run: Path, out: Path, title: str | None) -> None:
    log = read_log(run)
    fig, (ax, ax_lr) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    if log["loss"]:
        x, y = zip(*log["loss"])
        ax.plot(x, y, color=SERIES[0], alpha=0.25, linewidth=1)
        sm = ema(list(y))
        ax.plot(x, sm, color=SERIES[0], label="train (EMA)")
    if log["val_loss"]:
        xv, yv = zip(*log["val_loss"])
        ax.plot(xv, yv, color=SERIES[1], marker="o", markersize=4, label="validation")
    vals = [v for _, v in log["loss"] + log["val_loss"]]
    if vals:  # the first steps (loss ~ ln V) would flatten everything else
        lo, hi = min(vals), sorted(vals)[int(len(vals) * 0.98)]
        ax.set_ylim(lo - 0.05 * (hi - lo), min(hi, lo + 3.0))
    # End labels; pushed apart vertically when the two final values are close.
    ends = []
    if log["loss"]:
        ends.append((x[-1], sm[-1], f"train {sm[-1]:.3f}"))
    if log["val_loss"]:
        ends.append((xv[-1], yv[-1], f"val {yv[-1]:.3f}"))
    y0, y1 = ax.get_ylim()
    close = len(ends) == 2 and abs(ends[0][1] - ends[1][1]) < 0.05 * (y1 - y0)
    for ex, ey, txt in ends:
        other = [e[1] for e in ends if e[2] != txt]
        dy = (7 if ey >= other[0] else -7) if close else 0
        _end_label(ax, ex, ey, txt, dy)
    ax.set_ylabel("cross-entropy loss (nats/token)")
    ax.set_title(title or f"Loss: {run.name}")
    ax.legend(loc="upper right")
    if log["lr"]:
        x, y = zip(*log["lr"])
        ax_lr.plot(x, y, color=TEXT2, linewidth=1.5)
    ax_lr.set_ylabel("learning rate")
    ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
    _tokens_axis(ax_lr)
    _save(fig, out)


def plot_compare(runs: list[Path], out: Path, title: str | None) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, run in enumerate(runs):
        log = read_log(run)
        if not log["val_loss"]:
            continue
        x, y = zip(*log["val_loss"])
        ax.plot(x, y, color=SERIES[i], marker="o", markersize=3, label=run.name)
        _end_label(ax, x[-1], y[-1], f"{run.name} {y[-1]:.3f}")
    ax.set_ylabel("validation loss")
    ax.set_title(title or "Validation loss")
    ax.legend()
    _tokens_axis(ax)
    _save(fig, out)


def plot_ablation(sweep: Path, out: Path, title: str | None) -> None:
    by_variant: dict[str, list[list[tuple[float, float]]]] = defaultdict(list)
    for d in sorted(sweep.iterdir()):
        if (d / "log.csv").exists() and "_s" in d.name:
            by_variant[d.name.rsplit("_s", 1)[0]].append(read_log(d)["val_loss"])
    order = [v for v in ABLATION_ORDER if v in by_variant] + sorted(set(by_variant) - set(ABLATION_ORDER))
    fig, (ax, ax_bar) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [3, 2]})
    finals: list[tuple[str, float, float, str]] = []
    for v in order:
        color = SERIES[(ABLATION_ORDER.index(v) if v in ABLATION_ORDER else len(ABLATION_ORDER)) % len(SERIES)]
        curves = [c for c in by_variant[v] if c]
        n = min(len(c) for c in curves)
        xs = [p[0] for p in curves[0][:n]]
        mean = [statistics.mean(c[i][1] for c in curves) for i in range(n)]
        ax.plot(xs, mean, color=color, label=f"{v} (n={len(curves)})")
        last = [c[n - 1][1] for c in curves]
        finals.append((v, statistics.mean(last), statistics.stdev(last) if len(last) > 1 else 0.0, color))
    tail = [m for _, m, _, _ in finals]
    if tail:  # zoom on the part of the curves where variants differ
        ax.set_ylim(min(tail) - 0.15, min(tail) + 0.85)
    ax.set_ylabel("validation loss (mean over seeds)")
    ax.set_title(title or "Ablations: validation loss")
    ax.legend(fontsize=9)
    _tokens_axis(ax)
    # Dot + error bar, not bars: the interesting range is far from 0, and a truncated bar misleads.
    for i, (v, m, sd, color) in enumerate(finals):
        ax_bar.errorbar(m, i, xerr=sd, fmt="o", color=color, markersize=8, markeredgecolor=SURFACE,
                        markeredgewidth=2, ecolor=TEXT2, elinewidth=1.5, capsize=3)
        ax_bar.annotate(f"{m:.3f}" + (f" ± {sd:.3f}" if sd else ""), (m + sd, i), xytext=(8, 0),
                        textcoords="offset points", va="center", color=TEXT, fontsize=9)
    if finals:
        lo = min(f[1] - f[2] for f in finals)
        hi = max(f[1] + f[2] for f in finals)
        pad = hi - lo + 1e-3
        ax_bar.set_xlim(lo - 0.15 * pad, hi + 0.6 * pad)
    ax_bar.set_yticks(range(len(finals)), [f[0] for f in finals])
    ax_bar.set_ylim(len(finals) - 0.5, -0.5)
    ax_bar.grid(axis="y", visible=False)
    ax_bar.set_xlabel("final validation loss (mean ± std over seeds)")
    ax_bar.set_title("Final loss")
    _save(fig, out)


def plot_hellaswag(runs: list[Path], out: Path, baseline: Path | None, title: str | None) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, run in enumerate(runs):
        pts = read_log(run)["hellaswag"]
        if not pts:
            continue
        x, y = zip(*pts)
        ax.plot(x, y, color=SERIES[i], marker="o", markersize=4, label=run.name)
        _end_label(ax, x[-1], y[-1], f"{y[-1]:.3f}")
    if baseline and baseline.exists():
        for r in json.loads(baseline.read_text()):
            if r.get("hellaswag_acc_norm") is not None:
                ax.axhline(r["hellaswag_acc_norm"], color=TEXT2, linestyle="--", linewidth=1.5)
                ax.annotate(f"{r['model']}: {r['hellaswag_acc_norm']:.3f}", (0.01, r["hellaswag_acc_norm"]),
                            xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                            color=TEXT2, fontsize=9)
    ax.axhline(0.25, color=GRID, linewidth=1)
    ax.annotate("random: 0.25", (0.01, 0.25), xycoords=("axes fraction", "data"), xytext=(0, 4),
                textcoords="offset points", color=TEXT2, fontsize=9)
    ax.set_ylabel("HellaSwag acc_norm")
    ax.set_title(title or "HellaSwag (10,042 val examples)")
    if len(runs) > 1:
        ax.legend()
    _tokens_axis(ax)
    _save(fig, out)


def plot_scaling(sweep: Path, out: Path, baseline: Path | None, title: str | None) -> None:
    import numpy as np

    r = json.loads((sweep / "summary.json").read_text())
    runs, t2 = r["runs"], r["tier2"]
    fig, (ax, ax_hs) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [3, 2]})
    xs = np.geomspace(min(x["flops"] for x in runs) / 1.5, t2["flops"] * 1.5, 200)
    styles = {"power_flops": ("L = A·C^-α", "--"), "saturating_flops": ("L = E + A·C^-α", ":")}
    for key, (label, ls) in styles.items():
        p = r["fits"].get(key)
        if p:
            ax.plot(xs, p["E"] + p["A"] * xs ** -p["alpha"], color=TEXT2, linestyle=ls, linewidth=1.5,
                    label=f"{label} fit (laptop runs): predicts {p['tier2_pred']:.3f} ({p['tier2_err_pct']:+.1f}%)")
    ax.scatter([x["flops"] for x in runs], [x["val_loss"] for x in runs], s=70, color=SERIES[0], zorder=3,
               edgecolor=SURFACE, linewidth=2, label="laptop runs (fitted)")
    for x in runs:
        ax.annotate(f"{x['params'] / 1e6:.0f}M", (x["flops"], x["val_loss"]), xytext=(6, 6),
                    textcoords="offset points", color=TEXT, fontsize=9)
    ax.scatter([t2["flops"]], [t2["val_loss"]], s=110, marker="D", color=SERIES[1], zorder=3, edgecolor=SURFACE,
               linewidth=2, label=f"Tier 2 cloud run, held out: {t2['val_loss']:.3f}")
    ax.annotate("110M", (t2["flops"], t2["val_loss"]), xytext=(-10, 10), textcoords="offset points",
                color=TEXT, fontsize=9, ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [3.0, 3.3, 3.6, 4.0, 4.5, 5.0]
    ax.set_yticks(ticks, [f"{t:.1f}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("training compute C (FLOPs)")
    ax.set_ylabel("validation loss (FineWeb-Edu, full split)")
    ax.set_title(title or "Scaling: fit on 4 laptop runs, predict the cloud run")
    ax.legend(fontsize=8.5, loc="upper right")
    pts = runs + [t2]
    ax_hs.scatter([x["flops"] for x in runs], [x["hellaswag_acc_norm"] for x in runs], s=70, color=SERIES[0],
                  edgecolor=SURFACE, linewidth=2, zorder=3)
    ax_hs.scatter([t2["flops"]], [t2["hellaswag_acc_norm"]], s=110, marker="D", color=SERIES[1],
                  edgecolor=SURFACE, linewidth=2, zorder=3)
    ax_hs.plot([x["flops"] for x in pts], [x["hellaswag_acc_norm"] for x in pts], color=GRID, linewidth=1.5, zorder=1)
    for x in pts:
        ax_hs.annotate(f"{x['hellaswag_acc_norm']:.3f}", (x["flops"], x["hellaswag_acc_norm"]), xytext=(0, 9),
                       textcoords="offset points", ha="center", color=TEXT, fontsize=9)
    ax_hs.axhline(0.25, color=GRID, linewidth=1)
    ax_hs.annotate("random: 0.25", (0.02, 0.25), xycoords=("axes fraction", "data"), xytext=(0, 4),
                   textcoords="offset points", color=TEXT2, fontsize=9)
    if baseline and baseline.exists():
        for b in json.loads(baseline.read_text()):
            if b.get("hellaswag_acc_norm") is not None and "gpt2" in b["model"].lower():
                ax_hs.axhline(b["hellaswag_acc_norm"], color=TEXT2, linestyle="--", linewidth=1.5)
                ax_hs.annotate(f"OpenAI GPT-2 124M: {b['hellaswag_acc_norm']:.3f}", (0.02, b["hellaswag_acc_norm"]),
                               xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                               color=TEXT2, fontsize=9)
    ax_hs.set_xscale("log")
    ax_hs.set_xlabel("training compute C (FLOPs)")
    ax_hs.set_ylabel("HellaSwag acc_norm (10,042)")
    ax_hs.set_title("HellaSwag")
    _save(fig, out)


def plot_dpo(run: Path, out: Path, title: str | None) -> None:
    """DPO run: held-out reward accuracy (left) and implicit rewards of chosen vs rejected replies (right)."""
    import csv

    rows = [r for r in csv.DictReader(open(run / "log.csv")) if r["val_loss"]]
    step = [int(r["step"]) for r in rows]
    fig, (ax, ax_r) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1]})
    # step 0: policy == reference, every reward is exactly 0 and ties count as wrong, so it is left out
    s_acc = [s for s in step if s > 0]
    acc = [float(r["val_reward_acc"]) for r in rows if int(r["step"]) > 0]
    ax.plot(s_acc, acc, color=SERIES[0], marker="o", markersize=4)
    ax.axhline(0.5, color=TEXT2, linestyle="--", linewidth=1.5)
    ax.annotate("chance: 0.5", (s_acc[-1], 0.5), xytext=(0, 6), textcoords="offset points", color=TEXT2,
                fontsize=9, ha="right")
    ax.set_ylim(0.45, 0.72)
    ax.set_xlim(0, step[-1] * 1.1)
    _end_label(ax, s_acc[-1], acc[-1], f"{acc[-1]:.3f}")
    ax.set_xlabel("DPO step (32 pairs each)")
    ax.set_ylabel("held-out reward accuracy (1,000 pairs)")
    ax.set_title(title or "DPO: does the model prefer the chosen reply?")
    for key, label, color in (("val_reward_chosen", "chosen", SERIES[0]), ("val_reward_rejected", "rejected", SERIES[1])):
        y = [float(r[key]) for r in rows]
        ax_r.plot(step, y, color=color, marker="o", markersize=4)
        _end_label(ax_r, step[-1], y[-1], label)
    ax_r.axhline(0, color=GRID, linewidth=1)
    ax_r.set_xlabel("DPO step (32 pairs each)")
    ax_r.set_ylabel("implicit reward  beta * log(pi / ref)")
    ax_r.set_title("Held-out rewards: both fall, rejected faster")
    ax_r.set_xlim(right=step[-1] * 1.12)
    _save(fig, out)


def _save(fig: plt.Figure, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["loss", "compare", "ablation", "hellaswag", "scaling", "dpo"])
    ap.add_argument("runs", type=Path, nargs="+", help="run directories (ablation: the sweep directory)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title")
    ap.add_argument("--baseline", type=Path, default=Path("READ/results/gpt2_baseline/results.json"))
    args = ap.parse_args(argv)
    if args.kind == "loss":
        plot_loss(args.runs[0], args.out, args.title)
    elif args.kind == "compare":
        plot_compare(args.runs, args.out, args.title)
    elif args.kind == "ablation":
        plot_ablation(args.runs[0], args.out, args.title)
    elif args.kind == "dpo":
        plot_dpo(args.runs[0], args.out, args.title)
    elif args.kind == "scaling":
        plot_scaling(args.runs[0], args.out, args.baseline, args.title)
    else:
        plot_hellaswag(args.runs, args.out, args.baseline, args.title)


if __name__ == "__main__":
    main()
