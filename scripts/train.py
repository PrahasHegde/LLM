"""Train a GPT. Every TrainConfig field is a flag; presets set sensible groups of them.

Examples:
    python scripts/train.py --preset debug                       # ~1 min on CPU
    python scripts/train.py --preset laptop_small                # Tier 1 on the 4 GB laptop GPU
    python scripts/train.py --preset gpt2_124m --smoke_minutes 5 --budget_remaining_usd 50
    torchrun --nproc_per_node 8 scripts/train.py --preset gpt2_124m --max_budget_usd 15
    python scripts/train.py --preset gpt2_124m --resume          # exact resume from out_dir/last.pt
    python scripts/train.py --preset sft --init_from hf:<user>/<repo>/best.pt

With --resume the run's own saved config is used and only flags given explicitly
on the command line override it (e.g. a new --max_hours or --max_budget_usd).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import typing
from pathlib import Path

import torch

from llm.trainer import PRESETS, TrainConfig, make_config, train


def _parse_bool(v: str) -> bool:
    if v.lower() in ("1", "true", "yes", "y"):
        return True
    if v.lower() in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {v!r}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--resume", action="store_true", help="continue from <out_dir>/last.pt")
    hints = typing.get_type_hints(TrainConfig)
    for f in dataclasses.fields(TrainConfig):
        t = hints[f.name]
        base = next((a for a in typing.get_args(t) if a is not type(None)), t)  # unwrap Optional
        conv = _parse_bool if base is bool else base
        ap.add_argument(f"--{f.name}", type=conv, default=None, help=f"(default: {f.default!r})")
    return ap


def config_from_args(argv: list[str] | None = None) -> TrainConfig:
    args = build_parser().parse_args(argv)
    overrides = {f.name: getattr(args, f.name) for f in dataclasses.fields(TrainConfig)}
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if not args.resume:
        return make_config(args.preset, **overrides)
    out_dir = overrides.get("out_dir") or (PRESETS[args.preset]["out_dir"] if args.preset else TrainConfig.out_dir)
    last = Path(out_dir) / "last.pt"
    if not last.exists():
        sys.exit(f"--resume: {last} not found")
    saved = torch.load(last, map_location="cpu", weights_only=False)["train_config"]
    saved.update(overrides)
    saved["init_from"] = "resume"
    return TrainConfig(**saved)


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]  # live logs when redirected
    cfg = config_from_args(argv)
    print(json.dumps(dataclasses.asdict(cfg), indent=None))
    res = train(cfg)
    if res.stop_reason not in ("done", "smoke"):
        print(f"run stopped early ({res.stop_reason}); continue with: python scripts/train.py --resume "
              f"--out_dir {cfg.out_dir}")


if __name__ == "__main__":
    main()
