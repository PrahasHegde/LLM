"""DPO training on top of the SFT chat model (see llm/dpo.py for the objective).

1. Reference log-probs of every pair under the frozen starting model, computed once and cached.
2. DPO steps: ``--pairs_per_step`` pairs per optimizer step (gradient accumulation over
   ``--micro_pairs``), warmup then cosine to 0, bf16 autocast on CUDA.
3. Held-out evaluation every ``--eval_every`` steps on the first ``--eval_pairs`` test pairs:
   DPO loss, reward accuracy (share of pairs whose implicit reward ranks chosen above rejected) and margin.

Checkpoints load like any other (``best.pt``: lowest held-out loss, ``final.pt``: last step).

    python scripts/train_dpo.py --max_pairs 64 --pairs_per_step 8 --eval_pairs 16 --out_dir checkpoints/dpo_smoke
    python scripts/train_dpo.py                                     # full run
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from llm.dpo import PairData, dpo_loss, sequence_logps
from llm.evaluate import load_checkpoint
from llm.inference import autocast_for
from llm.trainer import atomic_save, lr_at


@torch.no_grad()
def reference_logps(model, data: PairData, n: int, micro: int, pad: int, device, cache: Path) -> np.ndarray:
    """``(n, 2)`` summed reply log-probs (chosen, rejected) under the frozen model, cached on disk."""
    if cache.exists():
        ref = np.load(cache)
        if len(ref) >= n:
            return ref[:n]
    model.eval()
    out = np.zeros((n, 2), dtype=np.float64)
    t0 = time.time()
    for i in range(0, n, micro):
        idx = list(range(i, min(i + micro, n)))
        x, y = data.batch(idx, pad)
        with autocast_for(device):
            lp = sequence_logps(model, x.to(device), y.to(device)).double().cpu().numpy()
        out[idx, 0], out[idx, 1] = lp[: len(idx)], lp[len(idx):]
        if (i // micro) % 500 == 0:
            print(f"  reference log-probs {i:,}/{n:,} ({time.time() - t0:.0f} s)", flush=True)
    np.save(cache, out)
    return out


@torch.no_grad()
def evaluate(model, data: PairData, ref: np.ndarray, micro: int, pad: int, beta: float, device) -> dict[str, float]:
    model.eval()
    pc, pr = [], []
    for i in range(0, len(ref), micro):
        idx = list(range(i, min(i + micro, len(ref))))
        x, y = data.batch(idx, pad)
        with autocast_for(device):
            lp = sequence_logps(model, x.to(device), y.to(device)).double().cpu()
        pc.append(lp[: len(idx)])
        pr.append(lp[len(idx):])
    model.train()
    r = torch.from_numpy(ref)
    _, m = dpo_loss(torch.cat(pc), torch.cat(pr), r[:, 0], r[:, 1], beta)
    return m


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init_from", default="hf:prahasH10/gpt2-124m-chat/best.pt")
    ap.add_argument("--data_dir", type=Path, default=Path("data/dpo"))
    ap.add_argument("--out_dir", type=Path, default=Path("checkpoints/dpo"))
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--warmup_frac", type=float, default=0.1)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_pairs", type=int, default=0, help="training pairs used (0 = all)")
    ap.add_argument("--pairs_per_step", type=int, default=32)
    ap.add_argument("--micro_pairs", type=int, default=2)
    ap.add_argument("--eval_pairs", type=int, default=1000)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    lm = load_checkpoint(args.init_from, device)
    model, pad = lm.model, lm.tok.eot_id
    train, test = PairData(args.data_dir / "train.npz"), PairData(args.data_dir / "test.npz")
    n_train = min(len(train), args.max_pairs) if args.max_pairs else len(train)
    n_eval = min(len(test), args.eval_pairs)
    print(f"{n_train:,} training pairs, {n_eval:,} held-out pairs, device {device}", flush=True)
    ref_train = reference_logps(model, train, n_train, args.micro_pairs, pad, device, args.out_dir / "ref_train.npy")
    ref_test = reference_logps(model, test, n_eval, args.micro_pairs, pad, device, args.out_dir / "ref_test.npy")

    order = list(range(n_train))
    random.Random(args.seed).shuffle(order)
    steps = max(1, int(args.epochs * n_train) // args.pairs_per_step)
    warmup = max(1, int(args.warmup_frac * steps))
    opt = model.configure_optimizer(args.weight_decay, args.lr, device_type=device.type)
    log = open(args.out_dir / "log.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["step", "pairs", "lr", "loss", "reward_acc", "margin", "val_loss", "val_reward_acc", "val_margin",
                "val_reward_chosen", "val_reward_rejected", "elapsed_h"])
    m0 = evaluate(model, test, ref_test, args.micro_pairs, pad, args.beta, device)
    w.writerow([0, 0, 0, "", "", "", m0["loss"], m0["reward_acc"], m0["margin"], m0["reward_chosen"],
                m0["reward_rejected"], 0])
    best, t0, pos = math.inf, time.time(), 0
    save = lambda name, step: atomic_save({"model": model.state_dict(), "model_config": model.cfg.to_dict(),  # noqa: E731
                                           "step": step, "tokens_seen": None, "dpo_args": vars(args) | {
                                               "data_dir": str(args.data_dir), "out_dir": str(args.out_dir)}},
                                          args.out_dir / name)
    shutil.copy(args.data_dir / "tokenizer.json", args.out_dir / "tokenizer.json")
    model.train()
    for step in range(1, steps + 1):
        lr = lr_at(step - 1, steps, args.lr, warmup, 0.0)
        for g in opt.param_groups:
            g["lr"] = lr
        batch = [order[(pos + k) % n_train] for k in range(args.pairs_per_step)]
        pos += args.pairs_per_step
        stats = {"loss": 0.0, "reward_acc": 0.0, "margin": 0.0}
        for i in range(0, len(batch), args.micro_pairs):
            idx = batch[i : i + args.micro_pairs]
            x, y = train.batch(idx, pad)
            with autocast_for(device):
                lp = sequence_logps(model, x.to(device), y.to(device))
            ref = torch.from_numpy(ref_train[idx]).to(device)
            loss, m = dpo_loss(lp[: len(idx)], lp[len(idx):], ref[:, 0], ref[:, 1], args.beta)
            (loss * len(idx) / len(batch)).backward()
            for k in stats:
                stats[k] += m[k] * len(idx) / len(batch)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        row = [step, pos, lr, stats["loss"], stats["reward_acc"], stats["margin"]]
        if step % args.eval_every == 0 or step == steps:
            m = evaluate(model, test, ref_test, args.micro_pairs, pad, args.beta, device)
            row += [m["loss"], m["reward_acc"], m["margin"], m["reward_chosen"], m["reward_rejected"]]
            if m["loss"] < best:
                best = m["loss"]
                save("best.pt", step)
            print(f"step {step}/{steps} | loss {stats['loss']:.4f} acc {stats['reward_acc']:.3f} | held-out loss "
                  f"{m['loss']:.4f} acc {m['reward_acc']:.3f} margin {m['margin']:+.3f} | "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
        else:
            row += [""] * 5
        w.writerow(row + [(time.time() - t0) / 3600])
        log.flush()
    save("final.pt", steps)
    log.close()
    print(f"done: {steps} steps in {(time.time() - t0) / 3600:.2f} h; best held-out loss {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
