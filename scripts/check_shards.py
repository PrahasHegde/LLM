"""Integrity check of a token-shard directory before paying for GPU time.

Checks every shard: token ids < vocab, each shard starts with <|endoftext|> (shards end on
document boundaries), token totals match meta.json, and the loader crosses a shard boundary
correctly (the batch after the last full batch of shard k comes from the start of shard k+1).

Example:
    python scripts/check_shards.py data/fineweb
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from llm.data import TokenLoader, list_shards


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=1024)
    args = ap.parse_args(argv)
    meta = json.loads((args.data_dir / "meta.json").read_text())
    vocab, eot = meta["vocab_size"], meta["eot_id"]
    problems: list[str] = []
    totals = {}
    for split in ("train", "val"):
        n_tok = n_docs = 0
        shards = list_shards(args.data_dir, split)
        for s in shards:
            a = np.memmap(s, dtype=np.uint16, mode="r")
            mx = int(a.max())
            docs = int((a == eot).sum())
            if mx >= vocab:
                problems.append(f"{s.name}: token id {mx} >= vocab {vocab}")
            if a[0] != eot:
                problems.append(f"{s.name}: does not start with <|endoftext|>")
            n_tok += len(a)
            n_docs += docs
        totals[split] = n_tok
        print(f"{split}: {len(shards)} shard(s), {n_tok:,} tokens, {n_docs:,} docs, "
              f"{n_tok / max(1, n_docs):.0f} tokens/doc")
    for split, key in (("train", "train_tokens"), ("val", "val_tokens")):
        if key in meta and meta[key] != totals[split]:
            problems.append(f"{split}: {totals[split]:,} tokens on disk but meta.json says {meta[key]:,}")

    shards = list_shards(args.data_dir, "train")
    if len(shards) > 1:
        loader = TokenLoader(shards, args.batch_size, args.seq_len)
        step = loader.step_tokens
        n0 = len(np.memmap(shards[0], dtype=np.uint16, mode="r"))
        last_full = (n0 - 1) // step - 1  # index of the last batch that fits in shard 0
        loader.load_state_dict({"epoch": 0, "shard": 0, "pos": last_full * step})
        loader.next_batch()
        x, _ = loader.next_batch()
        first = np.asarray(np.memmap(shards[1], dtype=np.uint16, mode="r")[: args.seq_len], dtype=np.int64)
        if loader.state_dict()["shard"] != 1 or not np.array_equal(x[0].numpy(), first):
            problems.append("loader did not continue at the start of shard 2 after shard 1")
        else:
            print("loader: shard boundary handled (batch after shard 1 starts at shard 2, token 0)")

    if problems:
        print("\nPROBLEMS:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("OK")


if __name__ == "__main__":
    main()
