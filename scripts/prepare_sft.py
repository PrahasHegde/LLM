"""Build SFT data: chat template + assistant-only loss mask, optional upload to HF.

Outputs in ``--out``:
    sft_train.bin / sft_train_mask.bin    uint16 tokens / uint8 mask (1 = train on token)
    sft_val.bin   / sft_val_mask.bin
    tokenizer.json, meta.json

Example:
    python scripts/prepare_sft.py --tokenizer data/fineweb/tokenizer.json \
        --out data/sft --n_train 50000 --hub_repo <hf-user>/smol-smoltalk-sft-bpe32k
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm

from llm.bpe import Tokenizer
from llm.data import write_tokens
from llm.sft_data import render_chat, valid_conversation


def build(tok: Tokenizer, rows: list[dict], out: Path, split: str) -> dict:
    """Render, mask and write one split. Per-conversation uint16/uint8 arrays keep RAM small
    (Python int lists cost ~36 bytes per token; ~55M tokens would need several GB)."""
    ids: list[np.ndarray] = []
    mask: list[np.ndarray] = []
    kept = 0
    for row in tqdm(rows, desc=split):
        msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
        if not valid_conversation(msgs):
            continue
        a, b = render_chat(tok, msgs)
        ids.append(np.asarray(a, dtype=np.uint16))
        mask.append(np.asarray(b, dtype=np.uint8))
        kept += 1
    all_ids, all_mask = np.concatenate(ids), np.concatenate(mask)
    write_tokens(out / f"sft_{split}.bin", all_ids)
    all_mask.tofile(out / f"sft_{split}_mask.bin")
    return {"conversations": kept, "tokens": int(all_ids.size), "trained_tokens": int(all_mask.sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/sft"))
    ap.add_argument("--dataset", default="HuggingFaceTB/smol-smoltalk")
    ap.add_argument("--n_train", type=int, default=50_000)
    ap.add_argument("--n_val", type=int, default=1_000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--hub_repo", help="private HF dataset repo id to upload to")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from datasets import get_dataset_split_names, load_dataset

    tok = Tokenizer.load(args.tokenizer)
    train = load_dataset(args.dataset, split="train")
    rng = random.Random(args.seed)
    idx = list(range(len(train)))
    rng.shuffle(idx)
    # select(...).to_list() converts in one Arrow batch; ds[i] per row is ~100x slower.
    if "test" in get_dataset_split_names(args.dataset):
        val_ds = load_dataset(args.dataset, split="test")
        val_rows = val_ds.select(range(min(args.n_val, len(val_ds)))).to_list()
        train_rows = train.select(idx[: args.n_train]).to_list()
    else:  # carve validation out of the shuffled train split (disjoint)
        val_rows = train.select(idx[: args.n_val]).to_list()
        train_rows = train.select(idx[args.n_val : args.n_val + args.n_train]).to_list()

    meta = {"dataset": args.dataset, "seed": args.seed, "vocab_size": tok.vocab_size}
    meta["train"] = build(tok, train_rows, args.out, "train")
    meta["val"] = build(tok, val_rows, args.out, "val")
    shutil.copy(args.tokenizer, args.out / "tokenizer.json")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    if args.hub_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.hub_repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(repo_id=args.hub_repo, folder_path=str(args.out), repo_type="dataset")
        print(f"uploaded to {args.hub_repo} (private)")


if __name__ == "__main__":
    main()
