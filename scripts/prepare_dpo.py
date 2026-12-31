"""Tokenize preference pairs for DPO: HuggingFaceH4/ultrafeedback_binarized (MIT) -> data/dpo.

Keeps pairs whose chosen reply scored strictly higher than the rejected one (ties carry no preference)
and where both conversations fit the model's context. Uses the SFT tokenizer and chat template.

    python scripts/prepare_dpo.py                       # train_prefs + test_prefs
    python scripts/prepare_dpo.py --max_pairs 200       # quick check
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from llm.bpe import Tokenizer
from llm.dpo import encode_pair, save_pairs
from llm.fast import fast_encoder, has_fastbpe

REPO = "HuggingFaceH4/ultrafeedback_binarized"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="data/sft/tokenizer.json")
    ap.add_argument("--out_dir", type=Path, default=Path("data/dpo"))
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--max_pairs", type=int, default=0, help="per split; 0 = all")
    args = ap.parse_args(argv)
    tok = Tokenizer.load(args.tokenizer)
    if has_fastbpe():  # same tokens as the reference encoder (tests/test_fastbpe.py), ~20x faster
        enc = fast_encoder(tok)
        probe = "Héllo wörld 123 <|end|> — ok?\n\n  x"
        if enc.encode_ordinary(probe) == tok.encode_ordinary(probe):
            tok.encode_ordinary = enc.encode_ordinary  # type: ignore[method-assign]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict = {"source": REPO, "max_len": args.max_len, "tokenizer": args.tokenizer, "splits": {}}
    for split, name in (("train_prefs", "train"), ("test_prefs", "test")):
        t0 = time.time()
        table = pq.read_table(hf_hub_download(REPO, f"data/{split}-00000-of-00001.parquet", repo_type="dataset"),
                              columns=["chosen", "rejected", "score_chosen", "score_rejected"])
        if args.max_pairs:
            table = table.slice(0, args.max_pairs)
        pairs, ties, too_long = [], 0, 0
        for batch in table.to_batches(max_chunksize=2048):
            for ex in batch.to_pylist():
                if not ex["score_chosen"] > ex["score_rejected"]:
                    ties += 1
                    continue
                p = encode_pair(tok, ex["chosen"], ex["rejected"], args.max_len)
                if p is None:
                    too_long += 1
                    continue
                pairs.append(p)
        save_pairs(args.out_dir / f"{name}.npz", pairs)
        n_tok = sum(len(p[0]) + len(p[2]) for p in pairs)
        meta["splits"][name] = {"rows": table.num_rows, "ties_dropped": ties, "too_long_or_invalid": too_long,
                                "pairs": len(pairs), "tokens": n_tok}
        print(f"{name}: {table.num_rows:,} rows -> {len(pairs):,} pairs ({ties:,} ties, {too_long:,} too long/invalid), "
              f"{n_tok / 1e6:.1f}M tokens, {time.time() - t0:.0f} s", flush=True)
    shutil.copy(args.tokenizer, args.out_dir / "tokenizer.json")
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
