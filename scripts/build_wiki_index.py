"""Build the BM25 passage index over Simple English Wikipedia (llm/retrieval.py).

Example:
    python scripts/build_wiki_index.py --out data/wiki_index
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from llm.retrieval import BM25Index, chunk_article


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/wiki_index"))
    ap.add_argument("--dataset", default="wikimedia/wikipedia")
    ap.add_argument("--config", default="20231101.simple")
    ap.add_argument("--max_words", type=int, default=120)
    ap.add_argument("--max_chunks", type=int, default=3, help="passages kept per article (lead first)")
    ap.add_argument("--min_words", type=int, default=8, help="drop near-empty stub passages")
    args = ap.parse_args()
    from datasets import load_dataset

    t0 = time.time()
    ds = load_dataset(args.dataset, args.config, split="train")
    passages: list[str] = []
    for batch in ds.with_format("arrow").iter(batch_size=10_000):
        for title, text in zip(batch["title"].to_pylist(), batch["text"].to_pylist()):
            for p in chunk_article(title, text, args.max_words, args.max_chunks):
                if len(p.split()) - len(title.split()) >= args.min_words:
                    passages.append(p)
    t1 = time.time()
    index = BM25Index.build(passages)
    t2 = time.time()
    index.save(args.out)
    meta = {"dataset": f"{args.dataset}/{args.config}", "articles": len(ds), "passages": len(passages),
            "terms": len(index.vocab), "nnz": int(index.weights.nnz), "max_words": args.max_words,
            "max_chunks": args.max_chunks, "chunk_s": round(t1 - t0, 1), "index_s": round(t2 - t1, 1)}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
