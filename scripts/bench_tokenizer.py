"""Benchmark the reference Python BPE encoder against the Rust fastbpe encoder.

Example:
    python scripts/bench_tokenizer.py --tokenizer data/tinystories/tokenizer.json \
        --text data/tinystories/sample.txt --mb 20
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from llm.bpe import Tokenizer
from llm.fast import fast_encoder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--text", required=True, help="UTF-8 text file; documents separated by blank lines")
    ap.add_argument("--mb", type=float, default=10.0, help="megabytes of text to encode")
    ap.add_argument("--python_mb", type=float, default=2.0, help="MB for the slow Python encoder")
    args = ap.parse_args()

    tok = Tokenizer.load(args.tokenizer)
    raw = Path(args.text).read_text(encoding="utf-8")[: int(args.mb * 1e6)]
    docs = [d for d in raw.split("\n\n") if d]
    n_bytes = sum(len(d.encode("utf-8")) for d in docs)

    py_docs, acc = [], 0
    for d in docs:
        if acc >= args.python_mb * 1e6:
            break
        py_docs.append(d)
        acc += len(d.encode("utf-8"))
    t0 = time.perf_counter()
    py_ids = [tok.encode_ordinary(d) for d in py_docs]
    t_py = time.perf_counter() - t0
    py_tokens = sum(map(len, py_ids))

    enc = fast_encoder(tok)
    t0 = time.perf_counter()
    single = [enc.encode_ordinary(d) for d in py_docs]
    t_rs1 = time.perf_counter() - t0
    assert single == py_ids, "fastbpe output differs from reference!"

    t0 = time.perf_counter()
    batch = enc.encode_batch(docs)
    t_rsN = time.perf_counter() - t0
    rs_tokens = sum(map(len, batch))

    cores = os.cpu_count()
    print(f"| encoder | text | tokens | time (s) | tokens/s | MB/s |")
    print(f"|---|---|---|---|---|---|")
    print(f"| bpe.py (1 core) | {acc/1e6:.1f} MB | {py_tokens:,} | {t_py:.2f} | {py_tokens/t_py:,.0f} | {acc/1e6/t_py:.2f} |")
    print(f"| fastbpe (1 thread) | {acc/1e6:.1f} MB | {py_tokens:,} | {t_rs1:.2f} | {py_tokens/t_rs1:,.0f} | {acc/1e6/t_rs1:.2f} |")
    print(f"| fastbpe ({cores} threads) | {n_bytes/1e6:.1f} MB | {rs_tokens:,} | {t_rsN:.2f} | {rs_tokens/t_rsN:,.0f} | {n_bytes/1e6/t_rsN:.2f} |")
    print(f"\nidentical output on {len(py_docs)} docs: yes; bytes/token = {acc/py_tokens:.2f}")


if __name__ == "__main__":
    main()
