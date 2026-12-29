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


class _NoCache(dict):
    """Drop-in for Tokenizer._cache that never stores: measures cold BPE merging."""

    def __setitem__(self, key: str, value: list[int]) -> None:
        pass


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
    # Both encoders memoise pre-tokenized pieces. Natural text repeats pieces a lot
    # (TinyStories extremely so), so report the uncached merge cost as well.
    cold_docs = py_docs[: max(1, len(py_docs) // 10)]
    cold_bytes = sum(len(d.encode("utf-8")) for d in cold_docs)
    tok._cache = _NoCache()
    t0 = time.perf_counter()
    cold_tokens = sum(len(tok.encode_ordinary(d)) for d in cold_docs)
    t_cold = time.perf_counter() - t0
    tok._cache = {}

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

    # The path the prep scripts use: one contiguous uint16 buffer, no Python int objects.
    t0 = time.perf_counter()
    u16 = enc.encode_batch_u16(docs, tok.eot_id)
    t_u16 = time.perf_counter() - t0
    u16_tokens = len(u16) // 2

    cores = os.cpu_count()
    print(f"| encoder | text | tokens | time (s) | tokens/s | MB/s |")
    print(f"|---|---|---|---|---|---|")
    print(f"| bpe.py (1 core, no piece cache) | {cold_bytes/1e6:.1f} MB | {cold_tokens:,} | {t_cold:.2f} | {cold_tokens/t_cold:,.0f} | {cold_bytes/1e6/t_cold:.2f} |")
    print(f"| bpe.py (1 core, piece cache) | {acc/1e6:.1f} MB | {py_tokens:,} | {t_py:.2f} | {py_tokens/t_py:,.0f} | {acc/1e6/t_py:.2f} |")
    print(f"| fastbpe (1 thread, piece cache) | {acc/1e6:.1f} MB | {py_tokens:,} | {t_rs1:.2f} | {py_tokens/t_rs1:,.0f} | {acc/1e6/t_rs1:.2f} |")
    print(f"| fastbpe ({cores} threads, piece cache) | {n_bytes/1e6:.1f} MB | {rs_tokens:,} | {t_rsN:.2f} | {rs_tokens/t_rsN:,.0f} | {n_bytes/1e6/t_rsN:.2f} |")
    print(f"| fastbpe ({cores} threads, encode_batch_u16 -> bytes) | {n_bytes/1e6:.1f} MB | {u16_tokens:,} | {t_u16:.2f} | {u16_tokens/t_u16:,.0f} | {n_bytes/1e6/t_u16:.2f} |")
    print(f"\nidentical output on {len(py_docs)} docs: yes; bytes/token = {acc/py_tokens:.2f}")


if __name__ == "__main__":
    main()
