"""Tokenize TinyStories (or any .txt corpus) into uint16 token files.

Outputs in ``--out``:
    tokenizer.json   trained byte-level BPE
    train.bin        uint16 tokens, ``<|endoftext|>`` before every document
    val.bin          same for the validation split
    meta.json        vocab size, token counts, bytes/token, timings
    sample.txt       ~20 MB of raw training text (for the tokenizer benchmark)

Examples:
    python scripts/prepare_data.py --dataset tinystories --out data/tinystories
    python scripts/prepare_data.py --text my_corpus.txt --out data/custom --vocab_size 4096
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from tqdm import tqdm

from llm.bpe import Tokenizer
from llm.fast import fast_encoder, has_fastbpe


def tinystories_docs(split: str) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset("roneneldan/TinyStories", split=split)
    # Batched column access: per-row iteration converts Arrow rows one by one and
    # was measured at minutes per 20k rows; batches of a single column are ~100x faster.
    for batch in ds.with_format("arrow").iter(batch_size=10_000):
        for text in batch.column("text").to_pylist():
            text = text.strip()
            if text:
                yield text


def text_file_docs(path: Path, val_fraction: float, split: str) -> Iterator[str]:
    """Documents of a custom corpus: separated by blank lines or <|endoftext|>.

    The last ``val_fraction`` of documents form the validation split.
    """
    raw = path.read_text(encoding="utf-8")
    sep = "<|endoftext|>" if "<|endoftext|>" in raw else "\n\n"
    docs = [d.strip() for d in raw.split(sep) if d.strip()]
    n_val = max(1, int(len(docs) * val_fraction))
    yield from (docs[:-n_val] if split == "train" else docs[-n_val:])


def take_mb(docs: Iterator[str], mb: float) -> list[str]:
    out, n = [], 0
    for d in docs:
        out.append(d)
        n += len(d.encode("utf-8"))
        if n >= mb * 1e6:
            break
    return out


def encode_to_file(tok: Tokenizer, docs: Iterator[str], path: Path, batch: int = 20_000) -> tuple[int, int, int]:
    """Encode documents to ``path``; returns (n_tokens, n_bytes, n_docs)."""
    enc = fast_encoder(tok) if has_fastbpe() else None
    tmp = Path(str(path) + ".tmp")
    n_tok = n_bytes = n_docs = 0
    with open(tmp, "wb") as f, tqdm(desc=path.name, unit=" docs") as bar:
        buf: list[str] = []

        def flush() -> None:
            nonlocal n_tok
            if enc is not None:
                data = enc.encode_batch_u16(buf, tok.eot_id)
            else:
                ids: list[int] = []
                for d in buf:
                    ids.append(tok.eot_id)
                    ids.extend(tok.encode_ordinary(d))
                data = np.asarray(ids, dtype=np.uint16).tobytes()
            f.write(data)
            n_tok += len(data) // 2
            bar.update(len(buf))
            buf.clear()

        for d in docs:
            buf.append(d)
            n_bytes += len(d.encode("utf-8"))
            n_docs += 1
            if len(buf) == batch:
                flush()
        if buf:
            flush()
    tmp.replace(path)
    return n_tok, n_bytes, n_docs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", choices=["tinystories"])
    src.add_argument("--text", type=Path, help="custom UTF-8 corpus")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vocab_size", type=int, default=8192)
    ap.add_argument("--tokenizer_mb", type=float, default=100.0, help="MB of text used to train BPE")
    ap.add_argument("--val_fraction", type=float, default=0.01, help="custom corpus only")
    ap.add_argument("--tokenizer", type=Path, help="reuse an existing tokenizer.json instead of training")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def docs(split: str) -> Iterator[str]:
        if args.dataset == "tinystories":
            return tinystories_docs("train" if split == "train" else "validation")
        return text_file_docs(args.text, args.val_fraction, split)

    meta: dict = {"source": args.dataset or str(args.text), "fastbpe": has_fastbpe()}

    t0 = time.perf_counter()
    if args.tokenizer:
        tok = Tokenizer.load(args.tokenizer)
    else:
        sample = take_mb(docs("train"), args.tokenizer_mb)
        print(f"training BPE (vocab {args.vocab_size}) on {len(sample):,} docs / {args.tokenizer_mb} MB ...")
        tok = Tokenizer.train(sample, args.vocab_size, verbose=True)
        meta["tokenizer_train_seconds"] = round(time.perf_counter() - t0, 1)
        meta["tokenizer_train_mb"] = args.tokenizer_mb
    tok.save(args.out / "tokenizer.json")

    bench = take_mb(docs("train"), 20)
    (args.out / "sample.txt").write_text("\n\n".join(bench), encoding="utf-8")

    for split in ("train", "val"):
        t1 = time.perf_counter()
        n_tok, n_bytes, n_docs = encode_to_file(tok, docs(split), args.out / f"{split}.bin")
        meta[split] = {
            "tokens": n_tok, "bytes": n_bytes, "docs": n_docs,
            "bytes_per_token": round(n_bytes / max(1, n_tok - n_docs), 3),
            "encode_seconds": round(time.perf_counter() - t1, 1),
        }
        print(f"{split}: {n_tok:,} tokens from {n_docs:,} docs ({meta[split]['bytes_per_token']} bytes/token)")

    meta.update(vocab_size=tok.vocab_size, eot_id=tok.eot_id, special_tokens=tok.special_tokens, dtype="uint16")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
