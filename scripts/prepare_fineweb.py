"""Tokenize FineWeb-Edu (sample-10BT) on the laptop and upload shards to a private HF dataset.

Pipeline (all on the laptop, $0 of GPU time):
  1. Download sample-10BT parquet files one at a time (cached, so restarts are cheap).
  2. Train a 32768-token BPE on the first ``--tokenizer_mb`` MB of text.
  3. The first ``--val_tokens`` go to ``val_000000.bin``; then ~``--shard_tokens``
     training shards ``train_000001.bin``, ... until ``--tokens`` training tokens.
     Encoding uses the Rust encoder on all cores; shards end on document boundaries.
  4. ``progress.json`` is written after each finished shard: rerunning the script
     resumes from the last finished shard (at most one shard of work is lost).
  5. ``--hub_repo`` uploads everything to a **private** dataset repo (resumable).

Example:
    python scripts/prepare_fineweb.py --tokens 2.5e9 --out data/fineweb \
        --hub_repo <hf-user>/fineweb-edu-2.5B-bpe32k
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from llm.bpe import Tokenizer
from llm.fast import fast_encoder

REPO = "HuggingFaceFW/fineweb-edu"
SUBSET = "sample/10BT/"


def parquet_files() -> list[str]:
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    return sorted(f for f in files if f.startswith(SUBSET) and f.endswith(".parquet"))


def iter_docs(files: list[str], start_file: int, start_row: int, batch_rows: int) -> Iterator[tuple[int, int, list[str]]]:
    """Yield ``(file_idx, next_row, texts)`` batches starting at ``(start_file, start_row)``."""
    for fi in range(start_file, len(files)):
        path = hf_hub_download(REPO, files[fi], repo_type="dataset")
        pf = pq.ParquetFile(path)
        row = 0
        skip = start_row if fi == start_file else 0
        for rb in pf.iter_batches(batch_size=batch_rows, columns=["text"]):
            texts = rb.column(0).to_pylist()
            if row + len(texts) <= skip:
                row += len(texts)
                continue
            if row < skip:
                texts = texts[skip - row :]
                row = skip
            row += len(texts)
            yield fi, row, texts


def write_shard(path: Path, chunks: list[bytes]) -> int:
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        for c in chunks:
            f.write(c)
    tmp.replace(path)
    return sum(len(c) for c in chunks) // 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=float, default=2.5e9, help="training tokens to produce")
    ap.add_argument("--out", type=Path, default=Path("data/fineweb"))
    ap.add_argument("--vocab_size", type=int, default=32768)
    ap.add_argument("--tokenizer_mb", type=float, default=200.0)
    ap.add_argument("--val_tokens", type=float, default=10e6)
    ap.add_argument("--shard_tokens", type=float, default=100e6)
    ap.add_argument("--batch_rows", type=int, default=1024, help="docs per encode batch (shard size granularity)")
    ap.add_argument("--hub_repo", help="private HF dataset repo id to upload to")
    ap.add_argument("--upload_only", action="store_true")
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    prog_path = out / "progress.json"

    if not args.upload_only:
        files = parquet_files()
        print(f"{len(files)} parquet files in {REPO}/{SUBSET}")

        tok_path = out / "tokenizer.json"
        if tok_path.exists():
            tok = Tokenizer.load(tok_path)
        else:
            t0 = time.perf_counter()
            sample, n = [], 0
            for _, _, texts in iter_docs(files, 0, 0, args.batch_rows):
                for t in texts:
                    sample.append(t)
                    n += len(t.encode("utf-8"))
                if n >= args.tokenizer_mb * 1e6:
                    break
            print(f"training BPE vocab={args.vocab_size} on {n/1e6:.0f} MB ({len(sample):,} docs) ...")
            tok = Tokenizer.train(sample, args.vocab_size, verbose=True)
            tok.save(tok_path)
            print(f"tokenizer trained in {time.perf_counter() - t0:.0f}s")
            del sample
        enc = fast_encoder(tok)

        prog = json.loads(prog_path.read_text()) if prog_path.exists() else {
            "file": 0, "row": 0, "next_shard": 0, "train_tokens": 0, "val_tokens": 0, "bytes": 0,
            "seconds": 0.0,
        }
        if prog["train_tokens"] >= args.tokens:
            print("already complete")
        else:
            t_start = time.perf_counter() - prog["seconds"]
            chunks: list[bytes] = []
            buffered = n_bytes = 0
            for fi, row, texts in iter_docs(files, prog["file"], prog["row"], args.batch_rows):
                data = enc.encode_batch_u16(texts, tok.eot_id)
                chunks.append(data)
                buffered += len(data) // 2
                n_bytes += sum(len(t.encode("utf-8")) for t in texts)
                is_val = prog["next_shard"] == 0
                target = args.val_tokens if is_val else args.shard_tokens
                remaining = args.tokens - prog["train_tokens"]
                if buffered >= target or (not is_val and buffered >= remaining):
                    name = f"{'val' if is_val else 'train'}_{prog['next_shard']:06d}.bin"
                    n = write_shard(out / name, chunks)
                    prog["val_tokens" if is_val else "train_tokens"] += n
                    prog.update(file=fi, row=row, next_shard=prog["next_shard"] + 1)
                    prog["bytes"] += n_bytes
                    prog["seconds"] = round(time.perf_counter() - t_start, 1)
                    prog_path.write_text(json.dumps(prog, indent=2))
                    rate = (prog["train_tokens"] + prog["val_tokens"]) / max(prog["seconds"], 1e-9)
                    print(f"wrote {name}: {n:,} tokens | train total {prog['train_tokens']/1e9:.2f}B "
                          f"| {rate/1e6:.2f}M tok/s overall")
                    chunks, buffered, n_bytes = [], 0, 0
                    if prog["train_tokens"] >= args.tokens:
                        break
        meta = {
            "source": f"{REPO} ({SUBSET})", "vocab_size": tok.vocab_size, "eot_id": tok.eot_id,
            "special_tokens": tok.special_tokens, "dtype": "uint16", **prog,
            "bytes_per_token": round(prog["bytes"] / max(1, prog["train_tokens"] + prog["val_tokens"]), 3),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta, indent=2))

    if args.hub_repo:
        api = HfApi()
        api.create_repo(args.hub_repo, repo_type="dataset", private=True, exist_ok=True)
        print(f"uploading {out} -> {args.hub_repo} (private, resumable) ...")
        api.upload_large_folder(
            repo_id=args.hub_repo, folder_path=str(out), repo_type="dataset",
            allow_patterns=["*.bin", "tokenizer.json", "meta.json"],
        )
        print("upload complete")


if __name__ == "__main__":
    main()
