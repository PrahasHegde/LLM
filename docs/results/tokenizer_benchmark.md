# Tokenizer benchmark (measured 2026-12-29)

Laptop: Ryzen 7 6800H (16 threads), Windows 11, Python 3.11.3. Tokenizer: TinyStories BPE, vocab 8192.
Text: data/tinystories/sample.txt. Command:

    python scripts/bench_tokenizer.py --tokenizer data/tinystories/tokenizer.json --text data/tinystories/sample.txt --mb 20 --python_mb 2

| encoder | text | tokens | time (s) | tokens/s | MB/s |
|---|---|---|---|---|---|
| bpe.py (1 core, no piece cache) | 0.2 MB | 44,406 | 0.18 | 240,767 | 1.03 |
| bpe.py (1 core, piece cache) | 2.0 MB | 470,594 | 0.35 | 1,352,167 | 5.75 |
| fastbpe (1 thread, piece cache) | 2.0 MB | 470,594 | 0.26 | 1,793,747 | 7.62 |
| fastbpe (16 threads, piece cache) | 19.8 MB | 4,684,722 | 1.20 | 3,907,365 | 16.51 |
| fastbpe (16 threads, encode_batch_u16 -> bytes) | 19.8 MB | 4,801,553 | 0.84 | 5,710,287 | 23.54 |

identical output on 11982 docs: yes; bytes/token = 4.25

Notes: both encoders memoise pre-tokenized pieces; TinyStories has a tiny working vocabulary, so the
cached rows are optimistic. The uncached row is the cost of BPE merging itself. The last row is the path
prepare_data.py / prepare_fineweb.py use (full TinyStories train split: 448M tokens encoded in 82 s).
