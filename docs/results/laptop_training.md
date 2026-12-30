# Laptop training measurements (2026-12-29)

RTX 3050 Ti Laptop (4 GB), Windows 11, torch 2.5.1+cu121, bf16 autocast, eager (no torch.compile on Windows).
MFU uses an *estimated* peak of 15 TFLOP/s for this GPU (20 SMs x 512 FLOP/clk x ~1.5 GHz), so treat
absolute MFU as approximate; relative comparisons are fine.

## laptop_small (13.77M params, block 512, 65,536 tokens/step), steps 15-25 of a 25-step run

| micro_batch | grad_accum | step time | tokens/s | MFU (est.) | peak mem |
|---|---|---|---|---|---|
| 8  | 16 | 1.36 s | 48.1k | 31% | 1.27 GB |
| 16 | 8  | 1.31 s | 49.9k | 32% | 2.25 GB |
| 32 | 4  | 1.74 s | 37.6k | 24% | 4.23 GB (spills past 4 GB VRAM -> slower) |

Chosen: micro_batch 16. Projection for the 5000-step Tier 1 run (328M tokens): ~1.8 h.

## gpt2_124m shape on the laptop (20 steps, micro_batch 2, block 1024, vocab 8192 -> 91.25M params)

~9.6-10.5k tokens/s, peak 2.95 GB. Budget stop at step 9 (`--max_budget_usd`) then `--resume` to step 20 worked.

## Real Tier 2 config on the laptop (2026-12-30, WSL2, torch.compile)

gpt2_124m on FineWeb-Edu (vocab 32768, 110.12M params), micro_batch 4, block 1024, 25 steps: **9,400 tokens/s**,
peak 4.48 GB (more than the 4 GB card, so it already spills into shared memory). The full 2.5B tokens would take
about 74 h of nonstop training (~3.1 days), vs a planned ~4.3 h on an A100.

## Tier 1 run (laptop_small, 2026-12-29)

5000 steps x 65,536 tokens = 327.7M TinyStories tokens. Median 55.7k tokens/s, MFU ~36% (estimated peak),
peak memory 2.25 GB, 1.66 h wall-clock, $0. Validation loss at the end of training (20 batches): 1.486.
Full validation split (4.5M tokens, `scripts/evaluate.py`): loss 1.550, perplexity 4.71, 0.525 bits/byte,
vs OpenAI GPT-2 124M on the same text: 0.853 bits/byte. Report: docs/results/tier1/report.md.
Loss curve: docs/img/tier1_loss.png.

## torch.compile in WSL2 (same GPU)

laptop_small, 60 steps, same seed, WSL2 Ubuntu, torch 2.5.1, bf16:

| | eager | torch.compile |
|---|---|---|
| tokens/s (steps 10-60) | 57.4k-58.4k | 109.4k-113.2k (1.93x) |
| peak memory | 2.30 GB | 1.56 GB |
| val loss at step 60 | 4.8056 | 4.8056 |
| wall time incl. compilation | 72.8 s | 69.1 s |

Compiled MFU reads ~72%, which means the 15 TFLOP/s peak used for this GPU is an underestimate: treat laptop
MFU as relative only. Getting there needed `setuptools` (Triton imports it; uv venvs lack it) and a C compiler
(WSL had none; Zig's `cc` from PyPI works). cloud/setup.sh now handles both and checks compile before training.
