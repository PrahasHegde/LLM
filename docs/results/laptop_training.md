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

## Tier 1 run (laptop_small, 2026-12-29)

5000 steps x 65,536 tokens = 327.7M TinyStories tokens. Median 55.7k tokens/s, MFU ~36% (estimated peak),
peak memory 2.25 GB, 1.66 h wall-clock, $0. Validation loss at the end of training (20 batches): 1.486.
Full validation split (4.5M tokens, `scripts/evaluate.py`): loss 1.550, perplexity 4.71, 0.525 bits/byte,
vs OpenAI GPT-2 124M on the same text: 0.853 bits/byte. Report: docs/results/tier1/report.md.
Loss curve: docs/img/tier1_loss.png.

## torch.compile in WSL2 (same GPU)

Eager in WSL: 58.2k tokens/s (laptop_small, steps 10-40). torch.compile not yet measured: Triton needed
`setuptools` (now pinned in cloud/requirements-cloud.txt) and a C compiler (`build-essential`, missing in WSL).
