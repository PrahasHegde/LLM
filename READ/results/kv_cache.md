# KV-cache benchmark (measured 2026-12-29)

`python scripts/sample.py --model <ckpt> --benchmark [--device cpu]`: greedy decoding of the prompt
"Once upon a time", with the KV cache vs a full recompute of the sequence at every step. fp32, so
"identical" checks the cache logic exactly (under bf16 the two paths round differently and greedy
outputs can diverge after a few hundred tokens: measured at 480 tokens on the GPU; fp32 matched).
Laptop: RTX 3050 Ti Laptop 4 GB, Ryzen 7 6800H, Windows 11, eager PyTorch 2.5.1, batch size 1.

## Tier 1 model (13.8M params, block 512), GPU
| new tokens | no cache (tok/s) | KV cache (tok/s) | speed-up | identical |
|---|---|---|---|---|
| 64 | 149 | 137 | 0.9x | yes |
| 256 | 141 | 136 | 1.0x | yes |
| 480 | 149 | 137 | 0.9x | yes |

## Tier 1 model, CPU
| new tokens | no cache (tok/s) | KV cache (tok/s) | speed-up | identical |
|---|---|---|---|---|
| 64 | 92 | 144 | 1.6x | yes |
| 256 | 53 | 139 | 2.6x | yes |
| 480 | 34 | 141 | 4.1x | yes |

## OpenAI GPT-2 124M (block 1024), GPU
| new tokens | no cache (tok/s) | KV cache (tok/s) | speed-up | identical |
|---|---|---|---|---|
| 128 | 133 | 117 | 0.9x | yes |
| 512 | 66 | 111 | 1.7x | yes |
| 1000 | 37 | 114 | 3.1x | yes |

Reading: without a cache each step re-processes the whole sequence (O(T^2) attention and O(T) matmul
work per step), so its speed falls with length; with the cache each step processes one token (O(T)
attention), so its speed stays flat. On the laptop GPU a decode step of these small models is bound by
CPU-side dispatch (~500 PyTorch ops x ~13 us = ~6.7 ms per token, measured with torch.profiler), which
hides the compute saved until sequences get long (GPT-2: 1.7x at 512 tokens, 3.1x at 1000). CUDA graphs
or `torch.compile(mode="reduce-overhead")` would remove that overhead; not used here.
