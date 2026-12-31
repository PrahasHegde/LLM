# Post-training quantization of the Tier 2 model (110M)

Model `hf:prahasH10/gpt2-124m-fineweb/best.pt`. Quality on CPU: the first 250,000 tokens of the FineWeb-Edu val split (whole documents) and the first 1,000 HellaSwag examples. Speed on CPU (Ryzen 7 6800H, 8 threads), batch 1: one 512-token prefill and 200 greedy tokens with the KV cache. Size = `torch.save(state_dict)` bytes (tied embedding stored once).

| variant | what | size (MB) | vs fp32 | val loss | delta loss | bits/byte | top-1 = fp32 | HellaSwag | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | reference | 441 | - | 3.2799 | - | 1.0325 | 100.00% | 0.3390 | 1,243 | 34.2 |
| int8 | ours: int8 weights, one scale per output channel | 110 | 3.99x smaller | 3.2801 | +0.0002 | 1.0326 | 98.88% | 0.3380 | 1,145 | 13.1 |
| int4_g128 | ours: int4 weights, one scale per 128 weights | 57 | 7.74x smaller | 3.3336 | +0.0537 | 1.0494 | 84.81% | 0.3370 | 947 | 5.7 |
| int4_g64 | ours: int4 weights, one scale per 64 weights | 59 | 7.52x smaller | 3.3243 | +0.0444 | 1.0465 | 85.84% | 0.3310 | 955 | 5.6 |
| torch_dynamic_int8 | torch.ao dynamic quantization: int8 weights + activations (fbgemm kernels) | 211 | 2.09x smaller | 3.6833 | +0.4033 | 1.1595 | 65.15% | 0.3390 | 2,163 | 70.4 |
| torch_dynamic_int8_mixed | same, but the MLP down-projections (mlp.c_proj) stay fp32 | 268 | 1.65x smaller | 3.2881 | +0.0082 | 1.0351 | 93.94% | 0.3370 | 1,816 | 64.0 |

## Why activation quantization fails: outliers

Loss increase when only one layer type (all 12 layers) gets torch dynamic int8 (same 102,400 val tokens):

| layer type | delta loss |
|---|---|
| attn.c_attn | +0.0020 |
| attn.c_proj | +0.0012 |
| mlp.c_fc | +0.0024 |
| mlp.c_proj | +0.4033 |

max |x| / median |x| of each layer's input on one 1024-token window:

| layer | attn.c_attn | attn.c_proj | mlp.c_fc | mlp.c_proj |
|---|---|---|---|---|
| 0 | 7 | 145 | 7 | 186 |
| 1 | 34 | 96 | 24 | 872 |
| 2 | 32 | 105 | 24 | 450 |
| 3 | 29 | 136 | 20 | 210 |
| 4 | 26 | 88 | 22 | 183 |
| 5 | 27 | 50 | 20 | 3,252 |
| 6 | 25 | 36 | 21 | 2,503 |
| 7 | 21 | 44 | 20 | 208 |
| 8 | 20 | 21 | 19 | 122 |
| 9 | 19 | 26 | 19 | 223 |
| 10 | 19 | 21 | 19 | 219 |
| 11 | 18 | 16 | 20 | 1,134 |
