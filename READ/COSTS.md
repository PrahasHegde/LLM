# Costs

Hard cap **$50** (target < $30). Phase budgets: Tier 2 <= $20, Tier 3 <= $5.
GPU: A100 80GB on Brev @ $1.68/h. Storage on the instance and any other charges are added as billed.

| date | session | where | GPU-hours | $ | cumulative $ | remaining $ | notes |
|---|---|---|---|---|---|---|---|
| 2026-12-29 | stages 1-3 (tokenizer, model, data prep) | laptop | 0 | 0.00 | 0.00 | 50.00 | all tokenization on the laptop |
| 2026-12-29 | Tier 1 (laptop_small, 328M tokens) + FineWeb/SFT prep + pre-flight | laptop | 0 (1.66 h laptop GPU) | 0.00 | 0.00 | 50.00 | 55.7k tok/s, val 1.550 (full split) |
| 2026-12-30 | ablation sweep (12 runs x 262M tokens, WSL2 + compile) | laptop | 0 (7.7 h laptop GPU) | 0.00 | 0.00 | 50.00 | 121-128k tok/s; READ/results/ablation.md |
| 2026-12-30 | Tier 2 (smoke + 2.5B tok) + Tier 3 SFT (smoke + 65.5M tok), one instance | Brev A100 80GB SXM4 (Massed Compute) @ $1.72/h | ~3.73 (deploy ~10:55 -> delete 14:38 WEST) | 6.41 | 6.41 | 43.59 | Brev console total. Trainer-billed: Tier 2 smoke $0.16 + run $5.62 (3.27 h, 217k tok/s, MFU 54%), Tier 3 smoke $0.10 + run $0.16 = $6.04; remaining $0.37 boot/setup/idle |
| 2026-12-31 | extensions: scaling sweep (4 runs, WSL2 + compile), DPO pilots + run, quantization eval (CPU) | laptop | 0 (4.95 h + 1.64 h laptop GPU) | 0.00 | 6.41 | 43.59 | READ/results/scaling.md, dpo/, quantization/ |

Rules: every cloud session gets a row (start/stop time from the Brev console, not from the script's estimate).
