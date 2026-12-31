# Scaling-law study

Four model sizes trained on the laptop GPU (RTX 3050 Ti 4 GB, WSL, torch.compile) with the Tier 2 recipe except size: FineWeb-Edu, 32,768-token vocabulary, 1024 context, 22.6 training tokens per parameter (the Tier 2 ratio), batch 65,536 tokens, LR `6e-4 * 768 / d` (cap 3e-3), cosine to 10%. Loss = full FineWeb-Edu val split (10.5M tokens), same code as Tier 2. Laws are fitted on the 4 laptop runs only; the Tier 2 cloud run is held out and predicted. One seed per size.

| run | layers x width | params | non-emb params | tokens | train FLOPs | val loss | bits/byte | HellaSwag | hours |
|---|---|---|---|---|---|---|---|---|---|
| s1 | 4 x 128 | 5.0M | 0.85M | 114M | 4.17e+15 | 4.8961 | 1.5326 | 0.2422 | 0.17 |
| s2 | 6 x 192 | 8.9M | 2.66M | 202M | 1.37e+16 | 4.2815 | 1.3402 | 0.2536 | 0.50 |
| s3 | 8 x 256 | 14.8M | 6.43M | 335M | 3.82e+16 | 4.0158 | 1.2571 | 0.2544 | 1.14 |
| s4 | 8 x 384 | 26.7M | 14.16M | 605M | 1.20e+17 | 3.7426 | 1.1715 | 0.2567 | 3.14 |
| tier2 (held out) | 12 x 768 | 110.1M | 84.95M | 2,490M | 1.93e+18 | 3.3125 | 1.0369 | 0.2780 | 3.27 |

## Fits and the held-out prediction

Measured Tier 2 val loss: **3.3125**.

| law | fitted on | E | A | alpha | predicted Tier 2 loss | error |
|---|---|---|---|---|---|---|
| L = A x^-alpha | non-embedding params N | 0.000 | 17.54 | 0.0942 | 3.1434 | -5.10% |
| L = E + A x^-alpha | non-embedding params N | 2.987 | 157.2 | 0.3231 | 3.4182 | +3.19% |
| L = A x^-alpha | training compute C (FLOPs) | 0.000 | 81.47 | 0.0787 | 2.9701 | -10.34% |
| L = E + A x^-alpha | training compute C (FLOPs) | 3.350 | 2.849e+06 | 0.4011 | 3.4813 | +5.10% |
