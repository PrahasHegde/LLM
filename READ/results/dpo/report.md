# DPO on top of the SFT chat model

Direct Preference Optimization (Rafailov et al., 2023) on the Tier 3 chat model
([prahasH10/gpt2-124m-chat](https://huggingface.co/prahasH10/gpt2-124m-chat)), trained on the laptop GPU (RTX 3050
Ti, 4 GB, Windows, no compile) for $0. Code: [llm/dpo.py](../../../llm/dpo.py),
[scripts/train_dpo.py](../../../scripts/train_dpo.py), [scripts/eval_dpo.py](../../../scripts/eval_dpo.py).

## Setup

| | |
|---|---|
| data | UltraFeedback binarized (`train_prefs`), chat template of Tier 3, only the final assistant reply is scored |
| pairs | 47,436 train pairs after dropping ties (7,387) and pairs over 1024 tokens (6,312); 1,541 held-out test pairs |
| used | 16,000 train pairs (one pass, shuffled), 500 steps x 32 pairs |
| objective | `-log sigmoid(beta * [(log pi_c - log ref_c) - (log pi_r - log ref_r)])`, beta 0.1 |
| reference | the SFT model, frozen; its log-probs were computed once and cached, so only one model is in GPU memory |
| optimizer | AdamW, lr 5e-6 (picked by pilots, below), 10% warmup, cosine to 0, grad clip 1.0, bf16 autocast |
| time | 0.71 h training + ~10 min reference log-probs |

**Learning-rate pilots** (4,800 pairs, 150 steps, 500 held-out pairs):

| lr | held-out loss | reward accuracy | margin |
|---|---|---|---|
| 1e-6 | 0.6566 | 0.606 | +0.098 |
| 5e-6 | **0.6475** | 0.616 | **+0.206** |

## Preference metrics (1,000 held-out pairs)

![DPO](../../../docs/img/dpo.png)

| | step 0 (= SFT) | best (step 450) |
|---|---|---|
| DPO loss | 0.6931 | **0.6107** |
| reward accuracy (chosen ranked above rejected) | - (all rewards 0) | **0.663** |
| reward margin | 0 | +0.366 |
| implicit reward, chosen / rejected | 0 / 0 | -0.127 / -0.493 |

- **It learned more than length.** In the held-out pairs the chosen reply is longer 58.5% of the time, so "the longer
  reply wins" scores 0.585. DPO's implicit reward scores 0.663.
- **Both rewards fall.** The model lowers the probability of the chosen replies too, only less than that of the
  rejected ones. This is the usual DPO pattern: the loss only sees the difference.

## Behaviour (sampled replies, temperature 0.7, top-k 50, same seed per prompt, max 256 tokens)

| | SFT, 30 chat prompts | DPO, 30 chat prompts | SFT, 100 held-out UltraFeedback prompts | DPO, 100 held-out |
|---|---|---|---|---|
| mean reply tokens | 186 | **247** | 210 | **240** |
| ended on its own | 57% | **17%** | 39% | **15%** |
| looping (a 4-gram 3+ times) | 67% | **97%** | 82% | 89% |
| distinct 4-grams | 0.859 | 0.807 | 0.738 | 0.774 |
| "Here's a revised version" | 0% | 0% | 11% | 9% |

**The finding: DPO bought preference accuracy with length.** UltraFeedback's chosen replies are 20% longer than the
rejected ones (274 vs 229 tokens on average, longer in 56.7% of pairs). The policy learned that signal. Short,
correct-shaped SFT answers became long rambles:

| prompt | SFT | DPO |
|---|---|---|
| Translate 'good morning' into Spanish. | "Hello! How can I help you today?" (ends, 10 tokens) | "To translate the phrase "good morning" into Spanish, you can use the following steps: 1. **Translate the phrase "crucial for our happiness and well-being" ..." (256 tokens, cut) |
| Hi! How are you today? | "Hi, I'm here to help you with any of your questions. ..." (ends, 32 tokens) | "I'm excited to chat with you about your upcoming project. Let's dive in ..." (256 tokens, cut) |

Neither model is factually reliable; both answers to "Translate 'good morning'" are wrong. At 110M parameters,
DPO cannot add knowledge the model does not have. What it can change, it did: it moved probability toward the
surface features that correlate with "chosen", and length is the strongest one.

**What would fix it** (not run): length-normalised objectives (SimPO, or R-DPO's length penalty), filtering pairs to
similar lengths, a larger beta to stay closer to the reference, or a reward model with a length control.

## Files

- [behaviour.json](behaviour.json): the table above.
- [replies.json](replies.json): every reply from both models.
- [blind_pairs.md](blind_pairs.md): the same replies as A/B pairs in random order; the key is in
  [blind_key.json](blind_key.json), for anyone who wants to judge before looking.
- [train_log.csv](train_log.csv): the training log; [pilot_lr1e-6.csv](pilot_lr1e-6.csv), [pilot_lr5e-6.csv](pilot_lr5e-6.csv): the pilots.
