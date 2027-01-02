# GPT from scratch: tokenizer, model, training and chat fine-tuning for $6.41

[![tests](https://github.com/PrahasHegde/LLM/actions/workflows/ci.yml/badge.svg)](https://github.com/PrahasHegde/LLM/actions/workflows/ci.yml)
· **Models:** [gpt2-124m-fineweb](https://huggingface.co/prahasH10/gpt2-124m-fineweb) (base) ·
[gpt2-124m-chat](https://huggingface.co/prahasH10/gpt2-124m-chat) (chat) · **Demo:** [run locally](#try-it) ·
**Guide:** [READ/developer_guide.md](READ/developer_guide.md)

A GPT-style language model built end to end in PyTorch, without Hugging Face `transformers`, `tiktoken` or
`sentencepiece`:
- a byte-level BPE tokenizer, with a Rust encoder that matches the Python reference token for token;
- a configurable decoder-only transformer;
- a training loop with exact resume and dollar limits;
- evaluation against OpenAI's GPT-2 with the *same* code;
- supervised fine-tuning into a chat model;
- experiments on top: a scaling law that predicts the cloud run, int8/int4 quantization, DPO preference tuning,
  and retrieval (RAG) from Simple English Wikipedia for factual questions.

Everything that does not need a large GPU ran on a 4 GB laptop. The one cloud session was smoke-tested, capped in
dollars and cost **$6.41 of a $50 budget**.

## Highlights

- **110M-parameter model pretrained from scratch on 2.5B tokens** of FineWeb-Edu: one A100, 3.27 h, 54% MFU,
  $5.62.
- **Within 0.6% of OpenAI GPT-2 124M** on bits per byte on the same FineWeb-Edu validation text (1.0369 vs
  1.0311), with 11% fewer parameters. GPT-2 keeps the lead on HellaSwag (0.297 vs 0.278).
- **Beyond the tutorials** (laptop, $0):
  - a **scaling law** fitted on four laptop runs (5M-27M) predicted the held-out cloud run's loss **within 3.2%**;
  - **int8/int4 quantization from scratch**: int8 is 4x smaller for +0.0002 loss. One layer type's activation
    outliers (3,252x the median) explain why naive int8 activations cost +0.40;
  - **DPO preference tuning**: held-out reward accuracy 0.663, above the 0.585 a length heuristic reaches. It also
    made replies 33% longer, a measured case of DPO's length bias;
  - **simple facts and retrieval**: on 80 easy questions the chat model answers 20-28%, although the base model
    picks the right answer of 4 in 55-65%. A from-scratch BM25 search over Simple English Wikipedia puts the answer
    in the top 3 passages for 73-83%, but the fine-tuned reader extracts it too rarely: 25% on held-out questions.
- **Chat model by SFT in 6 minutes** ($0.16). It learned the assistant format; at this size it did not learn
  reliable facts. Both are shown below with real outputs.
- **Controlled ablation** (6 variants x 2 seeds): the GPT-2 block recipe is worse than RoPE + RMSNorm + SwiGLU by
  +0.035 validation loss, about 15x the seed noise.
- **Engineering:**
  - the Rust tokenizer is 23.7x faster than the uncached Python reference;
  - interrupted-and-resumed training is bit-exact;
  - 9 bugs were caught on the laptop before they could cost GPU time;
  - 146 tests run in CI.

## Contents

[Results](#results) · [Tier 2: pretraining](#tier-2-pretraining-analysis) · [Tier 3: chat fine-tuning](#tier-3-chat-fine-tuning-analysis) ·
[Scaling laws](#scaling-laws-predicting-the-cloud-run-from-the-laptop) ·
[DPO](#preference-tuning-dpo-it-worked-and-it-found-the-length-bias) ·
[Facts and RAG](#simple-facts-and-retrieval-rag-it-finds-the-answer-but-cannot-read-it-out) ·
[Quantization](#quantization-int8-and-int4-from-scratch-and-why-int8-activations-break) · [Ablations](#ablations) · [Tier 1](#tier-1-the-pipeline-on-a-laptop) · [Efficiency and cost](#efficiency-and-cost) ·
[Engineering](#engineering) · [Architecture](#architecture) · [Try it](#try-it) · [Reproduce](#reproduce) ·
[Layout](#repository-layout) · [What I learned](#what-i-learned) · [Limitations](#limitations-and-next-steps)

## Results

Every number comes from logs and reports in [READ/results/](READ/results/); nothing is estimated or copied from
elsewhere. OpenAI's GPT-2 is scored by loading its weights into our own model class and running the same
evaluation.

| model | params | data | tokens | val loss | bits/byte | HellaSwag acc_norm | hardware | time | cost |
|---|---|---|---|---|---|---|---|---|---|
| **Tier 1** (ours) | 13.8M | TinyStories | 328M | 1.550 (ppl 4.71) | 0.525 | 0.272 | RTX 3050 Ti laptop, 4 GB | 1.66 h | $0 |
| OpenAI GPT-2 124M, on TinyStories val | 124.4M | WebText | - | 2.385 (own tokenizer) | 0.853 | 0.297 | - | - | - |
| **Tier 2** (ours) | 110.1M | FineWeb-Edu | 2.5B | 3.313 (ppl 27.5) | 1.0369 | 0.278 | 1x A100 80 GB | 3.27 h | $5.62 |
| OpenAI GPT-2 124M, on FineWeb-Edu val | 124.4M | WebText | - | 3.293 (own tokenizer) | **1.0311** | **0.297** | - | - | - |
| **Tier 3** chat (ours, SFT of Tier 2) | 110.1M | smol-smoltalk | 65.5M | 1.873 (assistant tokens) | - | - | same A100 | 0.094 h | $0.16 |

How to read it:
- **Bits per byte** is the total loss on the same text, in bits, divided by its UTF-8 length. It is the fair
  comparison between models with different tokenizers; per-token loss and perplexity are not.
- **HellaSwag** (acc_norm) is scored completion-style on all 10,042 validation examples. Random chance is 0.25.
  GPT-2 124M scores 0.2972 under our code.
- **Validation sets:** the TinyStories val split (4.5M tokens), and 10,240 FineWeb-Edu documents (48.4 MB, held
  out from training).

## Tier 2: pretraining analysis

A GPT-2-small-shaped model (12 layers, 12 heads, 768 wide, 1024 context, 32k vocabulary) trained on 2.5B tokens of
FineWeb-Edu, with batches of 524,288 tokens for 4,768 steps.

![Tier 2 loss](docs/img/tier2_loss.png)

- **No overfitting:** single pass over the data. Final train loss 3.28 vs validation 3.29; the two curves overlap
  for the whole run.
- **Compute-optimal scale:** 2.5B tokens for 110M parameters is ~23 tokens per parameter, close to the
  Chinchilla optimum of ~20. Training compute was 1.94e18 FLOPs.
- **Same compression as GPT-2 with a smaller vocabulary:** on the 48.4 MB validation text our 32,768-entry
  tokenizer produces 10,509,122 tokens, GPT-2's 50,257-entry tokenizer 10,513,012 (4.61 bytes/token both). The
  smaller vocabulary saves 13.4M embedding parameters, which is most of the 11% parameter difference between the
  two models.

**HellaSwag during training** (all 10,042 examples, every 250M tokens):

| tokens | 250M | 500M | 750M | 1.0B | 1.25B | 1.5B | 1.75B | 2.0B | 2.25B | 2.5B |
|---|---|---|---|---|---|---|---|---|---|---|
| acc_norm | 0.243 | 0.251 | 0.259 | 0.264 | 0.263 | 0.272 | 0.271 | 0.275 | 0.277 | 0.279 |

![Tier 2 HellaSwag](docs/img/tier2_hellaswag.png)

- The curve rises steadily but slowly: +0.001 to +0.004 per 250M tokens over the last 750M.
- The remaining gap to GPT-2 (0.297) most likely reflects GPT-2's much larger training budget. This run cannot
  separate that from data or architecture effects.
- Extending to 5B tokens would cost ~$5.60 more for an expected few points of HellaSwag. That is not worth it
  without a stronger signal, so it was not done.

## Tier 3: chat fine-tuning analysis

Supervised fine-tuning of the Tier 2 model on 49,972 conversations from smol-smoltalk:
- 46.7M tokens per pass over the data, of which 33.4M are assistant replies and carry the loss;
- 1,000 steps of 65,536 tokens (1.4 passes);
- learning rate 5e-5, cosine to 0.

![Tier 3 loss](docs/img/tier3_loss.png)

- **Fast adaptation:** held-out loss on assistant tokens fell from 2.78 to 2.14 in the first 100 steps (6.6M
  tokens), and reached 1.873 at the end.
- **The second pass adds little:** from the start of the second pass (~step 713) to the end, validation improved
  only from 1.884 to 1.873, while training loss kept falling (1.80 at the end). That gap is the start of
  memorization, so more passes would not help.
- **A bug the masks caused:** 11.7% of the 1024-token training windows contain no assistant token at all. A
  per-micro-batch mean loss is 0/0 there, which made the first laptop SFT test go NaN at step 8. The trainer now
  divides the summed loss by the number of trained tokens in the whole step. Regression tests cover it.

**Base vs SFT on 30 fixed prompts** (temperature 0.7, same seed; full table in
[READ/results/tier3/report.md](READ/results/tier3/report.md)). Excerpts from the SFT model, cut with "...":

| prompt | SFT reply |
|---|---|
| What is the capital of France? | The capital of France is Paris. It is a city that is a UNESCO World Heritage Site, ... The capital was founded in 1804 ... |
| Give me three tips for better sleep. | Sure, here are 5 tips for better sleep: 1. Use Sleep-Enhanced Sleep Supplements ... 2. Get enough Sleep: ... Aim for 7-9 hours of sleep per night. ... |
| What is the largest planet in our solar system? | The largest planet in our solar system is our Sun, which is a tiny, massive star ... |
| Write a haiku about the ocean. | Here's a revised version of the poem in a more formal tone: ... |

- **Format: learned.** Given the chat template, the base model produces garbage (`ſſſſ...`): its `<|user|>` and
  `<|assistant|>` embeddings were never trained. After SFT, replies are in assistant style, often "Sure, here's
  ..." with numbered lists, and short answers end their turn.
- **Content: mostly not.** Facts are often wrong (the Sun as a planet, five tips when asked for three), and lists
  repeat.
- **A habit from the data:** 6 of 30 replies start with "Here's a revised version", copied from the rewriting
  tasks in the SFT set.
- At 110M parameters and 2.5B pretraining tokens this is expected: SFT teaches behaviour, not knowledge.

## Scaling laws: predicting the cloud run from the laptop

Can four small runs on a 4 GB laptop GPU predict what the $5.62 cloud run would reach? Four sizes (5M to 27M
parameters) were trained with the Tier 2 recipe, changing only the size: same data, tokenizer and context, and the
same 22.6 tokens per parameter. Power laws were fitted to the four laptop points only. The Tier 2 run was held out
and predicted: 6x more non-embedding parameters and 16x more compute than the largest fitted run. 4.95 GPU-hours
in WSL with `torch.compile`, $0 ([full report](READ/results/scaling.md)).

![Scaling](docs/img/scaling.png)

| run | layers x width | params (non-embedding) | tokens | val loss | bits/byte | HellaSwag |
|---|---|---|---|---|---|---|
| s1 | 4 x 128 | 5.0M (0.85M) | 114M | 4.896 | 1.533 | 0.242 |
| s2 | 6 x 192 | 8.9M (2.66M) | 202M | 4.282 | 1.340 | 0.254 |
| s3 | 8 x 256 | 14.8M (6.43M) | 335M | 4.016 | 1.257 | 0.254 |
| s4 | 8 x 384 | 26.7M (14.16M) | 605M | 3.743 | 1.172 | 0.257 |
| **Tier 2, held out** | 12 x 768 | 110.1M (84.95M) | 2,490M | **3.313** | 1.037 | 0.278 |

| law (fitted on s1-s4) | predicted Tier 2 loss | error |
|---|---|---|
| L = E + A N^-alpha (non-embedding params) | 3.418 | **+3.2%** |
| L = A N^-alpha | 3.143 | -5.1% |
| L = E + A C^-alpha (training FLOPs) | 3.481 | +5.1% |
| L = A C^-alpha | 2.970 | -10.3% |

- **The best law predicted the cloud run within 3.2%** from $0 of laptop compute. Before paying for a run, this
  is the check that says whether its result is plausible.
- **The two forms bracket the truth.** The pure power laws are too optimistic (they assume no floor), and the
  saturating ones too pessimistic. Their fitted floors E (2.99 and 3.35) are not credible: 3.35 is above the loss
  Tier 2 actually reached. Four points over a 17x range of N cannot pin the floor down.
- **Non-embedding parameters are the right x.** At this vocabulary, the embedding is 83% of s1's parameters and
  23% of Tier 2's. Counting it would bend the curve (Kaplan et al. 2020 use non-embedding N for this reason).
- **Loss moves before HellaSwag does.** Loss falls by 1.15 nats from s1 to s4, while HellaSwag stays within 0.01 of
  chance (0.25). Only the 110M model is clearly above it.
- **Caveats:** one seed per size; learning rate scaled with width by a rule of thumb, not tuned per size.

## Preference tuning (DPO): it worked, and it found the length bias

[DPO](READ/results/dpo/report.md) on the chat model with 16,000 UltraFeedback preference pairs, 500 steps on the
laptop GPU (0.71 h, $0). The reference model's log-probs were cached once, so only one 124M model had to fit in 4 GB.
The learning rate (5e-6) was picked by two 150-step pilots.

![DPO](docs/img/dpo.png)

- **The objective worked:** on 1,000 held-out pairs the DPO loss fell from 0.693 to 0.611. The model's implicit
  reward ranks the human-preferred reply first in 66.3% of pairs.
- **It learned more than length,** but length is in there. The chosen reply is longer in 58.5% of held-out pairs,
  so "pick the longer one" scores 0.585, below DPO's 0.663.
- **Behaviour got worse.** Replies got longer (186 to 247 tokens on the 30 chat prompts). The share that end on
  their own fell from 57% to 17%, and the share that loop rose from 67% to 97%. UltraFeedback's chosen replies are
  20% longer than the rejected ones, and a 110M model has little else to learn from them. Asked to translate "good
  morning", the SFT model gives a short wrong answer; the DPO model gives a 256-token list of wrong steps.
- **What would fix it** (not run): a length-normalised objective (SimPO, R-DPO), length-matched pairs, or a larger
  beta. The DPO model is therefore not used in the demo.

## Simple facts and retrieval (RAG): it finds the answer but cannot read it out

Can the chat model answer easy factual questions ("What is the capital of France?")? A benchmark of 80 hand-written
questions ([`llm/gk_bench.py`](llm/gk_bench.py)) has a dev split for decisions and a test split written up front
and scored once. Everything ran on the laptop for $0. Details: [READ/results/gk/summary.md](READ/results/gk/summary.md).

| model | dev | test | fact probe (dev / test) |
|---|---|---|---|
| base model (knowledge probe only) | - | - | **0.65 / 0.55** |
| chat model (Tier 3, published) | 0.275 | 0.200 | 0.55 / 0.50 |
| + short-answer QA fine-tune | 0.150 | 0.175 | 0.55 / 0.50 |
| + RAG: BM25 over Simple Wikipedia, top 3 passages, fine-tuned reader | **0.325** | **0.250** | 0.60 / 0.40 |

The probe asks whether "The capital of France is" + " Paris" beats 3 wrong endings (chance 0.25). One question is
0.025.

- **Diagnosis:** the facts are partly in the weights, but the chat model's tutor-style SFT replies wander off
  before stating them. It is right mostly when it first restates the question ("The capital of Japan is Tokyo").
- **Short answers made it worse:** fine-tuning on 102k question/answer pairs produced one-word replies ("Four.")
  and lost that lead-in.
- **Retrieval works:** a from-scratch Okapi BM25 index ([`llm/retrieval.py`](llm/retrieval.py), sparse matrices)
  over 358,863 passages builds in 24 s and answers a query in 3 ms. The answer is in the top 3 passages for 82.5%
  of dev and 72.5% of test questions.
- **Reading is the bottleneck:** the chat model was fine-tuned as a reader on SQuAD and SciQ (gold passage plus
  BM25 distractors). Even with only the gold passage it finds the answer in 42% of SQuAD questions. It often copies
  a plausible name from the wrong passage.
- **A data-mix bug halved the first attempt:** the loss is averaged per trained token, and a 6-token answer
  competes with several-hundred-token chat replies. 3,000 replayed chats were 93% of the trained tokens. Cutting
  replay to 300 raised reader accuracy from 0.21 to 0.38.
- **Verdict:** +0.05 (about 2 questions) at the cost of chat quality (chat validation loss 1.78 to 1.98), so the
  demo keeps the Tier 3 chat model. The demo's "Look it up" option exists but is off by default. A larger model,
  a much longer reader run, an extractive span head or a dense retriever are the likely fixes (not run).

## Quantization: int8 and int4 from scratch, and why int8 activations break

Post-training quantization of the Tier 2 model, written from scratch in [llm/quantize.py](llm/quantize.py):
symmetric absmax weights, int8 with one scale per output channel, and int4 with one scale per group of weights,
two values packed per byte. The tied embedding and output head are quantized once. For comparison, PyTorch's
`torch.ao` dynamic quantization quantizes activations as well. Everything ran on the laptop CPU
([full report](READ/results/quantization/report.md)).

| variant | size | val loss (delta) | top-1 same as fp32 | HellaSwag* | decode tok/s |
|---|---|---|---|---|---|
| fp32 | 441 MB | 3.2799 | 100% | 0.339 | 34.2 |
| **ours, int8 weights** (per channel) | **110 MB (3.99x)** | **+0.0002** | 98.9% | 0.338 | 13.1 |
| ours, int4 weights, group 64 | 59 MB (7.5x) | +0.044 | 85.8% | 0.331 | 5.6 |
| ours, int4 weights, group 128 | 57 MB (7.7x) | +0.054 | 84.8% | 0.337 | 5.7 |
| torch dynamic int8 (weights + activations) | 211 MB | **+0.403** | 65.2% | 0.339 | **70.4** |
| torch dynamic int8, `mlp.c_proj` kept fp32 | 268 MB | +0.008 | 93.9% | 0.337 | 64.0 |

\* First 1,000 HellaSwag examples, an easier subset than the full set (fp32: 0.339 vs 0.278 on all 10,042); the
differences between rows are within noise (about +-0.015). Val loss on 250k FineWeb-Edu tokens; CPU speed with 8
threads, batch 1, 200 greedy tokens with the KV cache.

- **int8 weights are free:** 4x smaller, +0.0002 loss, the same next token 98.9% of the time.
- **int4 costs about 0.05 nats** at 7.5x smaller. Smaller groups help (group 64 beats group 128) because each scale
  has to cover a smaller range.
- **Activations are the hard part.** Quantizing one layer type at a time locates the damage: `mlp.c_proj` alone
  costs +0.403; the other three cost +0.001 to +0.002 each. Its input, the SwiGLU output, has outliers up to 3,252x
  its median magnitude, and a single int8 scale per tensor cannot cover that range. Keeping those 12 layers in fp32
  recovers almost all the quality (+0.008) and keeps 1.9x of the speed-up. This is the problem LLM.int8() and
  SmoothQuant were designed for.
- **Smaller is not faster by itself.** Our weight-only kernels dequantize in Python on every call, so on CPU they
  are 2.6x slower than fp32. The speed comes from integer matmul kernels (fbgemm in `torch.ao`, 2.1x faster). Our
  version saves memory and disk; making it fast needs a fused dequantize-and-multiply kernel.

## Ablations

Six variants of a 10.2M-parameter model, each one change away from a modern baseline (RoPE, RMSNorm, SwiGLU, full
multi-head attention). All variants use the same data order and token budget (262M tokens, 26 per parameter), and
each runs with 2 seeds. 12 runs, 7.7 h on the laptop GPU, $0.

| variant | change | params | val loss (mean +- std) | delta vs baseline |
|---|---|---|---|---|
| baseline | - | 10.24M | 1.6734 +- 0.0022 | - |
| learned_pos | learned absolute positions | 10.33M | 1.6736 +- 0.0018 | +0.0002 (noise) |
| layernorm | LayerNorm instead of RMSNorm | 10.24M | 1.6736 +- 0.0029 | +0.0002 (noise) |
| gelu_mlp | GELU MLP instead of SwiGLU (parameter-matched) | 10.00M | 1.6856 +- 0.0078 | +0.012 |
| gpt2_style | all of the above + biases | 10.10M | 1.7088 +- 0.0001 | **+0.035** |
| gqa | 2 key/value heads for 4 query heads | 9.63M | 1.6753 +- 0.0022 | +0.0019 (noise) |

![Ablations](docs/img/ablation.png)

What the data supports ([full table](READ/results/ablation.md)):
- **The GPT-2 recipe is clearly worse:** +0.035, about 15x the baseline's seed spread, and it trails for the whole
  run. This is why the Tier 2 model uses RoPE + RMSNorm + SwiGLU.
- **SwiGLU vs GELU is the only single change that shows:** both GELU seeds (1.6800, 1.6911) are worse than both
  baseline seeds (1.6718, 1.6750). With 2 noisy seeds, the size of the gap is uncertain.
- **Positions and normalization are neutral here:** RoPE vs learned positions and RMSNorm vs LayerNorm show no
  measurable difference at this scale and a 256-token context. Their usual benefits are argued for longer contexts
  and larger models, which this sweep does not test.
- **GQA costs nothing measurable,** while halving the KV cache and removing 6% of the parameters.
- **The combination costs more than its parts:** GPT-2 style loses +0.035 against +0.012 for GELU alone, although
  learned positions and LayerNorm are neutral on their own. Biases were not tested alone, so the sweep cannot
  attribute the extra +0.023.

## Tier 1: the pipeline on a laptop

A 13.8M-parameter model on 328M TinyStories tokens, trained in 1.66 h on a 4 GB laptop GPU to prove every stage
before any money was spent.

![Tier 1 loss](docs/img/tier1_loss.png)

- On TinyStories text it reaches 0.525 bits/byte, against 0.853 for the 9x larger GPT-2.
- That is in-domain data beating scale on in-domain text. It says nothing about general ability: HellaSwag is
  0.272, close to random.

## Efficiency and cost

| run | tokens/s | MFU | peak memory | GPU-hours | $ |
|---|---|---|---|---|---|
| Tier 1, laptop, eager (Windows) | 55.7k | ~36%* | 2.25 GB | 1.66 | 0 |
| Tier 1 model, laptop, `torch.compile` (WSL2) | 112.4k (1.93x) | ~72%* | 1.56 GB | (benchmark) | 0 |
| Ablation model (10.2M), laptop, compiled | 121-128k | ~57%* | 1.31 GB | 7.7 (12 runs, 3.1B tokens) | 0 |
| Scaling sweep (5M-27M), laptop, compiled | 205k-55k | - | 2.1-3.2 GB | 4.95 (4 runs, 1.26B tokens) | 0 |
| DPO (124M), laptop, eager (Windows) | - | - | ~3.9 GB (nvidia-smi) | 0.71 + pilots 0.93 | 0 |
| Tier 2 config on the laptop (measured, not run) | 9.4k | - | 4.48 GB (over the 4 GB card) | would be ~74 | - |
| **Tier 2**, A100 80 GB SXM4, compiled | 217k | 54% | 21.3 GB | 3.27 | 5.62 |
| **Tier 3**, same A100, compiled | 208k | 52% | 11.7 GB | 0.094 | 0.16 |

\* Laptop MFU uses an *estimated* 15 TFLOP/s peak. The compiled 72% shows that estimate is too low, so read laptop
MFU as relative only.

**Plan vs actual (Tier 2):**

| | plan | actual |
|---|---|---|
| MFU | 40% | 54% |
| training time | 4.3 h | 3.27 h |
| cost | $7.24 | $5.62 |
| peak memory | ~23 GB (estimate) | 21.3 GB |

The 5-minute smoke test projected 3.25 h and $5.58 before the run was approved. `--max_budget_usd` would have
stopped the run cleanly at its $18 cap.

**Where the $6.41 went** (Brev console; [READ/COSTS.md](READ/COSTS.md)):

| item | $ |
|---|---|
| Tier 2 smoke test + training (3.27 h) | 0.16 + 5.62 |
| Tier 3 smoke test + training (6 min) | 0.10 + 0.16 |
| instance boot, setup (58 s), idle minutes | 0.37 |
| **total** (one A100 80 GB at $1.72/h, ~3.7 h) | **6.41** |

**Why it is cheap:**
- **No data work on paid time:** tokenization (2.5B tokens in 880 s), tests, evaluation and plots all ran on the
  laptop.
- **Data ready to download:** pre-tokenized shards on the Hugging Face Hub meant setup took 58 s.
- **Both tiers on one session:** Tier 3 ran on the same instance (6 min) instead of 2.3 h on the laptop.

## Engineering

**Tokenizer**
- Training uses incremental pair counts and a lazy heap: a 32,768-token vocabulary on 203 MB in 40 s.
- The Rust encoder (PyO3, rayon) produces ids identical to the Python reference:

  | encoder | tokens/s |
  |---|---|
  | Python, uncached | 241k |
  | Python, piece cache | 1.35M |
  | Rust, 1 thread | 1.79M |
  | Rust, 16 threads, raw `uint16` bytes | **5.71M** (23.7x uncached Python) |

**Exact resume**
- A checkpoint holds the model, optimizer, loss scaler, data-loader position, all RNG states and the paid
  seconds.
- Interrupted-then-resumed training equals uninterrupted training bit for bit, on unit tests and on the real
  Tier 2 configuration ([cloud/preflight.sh](cloud/preflight.sh)).
- SIGTERM, budget and time limits all save before exiting. Checkpoints go to the Hub every 30 minutes, so a crash
  loses at most 30 minutes.

**DDP:** every rank reads a disjoint slice of one global token stream. 2 processes reach the same training loss as
1 (6.9821 at step 20 in both). The Gloo backend has no `ReduceOp.AVG`, so gradients are summed and divided by the
world size.

**`torch.compile`:** 1.93x tokens/s and 32% less memory on the laptop GPU, with identical loss.

**KV cache** ([benchmark](READ/results/kv_cache.md)): outputs are identical to full recomputation in fp32.

| model, device | 64-128 tokens | ~500 tokens | 1000 tokens |
|---|---|---|---|
| Tier 1, CPU | 1.6x | 4.1x (480) | - |
| GPT-2 124M, laptop GPU | 0.9x | 1.7x (512) | 3.1x |

On the GPU, small-model decoding is bound by CPU dispatch (~500 ops x ~13 us per token, profiled), which hides
the saving until sequences get long.

**Cost control** ([runbook](READ/RUNBOOK.md)):
1. a laptop pre-flight of the whole cloud path (809 s);
2. a 5-minute smoke test with a cost projection, then a typed confirmation;
3. a dollar cap inside the trainer;
4. `brev stop` / `brev delete` printed on every exit.

**Tests:** 134 pytest tests, run in GitHub Actions CI. They cover:
- tokenizer round trip, and Rust == Python;
- every model variant, causality, KV cache == full recompute, weight tying, overfitting one batch;
- SFT loss masking, including fully masked batches;
- loader resume, and trainer resume, SIGTERM and budget stops;
- evaluation;
- scaling-law fits (they recover known parameters), quantization (int4 packing round trip, error at most half a
  step, a quantized model with KV cache), and DPO (reply-only masks, the loss is log 2 at the start, a toy run
  learns the preference).

## Architecture

```mermaid
flowchart LR
    T[text] --> BPE["byte-level BPE<br/>(GPT-4 split regex, 256 byte tokens<br/>+ merges + special tokens)"]
    BPE --> E["token embedding<br/>(tied with output head)"]
    E --> B1
    subgraph B1["x N blocks (pre-norm)"]
        direction TB
        N1[RMSNorm] --> A["causal self-attention<br/>RoPE, SDPA / FlashAttention,<br/>optional GQA, KV cache"]
        A --> R1(("+"))
        R1 --> N2[RMSNorm] --> M["SwiGLU MLP"] --> R2(("+"))
    end
    B1 --> NF[final norm] --> H["linear head<br/>(= embedding^T)"] --> L[next-token logits]
```

Each design choice is a config switch (`pos_emb`, `norm`, `mlp`, `n_kv_head`, `bias`), which is what the ablation
uses. The `gpt2_style` settings reproduce OpenAI GPT-2's architecture, so its released weights load into the same
class for evaluation.

The pipeline:
1. Raw text goes into the BPE trainer, which writes `tokenizer.json`.
2. The Rust encoder writes `uint16` shards (plus SFT masks).
3. The shards go to a private Hub dataset.
4. `TokenLoader` and `Trainer` train from them and write checkpoints.
5. The checkpoints go to Hub model repos.
6. Evaluation, sampling, chat and the Gradio app all load from those repos.

Diagram and walkthrough: [developer guide, A3](READ/developer_guide.md#a3-system-architecture).

## Try it

![Web demo: chat tab](docs/img/demo_chat.png)

<details><summary>Text completion tab (base model)</summary>

![Web demo: text completion tab](docs/img/demo_completion.png)

</details>

Real outputs from the local demo (`python app.py`), not cherry-picked: asked for three tips, the chat model promises five and repeats itself, which is typical for its size.

The models download from the Hugging Face Hub on first use (440 MB each).

```powershell
# web demo (chat, text completion, about) at http://127.0.0.1:7860
$env:BASE_MODEL = "hf:prahasH10/gpt2-124m-fineweb/best.pt"
$env:CHAT_MODEL = "hf:prahasH10/gpt2-124m-chat/best.pt"
python app.py

# chat in the terminal (/reset, /quit)
python scripts/chat.py --model hf:prahasH10/gpt2-124m-chat/best.pt
# with retrieval: a reader trained by scripts/prepare_rag_sft.py + the index from scripts/build_wiki_index.py
python scripts/chat.py --model checkpoints/sft_rag/last.pt --rag_index data/wiki_index

# text completion, and the KV-cache benchmark
python scripts/sample.py --model hf:prahasH10/gpt2-124m-fineweb/best.pt --prompt "Photosynthesis is the process by which"
python scripts/sample.py --model hf:prahasH10/gpt2-124m-fineweb/best.pt --benchmark
```

The base model continues text in the style of educational web pages; the chat model answers questions. Both are
small, so expect fluent text with frequent factual errors.

## Reproduce

```bash
pip install -e . && pip install -r requirements.txt     # install the CUDA build of torch first
maturin develop --release -m fastbpe/Cargo.toml          # optional Rust encoder (needs a Rust toolchain)
python -m pytest                                         # 146 tests

# Tier 1 (laptop)
python scripts/prepare_data.py --dataset tinystories --out data/tinystories
python scripts/train.py --preset laptop_small            # ~1.7 h on a 4 GB GPU
python scripts/evaluate.py --model checkpoints/laptop_small/best.pt --model gpt2 --data_dir data/tinystories \
    --prompts tinystories --out_dir READ/results/tier1

# ablations (Linux or WSL2 for torch.compile)
python scripts/ablate.py -- --compile true               # 6 variants x 2 seeds

# Tier 2 and 3 (data on the laptop, training on a cloud GPU: READ/RUNBOOK.md)
python scripts/prepare_fineweb.py --tokens 2.5e9 --hub_repo <user>/<dataset>
python scripts/prepare_sft.py --tokenizer data/fineweb/tokenizer.json --out data/sft --n_train 50000 --hub_repo <user>/<dataset>
bash cloud/preflight.sh                                  # the whole cloud path on the laptop CPU first
bash cloud/setup.sh && bash cloud/run_tier2.sh           # on the instance; then run_tier3.sh
python scripts/evaluate.py --model gpt2 --model hf:<user>/gpt2-124m-fineweb/best.pt --data_dir data/fineweb \
    --prompts web --out_dir READ/results/tier2

# extensions (laptop)
python scripts/scaling.py -- --compile true              # 4 sizes, fits, held-out Tier 2 prediction (~5 h, WSL2)
python scripts/plot_logs.py scaling checkpoints/scaling --out docs/img/scaling.png
python scripts/quantize_eval.py                          # int8 / int4 / torch.ao: quality, outliers, CPU speed
python scripts/prepare_dpo.py                            # UltraFeedback -> data/dpo
python scripts/train_dpo.py --max_pairs 16000 --lr 5e-6 --micro_pairs 1   # 0.7 h on a 4 GB GPU
python scripts/eval_dpo.py                               # SFT vs DPO replies and behaviour metrics
python scripts/build_wiki_index.py                       # BM25 over Simple English Wikipedia (24 s)
python scripts/prepare_rag_sft.py --tokenizer data/sft/tokenizer.json   # reader data; training + eval: READ/results/gk/summary.md
python scripts/eval_gk.py --models hf:prahasH10/gpt2-124m-chat/best.pt --split all --probe
```

## Repository layout

| path | contents |
|---|---|
| `llm/` | `bpe.py` tokenizer, `fast.py` Rust bridge, `model.py`, `data.py` loader, `sft_data.py` chat template + mask, `trainer.py`, `evaluate.py`, `inference.py`, `quantize.py`, `dpo.py`, `retrieval.py` (BM25 / RAG), `gk_bench.py` |
| `fastbpe/` | Rust/PyO3 parallel encoder |
| `scripts/` | `prepare_*`, `train.py`, `evaluate.py`, `sample.py`, `chat.py`, `ablate.py`, `scaling.py`, `quantize_eval.py`, `train_dpo.py`, `eval_dpo.py`, `build_wiki_index.py`, `prepare_rag_sft.py`, `eval_gk.py`, `eval_reader.py`, `plot_logs.py`, `bench_tokenizer.py`, `check_shards.py` |
| `cloud/` | `setup.sh`, `preflight.sh`, `run_tier2.sh`, `run_tier3.sh`, `run_ablations_wsl.sh`, `run_scaling_wsl.sh` |
| `app.py` | Gradio demo (base model + chat tabs) |
| `tests/` | pytest, one file per module |
| `READ/` | [developer guide](READ/developer_guide.md), [results](READ/results/), [runbook](READ/RUNBOOK.md), [cost ledger](READ/COSTS.md), [spec](READ/SPEC.md), [model cards](READ/model_cards/) |
| `docs/img/` | plots |

## What I learned

- **Prove it before paying for it.** Running every path on the laptop caught 9 bugs before they could cost GPU
  time. A 2-process DDP run showed Gloo has no `ReduceOp.AVG`. The `torch.compile` check showed Triton needs
  `setuptools` and a C compiler. A 20-step SFT test on a real checkpoint went NaN on fully masked batches. Each of
  these would otherwise have failed at the start of a paid run.
- **Benchmarks lie by default.** Both tokenizers cache pieces, and TinyStories reuses so few words that the first
  numbers mostly measured cache hits. Uncached, Python merges 241k tokens/s; the 16-thread Rust path is 23.7x that.
- **Measure, don't assume.** The ablation confirmed one textbook claim (the modern block beats GPT-2's) and found
  two others neutral at this scale. The real run reached 54% MFU against a 40% plan, so it cost less than planned.
- **Small-model decoding is dispatch-bound.** On the GPU a KV cache shows no speed-up until sequences get long. It
  is still exact: verified in fp32, because in bf16 cached and recomputed attention round differently and greedy
  outputs drift after a few hundred tokens.
- **SFT teaches behaviour, not knowledge.** Most of the SFT loss drop came in the first 100 steps. The chat model
  adopted the format and kept the base model's factual weaknesses.
- **Cheap experiments can predict expensive ones.** Four laptop runs predicted the cloud run's loss within 3.2%,
  but only with the right x-axis (non-embedding parameters), and the fitted floor was not trustworthy.
- **An optimizer finds the easiest signal in the data.** DPO improved the preference metric it was trained on and
  made the model worse to talk to, because longer replies were the easiest thing to learn from the preference
  data.
- **Measure the pipeline stage by stage.** For RAG, end-to-end accuracy barely moved. Measuring retrieval recall
  and reader accuracy separately showed the search was fine and the reader was the limit, and exposed a data-mix
  bug (short answers were 7% of the trained tokens).
- **Find where quantization breaks.** Measuring one layer type at a time turned "int8 is bad" (+0.40) into a
  fix: one layer type's activation outliers, so keep those layers in fp32 (+0.008).

## Limitations and next steps

- **Scale:** GPT-2-small size on 2.5B tokens gives fluent text with weak facts and reasoning.
- **Evaluation:** HellaSwag, bits per byte and an 80-question fact benchmark are the quantitative metrics. Open
  chat quality is judged on 30 prompts by inspection.
- **Facts:** the model answers about a quarter of easy factual questions, even with retrieved passages. The RAG
  reader (one run, about 1 epoch) is not published or used in the demo.
- **Ablation statistics:** 2 seeds per variant, so small effects (GELU's +0.012) are uncertain.
- **SFT packing:** conversations are packed into windows without per-conversation attention masks.
- **DPO:** one run, without length control, on 16k of the 47k pairs. It increased verbosity, so the demo keeps the
  SFT model.
- **Scaling study:** one seed per size, 4 sizes, LR scaled by a rule of thumb.
- **Demo:** local only. Hosting a Gradio app on a free Hugging Face Space now requires a paid plan.
- **Next steps:** a longer pretraining run (HellaSwag was still rising), length-controlled preference tuning
  (SimPO / R-DPO), a fused int8 dequantize-matmul kernel, and CUDA graphs for small-model decoding.

## License

MIT, see [LICENSE](LICENSE).
