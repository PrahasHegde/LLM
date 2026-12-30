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
- supervised fine-tuning into a chat model.

Everything that does not need a large GPU ran on a 4 GB laptop. The one cloud session was smoke-tested, capped in
dollars and cost **$6.41 of a $50 budget**.

## Highlights

- **110M-parameter model pretrained from scratch on 2.5B tokens** of FineWeb-Edu: one A100, 3.27 h, 54% MFU,
  $5.62.
- **Within 0.6% of OpenAI GPT-2 124M** on bits per byte on the same FineWeb-Edu validation text (1.0369 vs
  1.0311), with 11% fewer parameters. GPT-2 keeps the lead on HellaSwag (0.297 vs 0.278).
- **Chat model by SFT in 6 minutes** ($0.16). It learned the assistant format; at this size it did not learn
  reliable facts. Both are shown below with real outputs.
- **Controlled ablation** (6 variants x 2 seeds): the GPT-2 block recipe is worse than RoPE + RMSNorm + SwiGLU by
  +0.035 validation loss, about 15x the seed noise.
- **Engineering:**
  - the Rust tokenizer is 23.7x faster than the uncached Python reference;
  - interrupted-and-resumed training is bit-exact;
  - 9 bugs were caught on the laptop before they could cost GPU time;
  - 121 tests run in CI.

## Contents

[Results](#results) · [Tier 2: pretraining](#tier-2-pretraining-analysis) · [Tier 3: chat fine-tuning](#tier-3-chat-fine-tuning-analysis) ·
[Ablations](#ablations) · [Tier 1](#tier-1-the-pipeline-on-a-laptop) · [Efficiency and cost](#efficiency-and-cost) ·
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

**Tests:** 121 pytest tests, run in GitHub Actions CI. They cover:
- tokenizer round trip, and Rust == Python;
- every model variant, causality, KV cache == full recompute, weight tying, overfitting one batch;
- SFT loss masking, including fully masked batches;
- loader resume, and trainer resume, SIGTERM and budget stops;
- evaluation.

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
python -m pytest                                         # 121 tests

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
```

## Repository layout

| path | contents |
|---|---|
| `llm/` | `bpe.py` tokenizer, `fast.py` Rust bridge, `model.py`, `data.py` loader, `sft_data.py` chat template + mask, `trainer.py`, `evaluate.py`, `inference.py` |
| `fastbpe/` | Rust/PyO3 parallel encoder |
| `scripts/` | `prepare_*`, `train.py`, `evaluate.py`, `sample.py`, `chat.py`, `ablate.py`, `plot_logs.py`, `bench_tokenizer.py`, `check_shards.py` |
| `cloud/` | `setup.sh`, `preflight.sh`, `run_tier2.sh`, `run_tier3.sh`, `run_ablations_wsl.sh` |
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

## Limitations and next steps

- **Scale:** GPT-2-small size on 2.5B tokens gives fluent text with weak facts and reasoning.
- **Evaluation:** HellaSwag and bits per byte are the only quantitative metrics. The chat model is judged on 30
  prompts by inspection.
- **Ablation statistics:** 2 seeds per variant, so small effects (GELU's +0.012) are uncertain.
- **SFT packing:** conversations are packed into windows without per-conversation attention masks. There is no
  preference tuning (DPO/RLHF).
- **Demo:** local only. Hosting a Gradio app on a free Hugging Face Space now requires a paid plan.
- **Next steps:** a longer pretraining run (HellaSwag was still rising), DPO on preference pairs, and CUDA graphs
  for small-model decoding.

## License

MIT, see [LICENSE](LICENSE).
