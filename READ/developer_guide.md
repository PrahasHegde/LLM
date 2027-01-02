# Developer guide: a GPT from scratch, explained

This guide explains every part of the project: what was built, how the pieces fit together, why each design
choice was made, and the numbers measured on this hardware. It doubles as interview preparation (section 21).
Numbers marked *measured* come from [results/](results/) or the training logs; *computed* ones come from
formulas in the code; *estimates* are labelled as such.

**Part A, the project:** A1 what and why · A2 timeline · A3 system architecture · A4 the models · A5 data ·
A6 results · A7 cost · A8 bugs found and fixed · A9 design decisions · A10 repository map · A11 how to run
everything · A12 limitations and next steps · A13 concepts at a glance

**Part B, the concepts:** 1 LLM end to end · 2 BPE · 3 embeddings and the residual stream · 4 attention, GQA,
FlashAttention · 5 positions: learned vs RoPE · 6 normalization · 7 MLPs · 8 initialization · 9 loss, perplexity,
HellaSwag · 10 optimization · 11 memory budgeting · 12 mixed precision, compile, MFU · 13 DDP · 14 scaling laws
(+ the measured study) · 15 SFT and DPO · 16 sampling, the KV cache and quantization · 17 fair ablations · 18 cloud workflow · 19 debugging · 20 code tour ·
21 interview Q&A · 22 glossary

---

# Part A: the project

## A1. What this is, and why

A GPT-style language model built from first principles, with no `transformers` model classes, no HF `Trainer`,
no `tiktoken` and no `sentencepiece` in the core. Every stage is our own code: a byte-level BPE tokenizer (with a
Rust encoder), the transformer, the data pipeline, the training loop (mixed precision, gradient accumulation, DDP,
exact resume, cost limits), evaluation (bits per byte, HellaSwag), inference with a KV cache, supervised
fine-tuning into a chat model, and a Gradio demo.

**Goal:** a portfolio project that shows the whole pipeline working end to end, *measured* at every step and run
on a small budget, rather than a state-of-the-art model.

**Constraints:**
- **Money:** hard cap $50 for all cloud compute (target under $30). Phase budgets: Tier 2 <= $20, Tier 3 <= $5.
- **Hardware:** a Windows 11 laptop (RTX 3050 Ti Laptop, 4 GB VRAM, Ryzen 7 6800H, 15 GB RAM) for everything
  except the main pretraining run; one rented A100 80 GB for that.
- **Rules:** cloud time only for runs already proven on the laptop; never report a number without a log behind it.

**Three tiers of model:**

| tier | what | where |
|---|---|---|
| Tier 1 | 13.8M-param model on TinyStories: proves the full pipeline cheaply | laptop GPU, $0 |
| Tier 2 | 110M-param GPT-2-small-sized model on 2.5B tokens of FineWeb-Edu | 1x A100 80 GB, $5.62 of training |
| Tier 3 | Tier 2 fine-tuned on 50k chat conversations (smol-smoltalk) | same A100 session, $0.16 of training |

Plus an ablation study: 6 architecture variants x 2 seeds at 10M params, on the laptop overnight.

## A2. Timeline: how it was built, stage by stage

Each stage was built, tested and committed before the next one started, over two days (2026-12-29 and 30).

| stage | what was built | proof it works |
|---|---|---|
| 1. Tokenizer | `llm/bpe.py` (reference BPE trainer + encoder), `fastbpe/` (Rust, PyO3, rayon) | Rust ids == Python ids; 23.7x faster |
| 2. Model | `llm/model.py`: configurable GPT, RoPE/learned, RMS/LayerNorm, SwiGLU/GELU, GQA, KV cache | tests: shapes, causality, cache == no cache; OpenAI GPT-2 weights load and score 0.2972 HellaSwag |
| 3. Data | `llm/data.py` (uint16 shards, exact-resume loader, SFT masks), prep scripts for 3 datasets | TinyStories 448M tokens; FineWeb-Edu 2.5B; SFT 46.7M |
| 4. Training | `llm/trainer.py`, `scripts/train.py`: presets, AMP, accumulation, DDP, checkpoints, cost caps | resume is bit-exact; 2-process DDP == 1 process |
| 5. Evaluation | `llm/evaluate.py`: val loss/ppl, bits/byte, HellaSwag, GPT-2 baseline, sample tables | GPT-2 HellaSwag 0.2972 (n=10,042) |
| 6. Tier 1 | 5000 steps, 328M TinyStories tokens on the laptop | val 1.550, 0.525 bits/byte (GPT-2: 0.853) |
| 7. Tools | sampling CLI with KV-cache benchmark, chat CLI, Gradio app, ablation sweep, plots, cloud scripts | KV cache exact in fp32; 4.1x on CPU |
| Pre-flight | `cloud/preflight.sh`: the whole Tier 2 path on the laptop CPU in 809 s | passed before any money was spent |
| Ablations | 12 runs x 262M tokens, `torch.compile` in WSL2 | GPT-2 recipe +0.035 val loss vs modern baseline |
| Tier 2 | 2.5B tokens on an A100 80 GB, 3.27 h | val 3.29, HellaSwag 0.2785 |
| Tier 3 | SFT, 65.5M tokens, 0.094 h | val 2.82 -> 1.873 on held-out chats |
| Scaling (2026-12-31) | `scripts/scaling.py`: 4 sizes on the laptop, power-law fits, Tier 2 held out | Tier 2 loss predicted within 3.2% |
| Quantization | `llm/quantize.py`: int8 / int4 weights from scratch, outlier analysis, vs `torch.ao` | int8 4x smaller, +0.0002 loss |
| DPO | `llm/dpo.py`, `scripts/train_dpo.py`: preference tuning of the chat model on UltraFeedback | held-out reward accuracy 0.663; replies 33% longer |

## A3. System architecture

```mermaid
flowchart LR
    raw[raw text<br/>TinyStories · FineWeb-Edu · smol-smoltalk] --> tok[BPE trainer<br/>llm/bpe.py]
    tok --> vocab[tokenizer.json]
    raw --> enc[Rust encoder<br/>fastbpe]
    vocab --> enc
    enc --> shards[uint16 token shards<br/>+ SFT masks]
    shards --> hubd[(HF Hub dataset)]
    hubd --> loader[TokenLoader<br/>llm/data.py]
    loader --> trainer[Trainer<br/>llm/trainer.py]
    trainer --> ckpt[best.pt / last.pt]
    ckpt --> hubm[(HF Hub model)]
    hubm --> eval[evaluate.py<br/>bits/byte · HellaSwag]
    hubm --> infer[inference.py<br/>KV cache · streaming]
    infer --> apps[sample.py · chat.py · app.py]
```

**The flow, in words:**
1. **Tokenizer training** (once per dataset, ~200 MB of text): `llm/bpe.py` learns merges and writes
   `tokenizer.json`.
2. **Encoding** (billions of tokens): the Rust encoder applies the same merges on 16 threads and writes raw
   `uint16` shards. SFT data also gets a parallel `_mask.bin` (1 = train on this token).
3. **Upload:** shards go to a private Hugging Face dataset, so a cloud instance downloads them in seconds instead of
   re-tokenizing for an hour on paid time.
4. **Training:** `TokenLoader` memory-maps the shards and serves `(x, y)` batches; its position is part of the
   checkpoint, so a resumed run sees exactly the same batches. The `Trainer` owns the optimizer, mixed precision,
   gradient accumulation, DDP, evaluation, checkpoints, cost limits and background Hub uploads.
5. **Evaluation and use:** any checkpoint (local path or `hf:user/repo/file.pt`) loads into the same `GPT` class
   for evaluation, sampling, chat and the Gradio app. OpenAI's GPT-2 loads into it too, via a weight converter.

## A4. The models

| | Tier 1 | ablation baseline | Tier 2 | Tier 3 |
|---|---|---|---|---|
| layers x heads x width | 6 x 6 x 384 | 6 x 4 x 320 | 12 x 12 x 768 | (Tier 2) |
| context (tokens) | 512 | 256 | 1024 | 1024 |
| vocabulary | 8,192 | 8,192 | 32,768 | 32,768 |
| parameters | 13.77M | 10.24M | 110.12M (84.95M non-embedding) | 110.12M |
| architecture | RoPE, RMSNorm, SwiGLU, tied embeddings, no biases | same | same | same |
| data | TinyStories | TinyStories | FineWeb-Edu | smol-smoltalk |
| training tokens | 328M | 262M per run | 2.5B | 65.5M |
| tokens / param | 24 | 26 | 23 | - |
| batch (tokens/step) | 65,536 | 32,768 | 524,288 | 65,536 |
| peak LR, schedule | 1e-3, warmup + cosine | 1e-3 | 6e-4, 300 warmup + cosine to 10% | 5e-5, 50 warmup + cosine to 0 |
| hardware | laptop, eager | laptop, compiled (WSL2) | A100 80 GB, compiled | A100 80 GB, compiled |

All configurations are presets in `llm/trainer.py` (`PRESETS`), so each run is one command.

## A5. Data

| dataset | what | size | tokenizer | prep time |
|---|---|---|---|---|
| TinyStories | short synthetic children's stories | 448.2M train + 4.5M val tokens | 8,192 BPE | 82 s to encode |
| FineWeb-Edu | educational web pages (sample-10BT subset) | 2.500B train (25 shards of ~100M) + 10.5M val | 32,768 BPE, trained in 40 s on 203 MB | 880 s to encode, 4.64 bytes/token |
| smol-smoltalk | chat conversations | 49,972 train convs (46.7M tokens, 33.4M trained) + 1,000 val | the FineWeb tokenizer | minutes |

Every shard starts with `<|endoftext|>`, and documents are separated by it. `scripts/check_shards.py` checks ids,
separators, totals and shard boundaries before any paid run.

## A6. Results

**Tier 1** (TinyStories, full validation split): loss 1.550, perplexity 4.71, **0.525 bits/byte**. OpenAI GPT-2
124M on the same text: 0.853 bits/byte. Our 13.8M model wins here because it was trained on this exact
distribution; it is a check that the pipeline works, not a claim of a better model. HellaSwag 0.272.

**Ablations** (10M params, 262M tokens, 2 seeds, validation loss):

| variant | val loss | vs baseline |
|---|---|---|
| baseline (RoPE, RMSNorm, SwiGLU) | 1.6734 +- 0.0022 | - |
| learned positions | 1.6736 | +0.0002 (noise) |
| LayerNorm | 1.6736 | +0.0002 (noise) |
| GQA, 2 KV heads | 1.6753 | +0.0019 (noise) |
| GELU MLP | 1.6856 +- 0.0078 | +0.012 |
| GPT-2 style (all of the above + biases) | 1.7088 | **+0.035** |

**Tier 2** (FineWeb-Edu, 2.5B tokens): validation loss during training 3.292 at the end (best 3.289 at step 4750,
on a 20-batch subset); on the full 10.5M-token validation split 3.313, perplexity 27.5.
HellaSwag climbed from 0.243 (250M tokens) to **0.2785** (2.5B tokens); OpenAI GPT-2 124M scores 0.2972 with
the same scoring code, after training on far more data (its exact token count was not published). Head-to-head on
the same 48.4 MB of FineWeb-Edu validation text ([results/tier2/report.md](results/tier2/report.md)):

| model | params | bits/byte | HellaSwag acc_norm | HellaSwag acc |
|---|---|---|---|---|
| OpenAI GPT-2 124M | 124.4M | **1.0311** | **0.2972** | 0.2848 |
| ours, Tier 2 | 110.1M | 1.0369 | 0.2780 | 0.2755 |

On text compression the two are within 0.6% (ours has 11% fewer parameters); GPT-2 keeps a lead on HellaSwag.
(The standalone evaluation gives 0.2780; the in-training measurement on the same examples was 0.2785, a
difference from batching and bf16 rounding.)

**Tier 3** (SFT): held-out validation loss on assistant tokens 2.82 -> 1.873 after 1000 steps. Side-by-side chat
answers on 30 fixed prompts, base vs SFT: [results/tier3/report.md](results/tier3/report.md).
- With the chat template the *base* model produces garbage (`ſſſſ...`): `<|user|>` and `<|assistant|>` never
  occurred in pretraining, so their embeddings are still random.
- The *SFT* model answers in assistant style ("Sure, here's ...", numbered lists), and some answers start right
  ("The capital of France is Paris."), but most contain factual errors ("The largest planet in our solar system is
  our Sun") or repetition, and 6 of 30 start with "Here's a revised version", a habit from the rewriting tasks in
  the SFT data. SFT taught the behaviour; the 110M base model lacks the knowledge.

![Tier 2 loss](../docs/img/tier2_loss.png)

![Tier 2 HellaSwag](../docs/img/tier2_hellaswag.png)

**Extensions** (laptop, $0; details in sections 14, 15 and 16):
- **Scaling law:** fitted on 4 laptop runs (5M-27M parameters), `L = E + A N^-alpha` predicted Tier 2's full val
  loss as 3.418 against 3.313 measured (+3.2%). The other three fits were off by -10.3% to +5.1%.
  ![Scaling](../docs/img/scaling.png)
- **Quantization:** int8 weights 110 MB (from 441) for +0.0002 loss; int4 57-59 MB for +0.04-0.05; naive int8
  activations +0.40, fixed to +0.008 by keeping `mlp.c_proj` in fp32.
- **DPO:** held-out reward accuracy 0.663 (loss 0.693 -> 0.611), but replies 186 -> 247 tokens and 57% -> 17%
  ending on their own: the model learned the length bias of the preference data.
  ![DPO](../docs/img/dpo.png)

## A7. Cost

| item | where | time | $ |
|---|---|---|---|
| tokenizers, data prep, tests, pre-flight | laptop | hours | 0 |
| Tier 1 | laptop GPU | 1.66 h | 0 |
| ablations (12 runs) | laptop GPU, WSL2 | 7.7 h | 0 |
| Tier 2 smoke test (5 min) + run | A100 80 GB @ $1.72/h | 3.27 h of training | 0.16 + 5.62 |
| Tier 3 smoke test (3 min) + run | same instance | 0.094 h of training | 0.10 + 0.16 |
| boot, setup, idle minutes | same instance | ~0.2 h | 0.37 |
| **total** | | ~3.73 h of instance time | **$6.41 of the $50 cap** |

The total is the Brev console's figure for the instance ([COSTS.md](COSTS.md)); my deploy-to-delete estimate was $6.36.
Why it came in under plan: the plan assumed 40% MFU (4.3 h); the run reached 54% (3.27 h), and Tier 3 ran on the
same instance (6 minutes) instead of 2.3 h on the laptop.

## A8. Bugs found, and where they were caught

Every one of these was caught on the laptop or in a free test, not on paid time:

| bug | symptom | cause | fix |
|---|---|---|---|
| SFT loss NaN | `loss is nan at step 8` in a laptop SFT test | 11.7% of 1024-token SFT windows have no trained token; mean over 0 tokens = NaN | loss averaged over all trained tokens of the step (`train_step`), regression tests |
| DDP on Gloo | crash in 2-process CPU DDP | Gloo has no `ReduceOp.AVG` | SUM then divide by world size |
| bash scripts break | `set: pipefail: invalid option` | Python `write_text` on Windows writes CRLF | LF everywhere; `tests/test_repo.py` fails on CRLF |
| `torch.compile` fails | Triton import error, then no C compiler | `uv` venvs lack setuptools; no gcc without sudo | pin setuptools; Zig's `cc` from PyPI as fallback |
| ZeroDivisionError in tests | intermittent | Windows `time.time()` ticks every ~16 ms, step measured 0 s | `time.perf_counter()` |
| HellaSwag download | 404 | upstream GitHub file moved | HF parquet copy |
| GPU OOM in HellaSwag | 4 GB card | batching by row count | token-budget batching, row-wise loss |
| misleading tokenizer benchmark | Python looked 5x faster than it is | piece cache hits on repetitive text | report uncached and cached rows |
| KV-cache outputs differ | greedy text diverges at ~480 tokens | bf16 rounding differs between cached and full attention | benchmark in fp32 (identical); documented |

## A9. Design decisions and trade-offs

- **Own tokenizer instead of GPT-2's:** a tokenizer trained on the target data compresses it better (FineWeb-Edu:
  4.64 bytes/token at 32k) and is part of what the project demonstrates. Cost: no direct per-token comparison with
  GPT-2, hence bits per byte.
- **Python reference + Rust encoder:** the readable Python version is the source of truth; Rust is only for speed,
  and tests force the two to agree.
- **Modern block (RoPE, RMSNorm, SwiGLU, no biases):** the ablations measured the GPT-2 recipe as clearly worse
  (+0.035) at this scale.
- **One A100 instead of 8 GPUs:** the 110M model fits easily (21.3 GB of 80), one GPU has no communication
  overhead, and the whole run took 3.3 h. DDP is implemented and tested, but was not needed.
- **Pre-tokenized shards on the Hub:** tokenizing takes ~15 minutes on 16 laptop threads; doing it on paid time
  would have cost more than Tier 3.
- **Exact resume and 30-minute checkpoints:** a crash costs at most 30 minutes, and cheaper interruptible instances
  become viable.
- **Dollar cap inside the trainer:** `--max_budget_usd` stops cleanly and saves before the cap, rather than relying
  on someone watching.
- **Tier 3 on the same instance:** 6 minutes ($0.16) on the A100 vs 2.3 h on the laptop, at the 4 GB memory limit.

## A10. Repository map

```
llm/                 importable library
  bpe.py             byte-level BPE: training (incremental counts + lazy heap), encode/decode, special tokens
  fast.py            bridge to the Rust encoder (builds it from the same merges)
  model.py           GPT: config switches, attention (GQA, SDPA), RoPE, norms, MLPs, KV cache, GPT-2 loader
  data.py            TokenLoader: memory-mapped uint16 shards, exact-resume state, DDP slicing, SFT masks
  sft_data.py        chat template + assistant-only mask
  trainer.py         TrainConfig, presets, LR schedule, Trainer (AMP, accumulation, DDP, checkpoints, limits)
  evaluate.py        val loss / bits per byte, HellaSwag, model loading (ours, hf:, GPT-2), report tables
  eval_prompts.py    fixed prompt sets for samples and chat
  inference.py       streaming generation (UTF-8 safe), chat formatting, history trimming
  quantize.py        int8 / int4 (grouped, packed) weight quantization, QuantLinear, QuantEmbedding
  dpo.py             preference pairs (reply-only masks), sequence log-probs, DPO loss and metrics
fastbpe/             Rust + PyO3 encoder (rayon threads, per-thread piece cache)
scripts/             CLIs: prepare_*, train, evaluate, sample, chat, ablate, scaling, quantize_eval, train_dpo,
                     eval_dpo, plot_logs, bench_tokenizer, check_shards
cloud/               setup.sh, preflight.sh, run_tier2.sh, run_tier3.sh, run_ablations_wsl.sh, requirements
tests/               pytest, one file per module (134 tests)
app.py               Gradio demo (base model + chat tabs)
READ/                this guide, results reports, runbook, spec, cost ledger
docs/img/            plots
```

## A11. How to run everything

```bash
pip install -e . && maturin develop --release -m fastbpe/Cargo.toml   # install + Rust encoder
python -m pytest                                                        # 134 tests, ~20 s
python scripts/prepare_data.py ...                                      # TinyStories -> shards
python scripts/train.py --preset laptop_small                           # Tier 1 on a laptop GPU
python scripts/evaluate.py --model checkpoints/laptop_small/best.pt --data_dir data/tinystories \
    --tasks val,hellaswag,samples --prompts tinystories --out_dir READ/results/tier1
python scripts/ablate.py -- --compile true                              # ablation sweep (Linux/WSL2)
bash cloud/preflight.sh                                                 # Tier 2 path on the CPU, before paying
bash cloud/setup.sh && bash cloud/run_tier2.sh                          # on the cloud GPU (see RUNBOOK.md)
python scripts/chat.py --model hf:<user>/gpt2-124m-chat/best.pt         # chat in the terminal
python app.py                                                           # Gradio demo
python scripts/scaling.py -- --compile true                             # scaling sweep + fits (WSL2, ~5 h)
python scripts/quantize_eval.py                                         # quantization quality, outliers, speed
python scripts/prepare_dpo.py && python scripts/train_dpo.py --max_pairs 16000 --lr 5e-6 --micro_pairs 1
python scripts/eval_dpo.py                                              # SFT vs DPO replies
```

The cloud procedure, step by step with every safety check, is in [RUNBOOK.md](RUNBOOK.md).

## A12. Limitations and next steps

- **Scale:** 110M parameters and 2.5B tokens is GPT-2-small size; knowledge and reasoning are limited, and the chat
  model follows the format far better than it gets facts right.
- **Seeds:** the ablations use 2 seeds; small differences (like GELU's +0.012) have wide uncertainty.
- **SFT packing:** conversations are packed into windows without per-conversation attention masks.
- **DPO without length control:** it raised preference accuracy and made replies longer and loopier; one run, 16k
  pairs.
- **Scaling study:** 4 sizes, one seed each, so the floor E is not identifiable.
- **Quantization speed:** the from-scratch int8/int4 path has no fused kernel, so it saves memory, not time.
- **Next:** longer training (HellaSwag was still rising by ~0.002 per 250M tokens at the end), SimPO / R-DPO with
  length control, a fused dequantize-matmul kernel, CUDA graphs for small-model decoding, a public demo Space.

## A13. Concepts at a glance

Where each idea in Part B lives in the code:

| concept | one line | code |
|---|---|---|
| byte-level BPE | merge frequent byte pairs into tokens; any text is representable | `llm/bpe.py: train_merges, Tokenizer.encode` |
| pre-tokenization | regex split into words/numbers/punctuation before merging | `llm/bpe.py: GPT4_PATTERN` |
| embeddings + tying | token id -> vector; output head reuses the same matrix | `llm/model.py: GPT.__init__` |
| causal self-attention | each position attends to earlier ones, `softmax(qk^T/sqrt(d))v` | `llm/model.py: CausalSelfAttention` |
| GQA | fewer K/V heads shared by several query heads | `CausalSelfAttention.forward` (`repeat_interleave`) |
| RoPE | rotate q/k by position so scores depend on relative offset | `llm/model.py: apply_rope` |
| RMSNorm, pre-norm | normalize by RMS; norm before each sublayer | `llm/model.py: RMSNorm, Block` |
| SwiGLU | gated MLP, hidden 8d/3 to match a 4d GELU MLP | `llm/model.py: MLP, GPTConfig` |
| scaled init | residual projections std 0.02/sqrt(2L) | `GPT._init_weights` |
| cross-entropy, masking | `-log p(next token)`, -100 targets ignored | `GPT.forward` |
| AdamW + decay groups | decay only matrices, not norms/biases | `GPT.configure_optimizer` |
| warmup + cosine | LR as a pure function of the step | `llm/trainer.py: lr_at` |
| gradient accumulation | many micro-batches, one optimizer step, token-weighted loss | `Trainer.train_step` |
| mixed precision | bf16 autocast, fp16 + GradScaler fallback | `Trainer.autocast` |
| torch.compile | fused kernels, 1.93x on the laptop | `Trainer.__init__` |
| DDP | one model per GPU, gradients all-reduced | `Trainer.__init__, train_step` |
| exact resume | model, optimizer, data position, RNG, paid seconds in one checkpoint | `Trainer.checkpoint_state` |
| MFU | achieved FLOP/s / peak, FLOPs from `6N + 12LHdT` | `GPT.flops_per_token` |
| bits per byte | tokenizer-independent loss | `llm/evaluate.py: lm_metrics` |
| HellaSwag | pick the ending with the lowest loss | `llm/evaluate.py: score_endings` |
| chat template + SFT mask | train only on assistant replies | `llm/sft_data.py: render_chat` |
| KV cache | store past keys/values, feed one token per step | `llm/model.py: KVCache` |
| sampling | temperature, top-k, top-p | `llm/model.py: sample_next` |
| streaming decode | emit text only when the UTF-8 bytes are complete | `llm/inference.py: stream_text` |
| scaling-law fit | `L = E + A x^-alpha`, grid over E + log-linear fit | `scripts/scaling.py: fit_saturating` |
| absmax quantization | `q = round(w / scale)`, per channel or per group, int4 packed | `llm/quantize.py: quantize_tensor` |
| DPO | classification loss on implicit rewards `beta log(pi/ref)` | `llm/dpo.py: dpo_loss` |

---

# Part B: the concepts

## 1. An LLM end to end

1. **Text -> tokens.** A tokenizer maps text to integer ids (`llm/bpe.py`). We use byte-level BPE: any string is
   representable and decoding is an exact round trip.
2. **Tokens -> vectors.** An embedding table maps each id to a `d`-dimensional vector (`d = 768` for Tier 2).
3. **Transformer blocks.** `L` identical blocks refine these vectors. Each block lets every position read from
   earlier positions (causal self-attention) and then transforms each position independently (MLP).
4. **Vectors -> next-token distribution.** A final norm and a linear head give one logit per vocabulary entry;
   softmax turns logits into probabilities for the *next* token.
5. **Training.** Minimize cross-entropy between the predicted distribution and the actual next token, over
   billions of positions (`llm/trainer.py`).
6. **Generation.** Sample a token, append it, repeat (`llm/inference.py`); the KV cache avoids recomputing the past.
7. **Fine-tuning (SFT).** Continue training on conversations rendered with a chat template, with the loss only on
   the assistant's replies (`llm/sft_data.py`).

The project's tiers follow this path at increasing scale: Tier 1 (13.8M params, TinyStories, laptop), Tier 2
(110.1M params, 2.5B FineWeb-Edu tokens, one A100), Tier 3 (SFT of Tier 2 into a chat model).

## 2. Byte-level BPE, worked example, and why a fast encoder

**Pre-tokenization.** Text is first split with the GPT-4 (cl100k) regex into pieces: words with their leading
space, numbers in groups of up to 3 digits, punctuation runs, whitespace. Merges never cross piece boundaries, so
a token is never "end of one word + start of the next".

**Byte base vocabulary.** Ids 0-255 are the 256 byte values. Every string is bytes, so there is no unknown token.

**Training** repeatedly merges the most frequent adjacent pair into a new token. A real run of our trainer on
three tiny documents (`"low lower lowest"`, `"newer wider lower"`, `"low low newer"`):

| merge | pair | new token | id |
|---|---|---|---|
| 1 | `l` + `o` | `lo` | 256 |
| 2 | `lo` + `w` | `low` | 257 |
| 3 | `e` + `r` | `er` | 258 |
| 4 | ` ` + `low` | ` low` | 259 |
| 5 | `e` + `w` | `ew` | 260 |
| 6 | `n` + `ew` | `new` | 261 |

Encoding applies merges in rank order: `" lower"` -> `[' low', 'er']`, `" newer"` -> `[' ', 'new', 'er']`, and the
unseen `" lowest"` -> `[' low', 'e', 's', 't']` (it falls back towards bytes, it never fails).

**Efficient training.** Naively, each merge recounts all pairs in the corpus: O(merges x corpus). We keep
`pair_counts` and an index `where[pair] -> words containing it`. A merge `(a, b) -> z` only changes the words that
contain `(a, b)`; their old pairs are decremented and new pairs incremented. A max-heap gives the most frequent
pair; entries go stale when counts fall and are fixed lazily when popped (re-pushed with the true count). Only
pairs containing `z` can *increase*, so they are pushed once after each merge. Measured: the 32,768-token FineWeb
vocabulary trained in 40 s on 203 MB.

**Special tokens** (`<|endoftext|>`, `<|user|>`, `<|assistant|>`, `<|end|>`) get ids after the merges. Ordinary
text never produces them, so a user typing `<|assistant|>` cannot inject a role marker.

**Vocabulary size.** 8,192 for TinyStories (a tiny working vocabulary; a bigger table would mostly hold unused
rows), 32,768 for FineWeb-Edu. Trade-off: a larger vocab gives fewer tokens per byte (more context per token,
fewer steps per document) but a larger embedding and output layer, and rarer tokens get fewer updates. At 32k,
FineWeb-Edu compresses to 4.64 bytes/token (measured), and the embedding is 25.2M of the 110.1M parameters.
`uint16` storage also needs vocab <= 65,536.

**Why a Rust encoder.** Training happens once on ~200 MB; encoding must handle 2.5B tokens. Measured on 16 threads
(`READ/results/tokenizer_benchmark.md`): uncached Python BPE merges 241k tokens/s; the Rust encoder writing raw
`uint16` bytes reaches 5.7M tokens/s (23.7x). FineWeb-Edu's 2.5B tokens took 880 s on the laptop. The Rust code
loads the same merge table and is tested to produce identical ids; `bpe.py` stays the readable source of truth.

## 3. Embeddings, the residual stream, and weight tying

The embedding table `wte` (V x d) turns each token id into a vector. Each block *adds* its output to this vector:
`x = x + attn(norm(x))`, `x = x + mlp(norm(x))`. The running sum is the **residual stream**: a shared workspace
every layer reads from and writes into. Because the residual path is an identity, gradients reach early layers
undiminished, which is why deep transformers train at all.

**Weight tying.** The output head maps the final vector back to vocabulary logits, `logits = x W^T`. We use the same
matrix as the input embedding (`lm_head.weight = wte.weight`). This saves V x d parameters (25.2M at V = 32,768,
d = 768: 23% of the Tier 2 model) and tends to help small models: tokens that are used in similar contexts get
similar input *and* output vectors. `num_params()` counts the shared matrix once; a test checks the tie.

## 4. Attention: the math, multi-head, GQA, FlashAttention

For each position, project the input into a query `q`, key `k` and value `v`. Attention weights are
`softmax(q k^T / sqrt(d_head))` over positions `<=` the current one (the causal mask); the output is the weighted
sum of values. Dividing by `sqrt(d_head)` keeps the dot products' variance near 1 so softmax does not saturate.

**Multi-head.** Split `d` into `H` heads of size `d_head = d / H` (Tier 2: 12 heads of 64), attend in each head
independently, concatenate, project with `c_proj`. Different heads learn different relations (previous token,
matching brackets, induction patterns).

**Grouped-query attention (GQA).** Use fewer key/value heads than query heads: `n_kv_head` K/V heads, each shared
by `n_head / n_kv_head` query heads (`repeat_interleave` in `CausalSelfAttention`). The q, k, v projection is
fused into one matmul of width `(n_head + 2 n_kv_head) d_head`. GQA shrinks the KV cache and the K/V projections
by `n_head / n_kv_head`; quality usually drops little. `n_kv_head = 1` is multi-query attention.

**FlashAttention.** The naive implementation materializes the T x T score matrix per head: O(T^2) memory and a lot
of memory traffic. FlashAttention computes the same result in tiles that stay in on-chip SRAM, with an online
softmax, so memory is O(T) and it is faster because it is bandwidth-bound work done once. We call
`F.scaled_dot_product_attention(..., is_causal=True)`, which picks FlashAttention or the memory-efficient kernel
when available. During cached decoding the mask changes: a single new query sees all cached keys (no mask),
and a multi-token chunk after a prefix needs an explicit lower-triangular mask offset by the prefix length.

## 5. Positions: learned absolute vs RoPE

Attention is permutation-invariant, so positions must be injected.

- **Learned absolute (GPT-2):** a table `wpe` (block_size x d) added to the token embedding. Simple, but it cannot
  represent positions beyond `block_size`, and every position is learned separately.
- **RoPE (rotary):** rotate each pair of dimensions of `q` and `k` by an angle `pos x theta^(-2i/d)`. The dot
  product of a rotated query and key then depends only on their *relative* offset. No parameters, works at any
  position the angles cover, and is the modern default (LLaMA and successors). Our implementation uses the
  "rotate-half" layout (dimension `i` paired with `i + d/2`) and computes in fp32 before casting back.

The ablation `learned_pos` measures the difference at 10M scale (section 17).

## 6. LayerNorm vs RMSNorm, pre-norm vs post-norm

- **LayerNorm:** subtract the mean, divide by the standard deviation, then scale (and shift, with bias).
- **RMSNorm:** divide by the root mean square only, then scale. No mean subtraction, no bias: cheaper and in
  practice as good; used by LLaMA-style models. Ablation `layernorm` swaps it back.
- **Post-norm** (original Transformer): `x = norm(x + f(x))`. The normalization sits on the residual path, so
  gradients to early layers pass through every norm; deep stacks need careful warmup.
- **Pre-norm** (GPT-2 onward, used here): `x = x + f(norm(x))`. The residual path is a clean identity; training is
  stable without tricks. A final norm `ln_f` before the head is then needed because the stream is never
  normalized otherwise.

## 7. GELU MLP vs SwiGLU, and the 2/3 rule

The MLP expands each position to a hidden size, applies a nonlinearity, and projects back.

- **GELU MLP (GPT-2):** `W2 gelu(W1 x)`, hidden size `4d`; 2 matrices, `8 d^2` parameters.
- **SwiGLU:** `W2 (silu(Wg x) * (Wu x))`: a gated unit with 3 matrices. To keep the parameter count equal, the hidden
  size becomes `8d/3` (the "2/3 rule": 3 matrices x `8d/3` x `d` = `8 d^2`), rounded up to a multiple of 64 for
  efficient matmuls. Our code fuses the gate and up projections into one matmul and splits the output.

So `gelu_mlp` vs baseline in the ablation is a parameter-matched comparison (10.24M vs ~10.2M params; the
rounding to 64 causes the small difference, reported per variant in `READ/results/ablation.md`).

## 8. Initialization

- Linear and embedding weights ~ N(0, 0.02), biases 0 (GPT-2).
- **Scaled residual init:** the output projections that write into the residual stream (`attn.c_proj`,
  `mlp.c_proj`) use std `0.02 / sqrt(2L)`. Each block adds two contributions; with `2L` roughly independent
  additions the stream's variance grows like `2L x std^2`, so scaling by `1/sqrt(2L)` keeps the stream at a similar
  scale at initialization regardless of depth.
- Sanity check that falls out of this: at step 0 the model is near-uniform, so the loss is about `ln V`. Measured:
  9.05 for V = 8,192 (`ln = 9.01`) and 10.55 for V = 32,768 (`ln = 10.40`).

## 9. Cross-entropy, perplexity, bits per byte, HellaSwag scoring

- **Cross-entropy:** `-log p(correct next token)`, averaged over positions, in nats. Targets of `-100` are ignored
  (used by SFT masking).
- **Perplexity:** `exp(loss)`: the effective number of equally likely choices. Tier 1: loss 1.550 -> 4.71.
- **Bits per byte:** per-token loss depends on the tokenizer (bigger vocab = fewer, harder tokens), so it cannot
  compare models with different vocabularies. Bits per byte = total NLL of a text / ln 2 / its UTF-8 bytes. We
  recover the exact validation text by decoding our token shards, then each model encodes it with its own
  tokenizer (`llm/evaluate.py`). Measured on TinyStories val: ours 0.525, GPT-2 0.853.
- **HellaSwag (completion style):** each example is a context and 4 endings. Score each ending by the model's loss
  on the ending tokens given the context; predict the lowest. `acc` uses the summed loss, `acc_norm` the mean per
  token (removes the bias towards short endings) and is the number usually quoted for small models. Rows start
  with `<|endoftext|>`, as in training. Measured: GPT-2 124M 0.2972 acc_norm on all 10,042 examples. Random is 0.25.

## 10. AdamW, decay groups, LR schedules, batch size in tokens

- **AdamW:** Adam with *decoupled* weight decay (decay applied to the weights directly, not through the gradient).
  Betas (0.9, 0.95): a shorter second-moment memory than the default 0.999 reacts faster to gradient-scale changes,
  which is the standard choice for LLM pretraining.
- **Decay groups:** weight decay only on tensors with >= 2 dimensions (matmul weights, embeddings). Norm gains and
  biases are not decayed: shrinking a norm's scale towards 0 has no regularizing meaning.
- **Schedule:** linear warmup (avoid huge early updates while Adam's statistics are unreliable), then cosine decay
  to `min_lr_ratio x lr` (10%). `lr_at(step, ...)` is a pure function of the step, which keeps resume exact.
- **Gradient clipping** at norm 1.0 caps the damage of an occasional bad batch.
- **Batch size in tokens:** what matters is tokens per optimizer step. Tier 2 uses 524,288 (~0.5M, as GPT-2 small).
  The trainer reaches it with `grad_accum = total_batch_tokens / (micro_batch x block_size x world_size)` micro-
  batches. Each micro-batch's *summed* loss is divided by the number of trained tokens in the whole step (all
  micro-batches, all GPUs), so the accumulated gradient equals that of one big batch (a test checks 2 x 4 sequences
  == 1 x 8 sequences). Dividing each micro-batch's *mean* by `grad_accum` gives the same thing when every token is
  trained, but not with SFT masks (section 15).

## 11. Memory budgeting

**Training state** with AdamW in mixed precision: fp32 weights (4 B), fp32 gradients (4 B), Adam first and second
moments (8 B) = **16 bytes per parameter**. bf16 autocast computes in bf16 but keeps fp32 master weights.

| model | params | 16 B/param |
|---|---|---|
| Tier 1 / laptop_small | 13.77M | 0.22 GB |
| ablation | 10.24M | 0.16 GB |
| Tier 2 / gpt2_124m | 110.12M | 1.76 GB |

**Activations** (stored for the backward pass) scale with micro-batch B x context T x width d x layers L. A useful
estimate (Korthikanti et al. 2022) is about `34 B T d` bytes per layer in 16-bit precision; FlashAttention removes
the extra `5 B H T^2` term of naive attention. **Logits** are often the surprise: B x T x V values, kept in bf16,
upcast to fp32 for the loss, plus their gradient, roughly 10 bytes per element.

Worked through (estimates, checked against measurements):

- **Laptop, laptop_small, B = 16, T = 512:** activations `34 x 16 x 512 x 384 x 6` ~ 0.64 GB; logits
  `16 x 512 x 8192 x 10 B` ~ 0.67 GB; state 0.22 GB. Estimate ~1.5 GB plus allocator slack; measured peak
  allocated **2.25 GB**. B = 32 measured 4.23 GB: more than the 4 GB card, so Windows spills to shared memory and
  throughput fell from 49.9k to 37.6k tokens/s. Hence B = 16 with 8 accumulation steps.
- **A100 80 GB, gpt2_124m, B = 32, T = 1024:** activations `34 x 32 x 1024 x 768 x 12` ~ 10.3 GB; logits
  `32 x 1024 x 32768 x 10 B` ~ 10.7 GB; state 1.76 GB. Estimate ~23 GB; **measured 21.3 GB** with
  `torch.compile`, so the estimate was close and the 80 GB card had plenty of room. Tier 3 (B = 16) measured 11.7 GB.
- **Laptop, gpt2_124m, B = 4:** measured 4.48 GB, already past the 4 GB card. That is why Tier 2 was not run
  locally (9.4k tokens/s, ~74 h).
- **torch.compile** fuses elementwise ops and avoids storing some intermediates: measured 2.30 -> 1.56 GB on the
  laptop model.

## 12. Mixed precision, torch.compile, MFU

- **bf16 autocast:** matmuls run in bfloat16 on tensor cores; bf16 has fp32's exponent range, so no loss scaling is
  needed. GPUs without bf16 fall back to fp16 with `GradScaler` (dynamic loss scaling to avoid underflow). The
  loss is computed on fp32 logits. A side effect seen in this project: cached vs recomputed attention round
  differently in bf16, so long greedy generations can diverge; in fp32 they match exactly.
- **torch.compile** traces the model into a graph and generates fused Triton kernels. Measured in WSL2 on the
  laptop GPU: 58.2k -> 112.4k tokens/s (1.93x), memory 2.30 -> 1.56 GB, identical loss. It needs Linux (Triton),
  `setuptools` and a C compiler at runtime; `cloud/setup.sh` checks all three before any training.
- **MFU (model FLOPs utilization)** = achieved FLOP/s / hardware peak. Training FLOPs per token
  (`GPT.flops_per_token`): `6 N + 12 L H d_head T`, where `N` excludes the learned position table: 6 = 2 (forward
  multiply-add) + 4 (backward: gradients w.r.t. inputs and weights); the second term is attention scores and the
  weighted sum. Computed: 0.774 GFLOP/token for Tier 2 at T = 1024. On an A100 (312 TFLOP/s bf16 dense), 40% MFU
  means `0.4 x 312e12 / 0.774e9` = 161k tokens/s. **Measured on the real run: 217k tokens/s = 54% MFU**
  (`0.774e9 x 217e3 / 312e12`), steady for all 3.27 hours. Laptop MFU in this repo uses an *estimated* 15 TFLOP/s peak that
  is evidently too low (compiled runs read ~72%), so laptop MFU is only meaningful relative to itself.

## 13. Distributed data parallel (DDP)

Each GPU holds a full model copy and processes a different slice of the batch; gradients are averaged with an
all-reduce after backward, so all copies stay identical.

- **Data:** the loader walks one global token stream; each step consumes `world x B x T` tokens and rank `r` reads
  the `r`-th slice. Ranks never overlap and the stream does not depend on the GPU count. Measured consequence: 2
  processes reach the same training loss as 1 (6.9821 at step 20 in both).
- **Accumulation:** `model.no_sync()` skips the all-reduce on all but the last micro-batch.
- **Decisions:** stop/save decisions are made on rank 0 and broadcast, so ranks never diverge on whether to exit.
- **Lesson:** the CPU backend (Gloo) has no `ReduceOp.AVG`; the code sums and divides by world size. Found by a
  2-process run in WSL before any paid run.
- Launch: `torchrun --standalone --nproc_per_node 8 scripts/train.py --preset gpt2_124m`.

## 14. Scaling laws, 6ND, and why 110M on 2.5B tokens

- **Compute:** training cost is about `C = 6 N D` FLOPs (N parameters, D tokens). Tier 2: `6 x 110.1M x 2.5B` =
  1.65e18; with the attention term, 1.94e18 (computed).
- **Chinchilla (Hoffmann et al. 2022):** for a fixed compute budget, loss is minimized with roughly 20 tokens per
  parameter. 110M params -> ~2.2B tokens; 2.5B is just past that, so the budget is spent near the compute-optimal
  point for this model size.
- **Why this size:** it is GPT-2 small's shape, so the comparison with OpenAI's GPT-2 (trained on far more tokens)
  is meaningful, and it fits the budget. Plan: ~4.3 h ($7.24) at 40% MFU on one A100. Measured: 3.27 h ($5.62)
  at 54% MFU. Training longer (5B) was only to be proposed if HellaSwag was still clearly rising; it ended at
  +0.002 per 250M tokens, which does not justify doubling the cost.
- **Small models in this repo:** Tier 1 13.8M on 328M tokens (24 tokens/param), ablations 10.2M on 262M tokens
  (26 tokens/param): all at or past the compute-optimal ratio.

**Measured here: a scaling law that predicted the cloud run** ([results/scaling.md](results/scaling.md),
`scripts/scaling.py`). Four sizes trained on the laptop GPU with the Tier 2 recipe, changing only the size:

| run | shape | non-embedding N | tokens (22.6/param) | full val loss | HellaSwag |
|---|---|---|---|---|---|
| s1 | 4 x 128 | 0.85M | 114M | 4.896 | 0.242 |
| s2 | 6 x 192 | 2.66M | 202M | 4.282 | 0.254 |
| s3 | 8 x 256 | 6.43M | 335M | 4.016 | 0.254 |
| s4 | 8 x 384 | 14.16M | 605M | 3.743 | 0.257 |
| Tier 2 (held out) | 12 x 768 | 84.95M | 2,490M | 3.313 | 0.278 |

- **Fits** (`fit_power`, `fit_saturating`): `L = A x^-alpha` by least squares on `log L` vs `log x`, and
  `L = E + A x^-alpha` by scanning E on a grid and solving the log-linear fit for each E (lowest squared error
  wins). x is non-embedding parameters N or training FLOPs C (`flops_per_token x tokens`, the attention term
  included).
- **Held-out prediction of Tier 2:** `E + A N^-alpha` 3.418 (+3.2%), `A N^-alpha` 3.143 (-5.1%),
  `E + A C^-alpha` 3.481 (+5.1%), `A C^-alpha` 2.970 (-10.3%). That is an extrapolation of 6x in N and 16x in C
  beyond the largest fitted run.
- **Why non-embedding N:** with a 32k vocabulary the embedding is 83% of s1's parameters but 23% of Tier 2's.
  Embedding parameters add little compute per token and little loss, so counting them bends the curve (Kaplan et
  al. 2020).
- **What the fits cannot do:** pin down the irreducible loss E. The two saturating fits give 2.99 and 3.35, and
  3.35 is above what Tier 2 reached. Four points over a 17x range of N carry little information about the
  asymptote. The pure power law (no floor) and the saturating law bracket the truth.
- **Recipe kept fixed across sizes:** batch 65,536 tokens; LR `min(3e-3, 6e-4 x 768 / d)` (wider models get
  smaller steps); warmup `max(50, steps/20)`; cosine to 10%; head size 64; micro-batch 8 so that every size fits
  in 4 GB without spilling to system memory (micro-batch 16 spilled at 4.2-5.0 GB and ran 3-4x slower).
- **Engineering lessons:** every evaluation runs in its own subprocess, because a parent process holding CUDA
  memory from one evaluation crashed the next training run in WSL ("CUDA unknown error"). Heavy jobs run one at a
  time: with 15 GB of RAM, a CPU job running alongside crashed the WSL GPU job a second time.

## 15. Supervised fine-tuning: templates, masking, limits; then DPO

- **Template:** `<|endoftext|><|user|>{user}<|end|><|assistant|>{reply}<|end|><|user|>...`; a system message is
  prepended to the first user turn. At inference the prompt ends with `<|assistant|>` and generation stops at `<|end|>`.
- **Mask:** a token is a training target only if it belongs to an assistant reply, including its closing `<|end|>`
  (so the model learns to stop). Role markers and user text are context. Masked targets become `-100` and are
  ignored by the loss. Measured on the built data: 49,972 training conversations, 46.7M tokens, of which 33.4M
  (71%) are trained on. Verified by decoding an example with the mask marked.
- **Packing:** conversations are concatenated into one stream (each starts with `<|endoftext|>`) and cut into
  windows. Simple and efficient; the limitation is no per-conversation attention mask, so a window can attend
  across a conversation boundary, and long conversations are split.
- **Masked windows and the loss:** in this data, 11.7% of 1024-token windows contain *no* assistant token (long
  prompts, system text). A per-micro-batch mean loss is then 0/0 = NaN; this crashed a laptop SFT test at step 8.
  Even without NaN, a mean of per-batch means gives a batch with 5 trained tokens the same weight as one with
  10,000. The fix: sum the loss over trained tokens and divide by the trained-token count of the whole step
  (`Trainer.train_step`), and the same in `Trainer.evaluate`.
- **Hyperparameters:** lower LR (5e-5), no weight decay, 50 warmup steps, cosine to 0 over 1000 steps of 65,536
  tokens (65.5M tokens, ~1.4 passes over the data).
- **Measured (Tier 3):** 208k tokens/s on the A100, 11.7 GB, 0.094 h, $0.16; held-out loss on assistant tokens
  2.82 -> 1.873.
- **Limits:** SFT teaches format and style, not knowledge. A 110M model will follow the chat format and produce
  fluent replies, but facts and reasoning stay weak.

**After SFT: preference tuning with DPO** ([results/dpo/report.md](results/dpo/report.md), `llm/dpo.py`).
- **Idea:** RLHF fits a reward model, then maximizes reward with a KL penalty to a reference model. That
  KL-constrained problem has a closed-form optimal policy, `pi*(y|x) ~ ref(y|x) exp(r(x,y)/beta)`. Solving it for r gives
  the *implicit reward* `r = beta log(pi/ref)` (plus a term that cancels in pairs). Putting that into the
  Bradley-Terry preference model gives a plain classification loss on (chosen, rejected) pairs:
  `-log sigmoid(beta [(log pi_c - log ref_c) - (log pi_r - log ref_r)])`. There is no reward model, no sampling
  and no RL loop.
- **Sequence log-prob:** the sum of the token log-probs of the reply only (`sequence_logps`; prompt tokens get target
  -100). At step 0 the policy equals the reference, so every pair has loss `log 2 = 0.693` (a unit test checks it).
- **Memory trick:** the reference model is frozen, so its log-probs for every pair are computed once and saved
  (`ref_train.npy`). Training then holds only the policy: 124M params + AdamW in 4 GB.
- **Data:** UltraFeedback binarized; ties dropped (7,387), pairs over 1024 tokens dropped (6,312); 47,436 train
  pairs, rendered with the same chat template as SFT. Chosen and rejected replies of a pair sit side by side in
  one batch.
- **Run:** lr 5e-6, chosen over 1e-6 by two 150-step pilots (held-out loss 0.6475 vs 0.6566); beta 0.1;
  16,000 pairs, 500 steps x 32 pairs; 0.71 h on the laptop GPU; micro-batch 1 pair was faster than 2 (less padding).
- **Result:** held-out loss 0.693 -> 0.611 and reward accuracy 0.663, against 0.585 for "the longer reply wins".
  Both implicit rewards fall (chosen -0.13, rejected -0.49): DPO pushes the pair apart and does not have to
  raise the chosen reply.
- **The catch, measured:** replies got longer (186 -> 247 tokens), ended on their own less often (57% -> 17%) and
  looped more (67% -> 97%). UltraFeedback's chosen replies are 20% longer than the rejected ones, and a 110M model
  can copy length far more easily than quality. This is DPO's known length exploitation; SimPO and R-DPO
  normalise or penalise length for this reason.

## 16. Sampling, the KV cache and quantization

- **Greedy** (`temperature = 0`): argmax. Deterministic, repetitive.
- **Temperature:** divide logits by `t`; `t < 1` sharpens, `t > 1` flattens.
- **Top-k:** keep the k most likely tokens. **Top-p (nucleus):** keep the smallest set whose probability reaches p;
  adapts to how confident the model is. Our implementation always keeps the top-1 token.
- **KV cache:** during generation the keys and values of past positions never change, so store them (`KVCache`,
  pre-allocated per layer) and feed only the new token each step. Cost per new token: without a cache, re-run the
  whole sequence (O(T) matmul work and O(T^2) attention per step); with it, O(1) matmul work and O(T) attention.
  Memory: `2 x L x n_kv_head x d_head x T` values per sequence (GQA shrinks it).
- **Measured** (`READ/results/kv_cache.md`, fp32, outputs identical): Tier 1 model on CPU 1.6x at 64 tokens, 4.1x at
  480; GPT-2 124M on the laptop GPU 1.7x at 512 tokens, 3.1x at 1000. The small model on the GPU shows ~1x: a decode
  step is ~500 small PyTorch ops at ~13 us of CPU dispatch each (~6.7 ms per token, profiled), which hides the
  compute saved. CUDA graphs or `torch.compile(mode="reduce-overhead")` would remove that overhead.

**Facts and retrieval (RAG)** ([results/gk/summary.md](results/gk/summary.md), `llm/gk_bench.py`,
`llm/retrieval.py`).
- **Benchmark:** 80 easy questions, dev (decisions) and test (written up front, scored once). `gen` = greedy reply
  contains an accepted answer; `probe` = the correct ending of a plain statement beats 3 wrong ones (chance 0.25),
  which measures knowledge independent of the chat format.
- **Diagnosis:** base probe 0.65 dev / 0.55 test, chat `gen` 0.275 / 0.200. The facts are partly stored, but the SFT
  style (long tutor replies) rarely states them. A short-answer fine-tune on 102k QA pairs made it worse
  (0.150 / 0.175): the one-word replies lost the "restate the question" lead-in that turns a question into a
  completion.
- **BM25:** `score = sum_t idf(t) tf (k1+1) / (tf + k1 (1 - b + b |d|/avgdl))`, idf `ln(1 + (N-df+0.5)/(df+0.5))`,
  k1 = 1.2, b = 0.75. All per-(passage, term) weights are precomputed into one CSC matrix, so a query is a column
  slice plus a row sum (3 ms over 358,863 passages). A unit test checks it against a brute-force implementation.
- **Reader:** the chat model fine-tuned on "passages + question -> short answer" (SQuAD, SciQ; gold passage plus 1-2
  BM25 distractors, shuffled). It gets the answer for 0.42 of SQuAD questions with only the gold passage, and 0.383
  with 2 distractors.
- **Token-weighted loss cuts both ways:** the per-step token weighting that fixed the SFT NaN also means that a
  6-token answer has ~1% of the weight of a 500-token chat reply. In v1, 3,000 replayed chats were 93% of the trained
  tokens and the reader barely learned (0.21); 300 chats (answers 66% of the signal) gave 0.383.
- **Result:** retrieval puts the answer in the top 3 passages for 82.5% / 72.5% of questions, but end to end only
  0.325 / 0.250. The reader is the bottleneck, and chat validation loss rose 1.78 -> 1.98, so the demo keeps the
  Tier 3 model.

**Quantization** ([results/quantization/report.md](results/quantization/report.md), `llm/quantize.py`).
- **Symmetric absmax:** `scale = max|w| / (2^(b-1) - 1)`, `q = round(w / scale)` clamped to the signed range,
  `w ~ q x scale`. The rounding error is at most half a step, `scale / 2` (a unit test checks it).
- **Granularity:** int8 uses one scale per output channel (row of the weight). int4 has only 15 levels, so it uses
  one scale per *group* of 64 or 128 input weights; a small group means a small range per scale and less error, at
  the cost of more scales to store. int4 values are packed two per byte (`pack_int4`).
- **Weight-only vs weights + activations:** ours stores int8/int4 weights and dequantizes to the compute dtype
  inside `QuantLinear.forward`, so the matmul itself is float. `torch.ao` dynamic quantization also quantizes the
  *input* of each Linear on the fly (one scale per tensor) and runs integer matmuls (fbgemm). That is faster, but it
  is exposed to activation outliers.
- **Tied embedding:** `QuantEmbedding` reads the int8 rows of the quantized output head, so the shared matrix is
  stored once, as in fp32.
- **Measured** (CPU, 250k val tokens): int8 3.99x smaller, +0.0002 loss, 98.9% same top-1; int4 g64 7.5x, +0.044;
  int4 g128 7.7x, +0.054; torch dynamic int8 +0.403 but 2.1x faster decode; with `mlp.c_proj` kept fp32, +0.008
  and 1.9x faster.
- **Outliers, found by elimination:** quantizing one layer type at a time: `attn.c_attn` +0.0020, `attn.c_proj`
  +0.0012, `mlp.c_fc` +0.0024, `mlp.c_proj` **+0.4033**. Its input is the SwiGLU product `silu(gate) x up`, and its
  max/median magnitude reaches 3,252 (layer 5); the other inputs stay at or below 145 (most near 20). With one scale per tensor, int8
  then rounds nearly every typical value to 0 or +-1. Fixes in the literature: keep outlier features in high
  precision (LLM.int8()), or move the range from activations into weights (SmoothQuant). Here, keeping those 12
  layers in fp32 was enough.
- **Why ours is slower on CPU** (13.1 vs 34.2 decode tok/s): dequantizing the whole weight in PyTorch on every call
  adds work and memory traffic; the saving only shows with a fused kernel that dequantizes inside the matmul. Batch-1
  decode is memory-bound, so on a GPU such a kernel reads 4-8x fewer bytes per token.

## 17. Fair ablations

- **One change per variant** against a fixed baseline (`scripts/ablate.py`), same everything else: data order
  (the loader is sequential, so the order does not depend on the seed), token budget, schedule, batch size.
  `gpt2_style` deliberately bundles GPT-2's choices for an end-to-end comparison.
- **Seeds:** the seed changes initialization (and dropout, unused here). Two seeds per variant give a first estimate
  of run-to-run noise. A difference smaller than the seed-to-seed spread is reported as noise, not a finding.
- **Parameter matching:** SwiGLU uses `8d/3` hidden so it matches GELU's `4d`; GQA has fewer parameters by design
  (smaller K/V projections), and the table reports parameters per variant.
- **Budget:** 262M tokens per run (26 tokens/param), long enough that early-training differences have settled.
- **Report:** final validation loss mean +- std, delta vs baseline, throughput, in `READ/results/ablation.md`.

## 18. Cloud workflow and cost control

The rule: **cloud time only for runs already proven on the laptop.** Data, tests, evaluation, plots and docs are
$0 on the laptop. The sequence ([RUNBOOK.md](RUNBOOK.md)):

1. **Pre-flight on the laptop** (`cloud/preflight.sh`, 809 s measured): unit tests, shard integrity, a 20-step run
   of the Tier 2 shape on the real data, the same run interrupted and resumed (must be bit-exact), the smoke-test
   report, the evaluation path, a Hub push to a throwaway repo.
2. **Data on the Hub:** FineWeb-Edu shards are tokenized on the laptop and uploaded to a private dataset; the
   instance only downloads them.
3. **Setup** (`cloud/setup.sh`): pinned versions, non-interactive, target under 10 minutes; checks the GPU, the C
   compiler and `torch.compile` before any training.
4. **Smoke test** (5 min): measured tokens/s, MFU, step time, peak memory, projected hours and dollars, budget left.
   The script waits for a typed `YES`.
5. **Run with a cap:** `--max_budget_usd` checks before every step (with two steps of headroom) and saves before
   exiting. Checkpoints every 30 minutes and on SIGTERM, pushed to the Hub in a background thread, so a crash or
   preemption loses at most 30 minutes; resume is exact, which also makes cheaper interruptible instances viable.
6. **Stop billing:** the scripts print `brev stop` / `brev delete` on every exit; the instance is stopped from the
   laptop with the Brev CLI, never from inside, and the console hours are recorded in `COSTS.md`.

**How the real session went (2026-12-30):** the planned $1.68/h offer was gone, so the cheapest A100 80 GB
($1.72/h, Massed Compute) was chosen with `brev search`. Setup took 58 s. The smoke test reported 217,784 tokens/s,
54% MFU, 21.3 GB and a projected 3.25 h / $5.58; the owner approved. Tier 2 ran 3.27 h with checkpoints on the Hub
every 30 minutes. Tier 3 then ran on the same instance (6 minutes instead of 2.3 h on the laptop). Hashes of the
Hub copies were checked against the instance, logs copied to the laptop, and the instance deleted: ~3.7 h of
instance time, $6.41 in total (Brev console).

## 19. Debugging

- **NaN / inf loss:** the trainer raises immediately on a non-finite loss (no paid hours wasted). Causes: LR too high,
  fp16 overflow (use bf16 or the GradScaler), bad data (`scripts/check_shards.py` checks ids < vocab).
- **Loss spikes:** gradient clipping at 1.0; inspect `grad_norm` in `log.csv`; lower LR or longer warmup.
- **NaN only with masked data:** check for batches with zero trained tokens (SFT). Count them in the data first:
  here 11.7% of windows.
- **Loss stuck at ln V:** labels not shifted, mask wrong, or LR zero. The step-0 loss ~ ln V check catches init bugs.
- **OOM:** lower `--micro_batch_size`; gradient accumulation keeps the tokens per step. On Windows a GPU over its
  memory spills into shared memory instead of crashing: watch for a sudden throughput drop (measured 49.9k -> 37.6k).
- **Slow dataloader:** memory-mapped `uint16` shards, no per-row Python. Lesson from prep: iterating a Hugging Face
  dataset row by row was ~100x slower than Arrow batches.
- **Windows:** `torchrun` fails at rendezvous and `torch.compile` needs Triton, so both are tested in WSL2. Python's
  `write_text` writes CRLF, which breaks bash scripts (`set: pipefail: invalid option`); Git Bash hides the `\r`, and
  `tests/test_repo.py` now fails on CRLF scripts. Redirected stdout is block-buffered, so logs looked empty;
  `train.py` now line-buffers.
- **Benchmarks:** check what is cached. Both BPE encoders cache pieces, so a repetitive corpus measures cache hits.
- **Profiling:** `torch.profiler` showed generation was CPU-dispatch-bound, not GPU-bound (section 16).

## 20. Code tour

| file | what to read first |
|---|---|
| `llm/bpe.py` | `train_merges` (incremental counts + lazy heap), `Tokenizer._bpe`, `encode` (special-token handling) |
| `fastbpe/src/lib.rs` | `bpe_piece` (same algorithm), per-thread cache, `encode_batch_u16` (rayon, raw bytes out) |
| `llm/model.py` | `GPTConfig` (switches, 2/3 rule), `CausalSelfAttention.forward` (GQA, masks with a cache), `GPT._init_weights`, `flops_per_token`, `stream` |
| `llm/data.py` | `TokenLoader`: state = (epoch, shard, pos), rank slicing, SFT masks |
| `llm/sft_data.py` | `render_chat`: template and mask in one pass |
| `llm/trainer.py` | `TrainConfig`/`PRESETS`, `lr_at`, `train_step` (accumulation, AMP, clipping), `run` (eval, limits, checkpoints, smoke report), `checkpoint_state` |
| `llm/evaluate.py` | `val_text_docs` + `lm_metrics` (bits/byte), `hellaswag_rows` + `score_endings`, `load_gpt2` |
| `llm/inference.py` | `stream_text` (UTF-8-safe incremental decode), `fit_chat_history` |
| `scripts/` | thin CLIs over the library; `ablate.py` and `plot_logs.py` produce the ablation table and figures |
| `cloud/` | `setup.sh`, `preflight.sh`, `run_tier2.sh`, `run_tier3.sh`, `RUNBOOK.md` |
| `tests/` | one file per module; `test_trainer.py::test_resume_is_bit_exact` is the most important single test |

## 21. Interview Q&A

1. **Why byte-level BPE?** No unknown tokens, exact round trip, works for any language or code; merges give
   compression on common text.
2. **What does the pre-tokenization regex buy you?** Merges stay within words/numbers/punctuation, so tokens are
   reusable units and the vocabulary is not wasted on cross-word fragments.
3. **How do you make BPE training fast?** Incremental pair counts with an index of which words contain each pair,
   and a lazy max-heap. Only affected words are updated per merge.
4. **How do you know the Rust encoder is correct?** It loads the same merge table and tests assert identical ids to
   the Python reference on varied text, including special tokens and Unicode.
5. **Why 32k vocab for FineWeb but 8k for TinyStories?** Vocab should match the data's diversity: TinyStories uses
   few words; web text benefits from more merges (4.64 bytes/token at 32k).
6. **What is the residual stream?** The running sum that every block reads from and adds to; the identity path keeps
   gradients flowing through depth.
7. **Why tie input and output embeddings?** Saves V x d parameters (23% of Tier 2) and shares structure between
   reading and predicting tokens; usually neutral or better for small models.
8. **Why divide attention scores by sqrt(d_head)?** Keeps the variance of q.k near 1 so softmax does not saturate
   and gradients do not vanish.
9. **What does FlashAttention change?** The memory complexity (O(T) instead of O(T^2)) and speed via tiling in SRAM;
   the math is exactly the same.
10. **What is GQA and why use it?** Several query heads share one K/V head; the KV cache and K/V projections shrink
    by the group factor, with little quality loss. Mostly an inference win.
11. **RoPE vs learned positions?** RoPE rotates q and k so their dot product depends on relative offset; no
    parameters and better behaviour at long range. Learned positions are a table capped at block_size.
12. **Pre-norm vs post-norm?** Pre-norm keeps the residual path an identity, so deep models train stably without
    warmup tricks; it needs a final norm.
13. **RMSNorm vs LayerNorm?** RMSNorm skips mean-centering and bias; cheaper, and empirically as good.
14. **What is SwiGLU and the 2/3 rule?** A gated MLP with three matrices; hidden size 8d/3 keeps parameters equal to
    a 4d GELU MLP.
15. **Why scale residual projections at init?** With 2L additions into the stream, std/sqrt(2L) keeps the stream's
    variance independent of depth at initialization.
16. **What loss do you expect at step 0?** About ln(V): 9.01 for 8k, 10.40 for 32k. Measured 9.05 and 10.55.
17. **Perplexity vs bits per byte?** Perplexity is per token and depends on the tokenizer; bits per byte normalizes
    by text length and compares models with different vocabularies.
18. **How is HellaSwag scored for a base model?** Score each ending's loss given the context, pick the lowest;
    acc_norm averages per token to avoid favouring short endings.
19. **Why AdamW with beta2 = 0.95?** Decoupled weight decay; a shorter second-moment memory reacts faster to
    changing gradient scales, which stabilizes LLM training.
20. **Why no weight decay on norms and biases?** They are scales and offsets; decaying them towards 0 does not
    regularize capacity, it just distorts the function.
21. **Why warmup?** Adam's moment estimates are noisy at the start; large early steps can destabilize training.
22. **How does gradient accumulation stay equivalent to a big batch?** Sum the loss over trained tokens in each
    micro-batch and divide by the trained-token count of the whole step; a test checks 2 x 4 == 1 x 8. (Dividing
    each mean by the number of micro-batches only works when every token is trained.)
23. **Where does training memory go?** 16 bytes/param of state (weights, grads, Adam), activations ~34 B T d per
    layer, and B x T x V logits, which dominate with large vocabularies.
24. **What is MFU and how do you compute it?** Achieved FLOP/s / peak; FLOPs/token = 6N + 12 L H d_head T.
25. **Why bf16 rather than fp16?** Same exponent range as fp32, so no loss scaling; fp16 needs a GradScaler.
26. **What does torch.compile do?** Captures a graph and generates fused kernels: fewer memory round trips and launch
    overheads (1.93x here).
27. **How does DDP keep models in sync?** Identical init, all-reduce of gradients each step, identical optimizer
    updates. Data must be disjoint per rank.
28. **What is Chinchilla's result?** Compute-optimal training uses ~20 tokens per parameter; 110M -> ~2.2B tokens.
29. **Estimate the cost of training Tier 2.** 6ND + attention = 1.94e18 FLOPs; at 40% of 312 TFLOP/s that is 4.3 h,
    ~$7.24 at $1.68/h. Actual: 54% MFU, 3.27 h, $5.62 at $1.72/h.
30. **How do you make training resumable exactly?** Save model, optimizer, scaler, data position, all RNG states and
    the step; the LR is a pure function of the step. Test that interrupted + resumed == uninterrupted bit for bit.
31. **What happens on preemption?** SIGTERM sets a flag; the trainer finishes the current step, saves, pushes and
    exits. At most 30 minutes are lost even on a hard crash.
32. **Why mask user tokens in SFT?** The model should learn to produce replies, not to imitate users; masking also
    keeps the loss focused on the behaviour you want.
33. **What are SFT's limits?** It changes format and style; it cannot add knowledge the base model lacks.
34. **Why does a KV cache help, and when doesn't it?** It removes recomputation of past keys/values (O(T) per step
    instead of O(T^2)); for tiny models on a GPU, dispatch overhead dominates and the gain is hidden.
35. **Top-k vs top-p?** Top-k keeps a fixed count; top-p keeps a probability mass, adapting to the model's confidence.
36. **How do you run a fair ablation?** One change, same data order and budget, several seeds, and only report
    differences larger than the seed-to-seed spread.
37. **How do you keep cloud costs down?** Prove everything on the laptop, tokenize locally, smoke-test with a cost
    projection, cap dollars in the trainer, checkpoint often, stop the instance from outside. Here: $6.41 for
    both tiers against a $50 cap.
38. **Why did SFT produce NaN, and how did you find it?** 11.7% of 1024-token SFT windows have no assistant token,
    so a micro-batch's mean loss was 0/0. Found by a 20-step laptop SFT run on a real checkpoint before using
    the GPU; fixed by token-weighting the loss over the whole step, with regression tests that fail on the old code.
39. **Your Tier 2 model scores 0.279 on HellaSwag and GPT-2 0.297. Why the gap?** Same size and scoring, but GPT-2
    was trained on much more data than our 2.5B tokens, and the gap shrank steadily during training (0.243 at 250M
    tokens) and was still rising at the end, which points at the token budget. This run cannot separate that
    from data or architecture effects.
40. **Why was MFU higher than planned?** The plan assumed 40%; one GPU (no communication), `torch.compile`,
    FlashAttention via SDPA, bf16 and a large micro-batch (32 x 1024) gave 54%.
41. **How would you check a big training run is on track before paying for it?** Fit a scaling law on cheap small
    runs with the same recipe and predict it. Here four laptop runs (5M-27M) predicted the 110M cloud run's loss
    as 3.418 vs 3.313 measured (+3.2%), with `L = E + A N^-alpha` on non-embedding parameters.
42. **Why non-embedding parameters in a scaling law?** Embedding parameters are a lookup: little compute per token and
    little effect on loss. With a 32k vocabulary they are 83% of a 5M model but 23% of a 110M model, so counting them
    distorts the trend between sizes.
43. **Your scaling fit says the irreducible loss is 3.35, but the model reached 3.31. What went wrong?** Nothing in
    the code: four points over a 17x range of N cannot identify the asymptote. The pure power law undershoots, the
    saturating law overshoots; use both as a bracket, and do not report E as a property of the data.
44. **Why is int8 weight quantization nearly free but int8 activation quantization not?** Weights are static and
    well spread, so a scale per output channel fits them (+0.0002 loss). Activations are quantized on the fly with
    one scale per tensor, and the SwiGLU output that feeds `mlp.c_proj` has outliers 3,252x its median, so most
    values round to 0. Quantizing that one layer type alone costs +0.403 (on 102k tokens), as much as all
    layers together; keeping it in fp32 leaves +0.008.
45. **Your int8 model is 4x smaller but slower. Why?** Weight-only quantization without a fused kernel dequantizes the
    whole matrix before a float matmul. The gain needs a kernel that dequantizes in registers (memory-bound decode
    then reads 4x fewer bytes) or integer matmuls (`torch.ao`: 2.1x faster on CPU).
46. **Explain DPO in two sentences.** The KL-regularized RLHF objective has a closed-form optimum, so the reward can be
    written as `beta log(pi/ref)`; plugging that into the Bradley-Terry model turns preference learning into binary
    classification on (chosen, rejected) pairs. No reward model, no sampling, no PPO.
47. **How did you fit DPO on a 4 GB GPU?** The reference model is frozen, so its log-probs for every pair were
    computed once and cached; training holds only the policy. Micro-batches of one pair (chosen + rejected), 32
    pairs per optimizer step by accumulation.
48. **DPO improved your metric. Was the model better?** No: reward accuracy rose to 0.663 (vs 0.585 for "pick the
    longer reply"), but replies grew 33%, and the share ending on their own fell from 57% to 17%. The preference data's
    chosen replies are 20% longer. Always look at behaviour, not only at the training objective; length-normalized
    variants (SimPO, R-DPO) target this failure.
49. **Your chat model gets "capital of India" wrong. How do you tell missing knowledge from bad formatting?**
    Score the same facts two ways: a likelihood probe on plain statements (is the right answer the most likely of
    4?) and free generation in the chat format. Here the probe gave 0.55-0.65 and generation 0.20-0.28, so the
    facts are partly stored but the chat model does not state them. Even so, a probe above chance is not recall.
50. **Why didn't retrieval fix it?** Measure each stage. BM25 put the answer in the top 3 passages for 73-83% of
    questions, but the 110M reader extracted it for only about a third (0.42 on SQuAD even with only the gold
    passage). It copies plausible names from distractors. Fixes would be a longer reader run, an extractive span
    head, a dense retriever, or a larger model.
51. **What went wrong in the first RAG fine-tune?** The data mix. The loss is averaged per trained token, so 3,000
    replayed chat replies (several hundred tokens each) were 93% of the signal and the 6-token answers 7%. The
    reader reached 0.21. Rebalancing to 66% answers gave 0.383. Count *trained tokens* per source, not examples.

## 22. Glossary

- **acc_norm:** HellaSwag accuracy using per-token-averaged ending loss.
- **AdamW:** Adam with decoupled weight decay.
- **Autocast:** PyTorch context that runs eligible ops in lower precision.
- **bf16:** bfloat16; 8-bit exponent like fp32, 7-bit mantissa.
- **Bits per byte:** NLL in bits divided by the text's UTF-8 length; tokenizer-independent.
- **BPE:** byte-pair encoding; builds a vocabulary by repeatedly merging frequent pairs.
- **Causal mask:** prevents a position from attending to later positions.
- **Chinchilla:** compute-optimal scaling result, ~20 tokens per parameter.
- **DDP:** distributed data parallel; one model copy per GPU, gradients all-reduced.
- **DPO:** direct preference optimization; preference tuning as a classification loss on (chosen, rejected) pairs.
- **Dynamic quantization:** weights quantized ahead of time, activations quantized per call from their observed range.
- **FlashAttention:** exact attention computed in SRAM tiles; O(T) memory.
- **GQA:** grouped-query attention; fewer K/V heads than query heads.
- **Gradient accumulation:** summing gradients over micro-batches before one optimizer step.
- **Group-wise quantization:** one scale per block of g consecutive weights (here 64 or 128).
- **HellaSwag:** commonsense sentence-completion benchmark, 4 endings per example.
- **KV cache:** stored keys/values of past positions for incremental decoding.
- **MFU:** model FLOPs utilization; achieved / peak FLOP/s.
- **Perplexity:** exp(cross-entropy per token).
- **Pre-norm:** normalization applied to a sublayer's input, not to the residual sum.
- **Residual stream:** the running sum of block outputs that carries information through the model.
- **RMSNorm:** normalization by root mean square, no centering.
- **RoPE:** rotary position embedding; rotates q/k by position-dependent angles.
- **SDPA:** `torch.nn.functional.scaled_dot_product_attention`, dispatching to fused kernels.
- **SFT:** supervised fine-tuning on demonstrations (here, chat conversations).
- **SwiGLU:** gated MLP `W2 (silu(Wg x) * Wu x)`.
- **Tied embeddings:** the output head reuses the input embedding matrix.
- **Implicit reward (DPO):** `beta log(pi(y|x) / ref(y|x))`, the reward the policy implicitly optimizes.
- **Non-embedding parameters:** parameter count without the embedding table; the N of Kaplan-style scaling laws.
- **Top-p / nucleus sampling:** sample from the smallest set of tokens with cumulative probability >= p.
- **Warmup:** linear LR ramp at the start of training.
