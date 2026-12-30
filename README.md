# GPT from scratch: tokenizer, model, training and chat fine-tuning on a $50 budget

**Models:** [gpt2-124m-fineweb](https://huggingface.co/prahasH10/gpt2-124m-fineweb) (base) ·
[gpt2-124m-chat](https://huggingface.co/prahasH10/gpt2-124m-chat) (SFT) · **Demo:** `python app.py` (local Gradio) ·
**Guide:** [READ/developer_guide.md](READ/developer_guide.md)

A GPT-style language model built end to end without HF `transformers`, `tiktoken` or `sentencepiece`:
a byte-level BPE tokenizer (Python reference + Rust/PyO3 encoder that matches it token for token), a
configurable decoder-only transformer, a training loop with exact resume and cost limits, evaluation against
OpenAI's GPT-2 with the *same* code, and supervised fine-tuning into a small chat model. Everything that does
not need a big GPU runs on a 4 GB laptop; the one cloud run is planned, smoke-tested and capped in dollars.

## Results

All numbers below come from logs in [READ/results/](READ/results/). Nothing here is estimated or copied from elsewhere.

| model | params | data | tokens | val loss | bits/byte | HellaSwag acc_norm | hardware | time | cost |
|---|---|---|---|---|---|---|---|---|---|
| **Tier 1** (ours) | 13.8M | TinyStories | 328M | 1.550 (ppl 4.71) | 0.525 | 0.272 | RTX 3050 Ti laptop 4 GB | 1.66 h | $0 |
| OpenAI GPT-2 124M, on TinyStories val | 124.4M | WebText | - | 2.385 (own tokenizer) | 0.853 | 0.297 | - | - | - |
| **Tier 2** (ours) | 110.1M | FineWeb-Edu | 2.5B | 3.313 (ppl 27.4) | 1.0369 | 0.278 | 1x A100 80 GB (Brev) | 3.27 h | $5.62 |
| OpenAI GPT-2 124M, on FineWeb-Edu val | 124.4M | WebText | - | 3.293 (own tokenizer) | **1.0311** | **0.297** | - | - | - |
| **Tier 3** chat (ours, SFT of Tier 2) | 110.1M | smol-smoltalk | 65.5M (1.4 epochs) | 1.873 (assistant tokens) | - | - | same A100 | 0.094 h | $0.16 |

- *Bits per byte* compares models with different tokenizers: total loss of the same text in bits divided by its
  UTF-8 length. On TinyStories text the 13.8M in-domain model beats the 9x larger general GPT-2 (0.525 vs 0.853).
- **Tier 2 vs GPT-2 on FineWeb-Edu text:** 1.0369 vs 1.0311 bits/byte, within 0.6%, with 11% fewer parameters.
  On HellaSwag GPT-2 is still ahead (0.297 vs 0.278); ours rose steadily from 0.243 at 250M tokens and was still
  climbing at 2.5B ([curve](docs/img/tier2_hellaswag.png)).
- HellaSwag: completion-style scoring of all 10,042 validation examples; GPT-2 124M scores 0.2972 under our code.
  Random is 0.25.
  The TinyStories model is barely above random, as expected for a model trained only on children's stories.

![Tier 1 loss](docs/img/tier1_loss.png)

## Efficiency

| run | tokens/s | MFU | peak memory | GPU-hours | $ |
|---|---|---|---|---|---|
| Tier 1, laptop, eager (Windows) | 55.7k | ~36%* | 2.25 GB | 1.66 | 0 |
| Tier 1 model, laptop, `torch.compile` (WSL2) | 112.4k (1.93x) | ~72%* | 1.56 GB | (60-step benchmark) | 0 |
| Ablation model (10.2M), laptop, compiled (WSL2) | 121-128k | ~57%* | 1.31 GB | 7.7 (12 runs, 3.1B tokens) | 0 |
| Tier 2, A100 80 GB SXM4, compiled | 217k | 54% | 21.3 GB | 3.27 | 5.62 |
| Tier 3 SFT, same A100, compiled | 208k | 52% | 11.7 GB | 0.094 | 0.16 |

\* MFU on the laptop uses an *estimated* peak of 15 TFLOP/s; the compiled 72% shows that estimate is low, so read
laptop MFU as relative only. Total spend: **~$6.36 of the $50 cap** ($6.04 of training plus instance boot, setup
and idle minutes; [READ/COSTS.md](READ/COSTS.md)).

**Plan vs actual (Tier 2):** 110.1M params x 2.5B tokens = 1.94e18 training FLOPs. Planned at 40% MFU: 4.3 h,
$7.24. Actual: 54% MFU, 3.27 h, $5.62. A 5-minute smoke test measured the rate and projected the cost before the
run was approved, and `--max_budget_usd` would have stopped it cleanly before its $18 cap.

![Tier 2 loss](docs/img/tier2_loss.png)

## Ablations

Six variants of a 10.2M-param model, one change each vs a modern baseline (RoPE, RMSNorm, SwiGLU, full
multi-head attention), same data order and token budget (262M tokens), 2 seeds each.

| variant | change | val loss (mean +- std, 2 seeds) | delta vs baseline |
|---|---|---|---|
| baseline | - | 1.6734 +- 0.0022 | - |
| learned_pos | absolute learned positions | 1.6736 +- 0.0018 | +0.0002 (noise) |
| layernorm | LayerNorm instead of RMSNorm | 1.6736 +- 0.0029 | +0.0002 (noise) |
| gelu_mlp | GELU MLP instead of SwiGLU (param-matched) | 1.6856 +- 0.0078 | +0.012 |
| gpt2_style | all of the above + biases | 1.7088 +- 0.0001 | **+0.035** |
| gqa | 2 key/value heads for 4 query heads (-6% params) | 1.6753 +- 0.0022 | +0.0019 (noise) |

![Ablations](docs/img/ablation.png)

What the numbers support (TinyStories, 10M params, 262M tokens, 2 seeds; full table in
[READ/results/ablation.md](READ/results/ablation.md)):

- **The GPT-2 recipe is clearly worse:** +0.035, about 15x the baseline's seed spread, and it trails for the whole run.
- **SwiGLU vs GELU is the only single change that shows up:** both GELU seeds (1.6800, 1.6911) are worse than both
  baseline seeds (1.6718, 1.6750), but with 2 noisy seeds the size of the gap is uncertain.
- **RoPE vs learned positions and RMSNorm vs LayerNorm:** no measurable difference at this scale and context (256).
  Their benefits are usually argued for longer contexts and larger models, which this sweep does not test.
- **GQA (2 KV heads) costs nothing measurable** while shrinking the KV cache 2x and the model by 6%.
- Together the GPT-2 changes cost more than GELU alone (+0.035 vs +0.012), although learned positions and LayerNorm
  are neutral alone. Biases were not tested alone, so this sweep cannot say where the extra +0.023 comes from.

## Chat examples

30 fixed prompts, temperature 0.7, same seed, base vs SFT side by side:
[READ/results/tier3/report.md](READ/results/tier3/report.md). Excerpts from the SFT model (cut with "..."):

| prompt | SFT reply |
|---|---|
| What is the capital of France? | The capital of France is Paris. It is a city that is a UNESCO World Heritage Site, ... The capital was founded in 1804 ... |
| Give me three tips for better sleep. | Sure, here are 5 tips for better sleep: 1. Use Sleep-Enhanced Sleep Supplements ... 2. Get enough Sleep: ... Aim for 7-9 hours of sleep per night. ... |
| What is the largest planet in our solar system? | The largest planet in our solar system is our Sun, which is a tiny, massive star ... |
| Write a haiku about the ocean. | Here's a revised version of the poem in a more formal tone: ... |

What SFT did and did not do, honestly:
- **Format: yes.** The base model, given the chat template, produces garbage (`ſſſſ...`): its `<|user|>` and
  `<|assistant|>` embeddings were never trained. After SFT the replies are in assistant style (often "Sure,
  here's ..." and numbered lists).
- **Content: mostly no.** Facts are often wrong (the Sun as a planet, "5 tips" for three), lists repeat, and 6 of
  30 replies start with "Here's a revised version", a rewriting habit from the SFT data. At 110M parameters and
  2.5B pretraining tokens this is expected: SFT teaches behaviour, not knowledge.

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

Each design choice is a config switch (`pos_emb`, `norm`, `mlp`, `n_kv_head`), which is what the ablation uses;
`gpt2_style` reproduces OpenAI's GPT-2 exactly, so its weights load into the same class for evaluation.

## Engineering highlights (all measured)

- **Tokenizer:** incremental pair counts + lazy heap for training (32,768-token vocab on 203 MB in 40 s). The Rust
  encoder is tested to produce identical ids to the Python reference and encodes 5.7M tokens/s on 16 threads,
  vs 241k tokens/s for uncached Python ([benchmark](READ/results/tokenizer_benchmark.md)). 2.5B FineWeb-Edu
  tokens were encoded on the laptop in 880 s, so no GPU time is spent on data.
- **Exact resume:** a checkpoint holds model, optimizer, loss scaler, data-loader position, all RNG states and the
  paid seconds so far. Interrupted-then-resumed equals uninterrupted bit for bit, on unit tests and on the real
  Tier 2 configuration ([cloud/preflight.sh](cloud/preflight.sh)). SIGTERM, budget and time limits all save first.
- **DDP:** the loader gives every rank a disjoint slice of the same global stream, so 2 processes reach the same
  training loss as 1 (6.9821 at step 20 in both).
- **torch.compile:** 1.93x tokens/s and 32% less memory on the laptop GPU with the identical loss.
- **KV cache:** outputs identical to full recomputation (fp32); 4.1x faster on CPU at 480 tokens and 3.1x for GPT-2
  on the GPU at 1000 tokens ([benchmark](READ/results/kv_cache.md)).
- **Cost control:** pre-flight checklist on the laptop, 5-minute smoke test with a cost projection, typed
  confirmation, dollar cap, checkpoints pushed to the Hub every 30 minutes, and `brev stop/delete` printed on
  every exit ([runbook](READ/RUNBOOK.md)).
- **Tests:** 119 pytest tests (tokenizer round trip and Rust == Python, model variants, causality, KV cache,
  weight tying, overfitting a batch, SFT loss mask, loader resume, trainer resume/SIGTERM/budget, evaluation).

## Reproduce

```bash
pip install -e . && pip install -r requirements.txt     # torch: install the CUDA build first
maturin develop --release -m fastbpe/Cargo.toml          # optional Rust encoder (needs a Rust toolchain)
python -m pytest

python scripts/prepare_data.py --dataset tinystories --out data/tinystories
python scripts/train.py --preset laptop_small                         # Tier 1 (~1.7 h on a 4 GB GPU)
python scripts/evaluate.py --model checkpoints/laptop_small/best.pt --model gpt2 --data_dir data/tinystories
python scripts/sample.py --model checkpoints/laptop_small/best.pt --prompt "Once upon a time"
python scripts/ablate.py                                              # 6 variants x 2 seeds
python scripts/prepare_fineweb.py --tokens 2.5e9 --hub_repo <user>/<dataset>   # Tier 2 data
# cloud: READ/RUNBOOK.md (setup.sh -> run_tier2.sh); SFT: run_tier3.sh or --preset sft locally
python scripts/chat.py --model checkpoints/sft/best.pt
```

## Repository layout

| path | contents |
|---|---|
| `llm/` | `bpe.py` tokenizer, `fast.py` Rust bridge, `model.py`, `data.py` loader, `sft_data.py` chat template + mask, `trainer.py`, `evaluate.py`, `inference.py` |
| `fastbpe/` | Rust/PyO3 parallel encoder |
| `scripts/` | `prepare_*`, `train.py`, `evaluate.py`, `sample.py`, `chat.py`, `ablate.py`, `plot_logs.py`, `bench_tokenizer.py`, `check_shards.py` |
| `cloud/` | `setup.sh`, `run_tier2.sh`, `run_tier3.sh`, `preflight.sh` (runbook: `READ/RUNBOOK.md`) |
| `app.py` | Gradio demo (base + chat tabs) |
| `docs/` | results, plots, developer guide |

## What I learned

- Benchmarks lie by default: both tokenizers cache pieces, and TinyStories reuses so few words that the first
  numbers measured mostly cache hits (pure Python looked like 1.35M tokens/s, Rust on 1 thread only 1.3x faster).
  Uncached, Python merges 241k tokens/s; the 16-thread Rust bytes path is 23.7x that.
- Small-model decoding on a GPU is bound by Python/ATen dispatch (~500 ops x ~13 us per token, profiled), so a KV
  cache shows no speed-up there until sequences get long. The cache is still exact: verified in fp32, because in
  bf16 cached and recomputed attention round differently and greedy outputs drift after a few hundred tokens.
- Validate the Linux path before paying for it: a 2-process DDP run found that Gloo has no `ReduceOp.AVG`, and the
  `torch.compile` test found that Triton needs `setuptools` and a C compiler. Each would have failed at the start
  of a paid run. Windows also silently turned a shell script into CRLF, which bash rejects; a test now guards it.
- In-domain data beats scale on in-domain text (0.525 vs 0.853 bits/byte against a 9x larger model), and says
  nothing about general ability (HellaSwag near random).

## Limitations

- Small models: fluent text, weak facts and reasoning. Tier 2 is GPT-2-small sized on 2.5B tokens, well below
  GPT-2's training budget.
- SFT packs conversations into one stream without a per-conversation attention mask (each starts with
  `<|endoftext|>`); conversations longer than the context window are split.
- HellaSwag is the only downstream benchmark. Laptop MFU uses an estimated hardware peak.

## License

MIT, see [LICENSE](LICENSE).
