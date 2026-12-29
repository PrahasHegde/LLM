# Developer guide: a GPT from scratch, explained

This guide explains every part of the project: what it does, why it is built that way, and the numbers measured
on this hardware. It doubles as interview preparation (section 21). Numbers marked *measured* come from
`docs/results/` or the logs; *computed* ones come from formulas in the code; *estimates* are labelled as such.

**Contents.** 1 LLM end to end · 2 BPE · 3 embeddings and the residual stream · 4 attention, GQA, FlashAttention ·
5 positions: learned vs RoPE · 6 normalization · 7 MLPs · 8 initialization · 9 loss, perplexity, HellaSwag ·
10 optimization · 11 memory budgeting · 12 mixed precision, compile, MFU · 13 DDP · 14 scaling laws ·
15 SFT · 16 sampling and the KV cache · 17 fair ablations · 18 cloud workflow · 19 debugging · 20 code tour ·
21 interview Q&A · 22 glossary

---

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
(`docs/results/tokenizer_benchmark.md`): uncached Python BPE merges 241k tokens/s; the Rust encoder writing raw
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
rounding to 64 causes the small difference, reported per variant in `docs/results/ablation.md`).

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
  batches, dividing each micro-loss by `grad_accum` so the accumulated gradient equals that of one big batch (a test
  checks 2 x 4 sequences == 1 x 8 sequences).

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
  `32 x 1024 x 32768 x 10 B` ~ 10.7 GB; state 1.76 GB. Estimate ~23 GB, so B = 64 (~45 GB) probably fits too;
  the smoke test measures the real peak before committing.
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
  means `0.4 x 312e12 / 0.774e9` = 161k tokens/s. Laptop MFU in this repo uses an *estimated* 15 TFLOP/s peak that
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
  is meaningful, and it fits the budget: ~4.3 h ($7.24) at 40% MFU on one A100 (computed plan; the smoke test
  measures the real rate). Training longer (5B) is only proposed if HellaSwag is still clearly rising.
- **Small models in this repo:** Tier 1 13.8M on 328M tokens (24 tokens/param), ablations 10.2M on 262M tokens
  (26 tokens/param): all at or past the compute-optimal ratio.

## 15. Supervised fine-tuning: templates, masking, limits

- **Template:** `<|endoftext|><|user|>{user}<|end|><|assistant|>{reply}<|end|><|user|>...`; a system message is
  prepended to the first user turn. At inference the prompt ends with `<|assistant|>` and generation stops at `<|end|>`.
- **Mask:** a token is a training target only if it belongs to an assistant reply, including its closing `<|end|>`
  (so the model learns to stop). Role markers and user text are context. Masked targets become `-100` and are
  ignored by the loss. Measured on the built data: 49,972 training conversations, 46.7M tokens, of which 33.4M
  (71%) are trained on. Verified by decoding an example with the mask marked.
- **Packing:** conversations are concatenated into one stream (each starts with `<|endoftext|>`) and cut into
  windows. Simple and efficient; the limitation is no per-conversation attention mask, so a window can attend
  across a conversation boundary, and long conversations are split.
- **Hyperparameters:** lower LR (5e-5), no weight decay, cosine to 0 over 1000 steps.
- **Limits:** SFT teaches format and style, not knowledge. A 110M model will follow the chat format and produce
  fluent replies, but facts and reasoning stay weak.

## 16. Sampling and the KV cache

- **Greedy** (`temperature = 0`): argmax. Deterministic, repetitive.
- **Temperature:** divide logits by `t`; `t < 1` sharpens, `t > 1` flattens.
- **Top-k:** keep the k most likely tokens. **Top-p (nucleus):** keep the smallest set whose probability reaches p;
  adapts to how confident the model is. Our implementation always keeps the top-1 token.
- **KV cache:** during generation the keys and values of past positions never change, so store them (`KVCache`,
  pre-allocated per layer) and feed only the new token each step. Cost per new token: without a cache, re-run the
  whole sequence (O(T) matmul work and O(T^2) attention per step); with it, O(1) matmul work and O(T) attention.
  Memory: `2 x L x n_kv_head x d_head x T` values per sequence (GQA shrinks it).
- **Measured** (`docs/results/kv_cache.md`, fp32, outputs identical): Tier 1 model on CPU 1.6x at 64 tokens, 4.1x at
  480; GPT-2 124M on the laptop GPU 1.7x at 512 tokens, 3.1x at 1000. The small model on the GPU shows ~1x: a decode
  step is ~500 small PyTorch ops at ~13 us of CPU dispatch each (~6.7 ms per token, profiled), which hides the
  compute saved. CUDA graphs or `torch.compile(mode="reduce-overhead")` would remove that overhead.

## 17. Fair ablations

- **One change per variant** against a fixed baseline (`scripts/ablate.py`), same everything else: data order
  (the loader is sequential, so the order does not depend on the seed), token budget, schedule, batch size.
  `gpt2_style` deliberately bundles GPT-2's choices for an end-to-end comparison.
- **Seeds:** the seed changes initialization (and dropout, unused here). Two seeds per variant give a first estimate
  of run-to-run noise. A difference smaller than the seed-to-seed spread is reported as noise, not a finding.
- **Parameter matching:** SwiGLU uses `8d/3` hidden so it matches GELU's `4d`; GQA has fewer parameters by design
  (smaller K/V projections), and the table reports parameters per variant.
- **Budget:** 262M tokens per run (26 tokens/param), long enough that early-training differences have settled.
- **Report:** final validation loss mean +- std, delta vs baseline, throughput, in `docs/results/ablation.md`.

## 18. Cloud workflow and cost control

The rule: **cloud time only for runs already proven on the laptop.** Data, tests, evaluation, plots and docs are
$0 on the laptop. The sequence (`cloud/RUNBOOK.md`):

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
6. **Stop billing:** the scripts print `brev stop` / `brev delete` on every exit; the owner runs them and records the
   console hours in `COSTS.md`.

## 19. Debugging

- **NaN / inf loss:** the trainer raises immediately on a non-finite loss (no paid hours wasted). Causes: LR too high,
  fp16 overflow (use bf16 or the GradScaler), bad data (`scripts/check_shards.py` checks ids < vocab).
- **Loss spikes:** gradient clipping at 1.0; inspect `grad_norm` in `log.csv`; lower LR or longer warmup.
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
22. **How does gradient accumulation stay equivalent to a big batch?** Divide each micro-batch loss by the number
    of micro-batches before backward; a test checks 2 x 4 == 1 x 8.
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
    ~$7.24 at $1.68/h.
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
    projection, cap dollars in the trainer, checkpoint often, stop the instance from outside.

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
- **FlashAttention:** exact attention computed in SRAM tiles; O(T) memory.
- **GQA:** grouped-query attention; fewer K/V heads than query heads.
- **Gradient accumulation:** summing gradients over micro-batches before one optimizer step.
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
- **Top-p / nucleus sampling:** sample from the smallest set of tokens with cumulative probability >= p.
- **Warmup:** linear LR ramp at the start of training.
