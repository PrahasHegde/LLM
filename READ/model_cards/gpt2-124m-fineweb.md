---
license: mit
language:
- en
datasets:
- HuggingFaceFW/fineweb-edu
library_name: pytorch
pipeline_tag: text-generation
tags:
- gpt
- from-scratch
- pretraining
- rope
- swiglu
---

# gpt2-124m-fineweb: a GPT-2-small-sized model trained from scratch

A 110M-parameter decoder-only transformer, trained from scratch on 2.5B tokens of
[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) on one A100 in 3.27 hours, for $5.62 of
GPU time. Every part of it is our own code: a byte-level BPE tokenizer, the model, the training loop and the
evaluation, with no `transformers` model classes. The chat version is
[prahasH10/gpt2-124m-chat](https://huggingface.co/prahasH10/gpt2-124m-chat).

This is a **base model**: it continues text and does not follow instructions.

## Results

Scored with the same evaluation code as OpenAI's GPT-2 124M, whose weights were loaded into our own model class.
Both models are scored on the same 48.4 MB of FineWeb-Edu validation text, and on all 10,042 HellaSwag validation
examples.

| model | params | bits/byte (FineWeb-Edu val) | HellaSwag acc_norm | HellaSwag acc |
|---|---|---|---|---|
| OpenAI GPT-2 124M | 124.4M | **1.0311** | **0.2972** | 0.2848 |
| this model | 110.1M | 1.0369 | 0.2780 | 0.2755 |

- **Bits per byte** is used instead of perplexity because the two models use different tokenizers. On text
  compression they are within 0.6%.
- **HellaSwag** is scored completion-style: each ending's loss given the context, normalized by length. Random
  chance is 0.25. Ours rose steadily during training, from 0.243 at 250M tokens to 0.278 at 2.5B, and was still
  rising at the end.
- Validation loss is 3.313 per token of our 32k tokenizer (perplexity 27.5) on the full 10.5M-token split.

## Quantization (measured)

Post-training quantization with the project's own `llm/quantize.py`, on 250k FineWeb-Edu val tokens (CPU):
int8 weights 110 MB (from 441 MB) for +0.0002 loss; int4 weights (group 64) 59 MB for +0.044. PyTorch's dynamic int8
(activations too) costs +0.40, because the inputs of `mlp.c_proj` have outliers up to 3,252x their median; keeping
those layers in fp32 brings it to +0.008. Report:
https://github.com/PrahasHegde/LLM/blob/main/READ/results/quantization/report.md

## Architecture

| | |
|---|---|
| layers / heads / width | 12 / 12 / 768 (head size 64) |
| context | 1024 tokens |
| vocabulary | 32,768, byte-level BPE trained on FineWeb-Edu (4.64 bytes/token) |
| positions | RoPE |
| normalization | RMSNorm, pre-norm |
| MLP | SwiGLU, hidden size 2048 (parameter-matched to a 4x GELU MLP) |
| other | tied input/output embeddings, no biases, scaled residual init |
| parameters | 110.12M (84.95M non-embedding) |

The RoPE + RMSNorm + SwiGLU block was chosen after an ablation at 10M parameters. There, the GPT-2 recipe
(learned positions, LayerNorm, GELU, biases) gave +0.035 validation loss, about 15x the seed-to-seed spread.

## Training

| | |
|---|---|
| data | FineWeb-Edu sample-10BT, first 2.5B tokens (25 shards of ~100M) |
| tokens | 2.5B (~23 tokens per parameter, close to compute-optimal) |
| batch | 524,288 tokens/step (32 x 1024, 16 accumulation steps), 4,768 steps |
| optimizer | AdamW, betas (0.9, 0.95), weight decay 0.1 on matrices only, gradient clipping 1.0 |
| learning rate | 6e-4 peak, 300 warmup steps, cosine decay to 6e-5 |
| precision | bf16 autocast, `torch.compile` |
| hardware | 1x A100 80 GB SXM4 (NVIDIA Brev), 217k tokens/s, 54% MFU, 21.3 GB peak |
| time / cost | 3.27 h of training, $5.62 at $1.72/h |

## Files

| file | what |
|---|---|
| `best.pt` | weights + model config (440 MB); lowest validation loss, at step 4,750 |
| `last.pt` | full training state (weights, AdamW state, data position, RNG) for exact resume (1.3 GB) |
| `tokenizer.json` | the BPE tokenizer: merges, special tokens, split pattern |
| `config.json` | model and training configuration |
| `log.csv` | the training log: loss, LR, grad norm, tokens/s, MFU, memory, cost, val loss, HellaSwag |

## How to use

The checkpoints load with the project's own code, not with `transformers`:

```python
from llm.evaluate import load_model
from llm.inference import completion_ids, stream_text

lm = load_model("hf:prahasH10/gpt2-124m-fineweb/best.pt", device="cpu")
ids = completion_ids(lm.tok, "Photosynthesis is")
print("Photosynthesis is" + "".join(stream_text(lm.model, lm.tok, ids, 80, set(), temperature=0.8, top_k=50)))
```

## Limitations

- Small: 110M parameters and 2.5B tokens. It writes fluent, on-topic text but often gets facts wrong.
- English educational web text only, and it carries that data's biases. Not for production use or factual
  questions.
- It has no safety tuning.
