---
license: mit
language:
- en
datasets:
- HuggingFaceTB/smol-smoltalk
base_model: prahasH10/gpt2-124m-fineweb
library_name: pytorch
pipeline_tag: text-generation
tags:
- gpt
- from-scratch
- sft
- chat
---

# gpt2-124m-chat: a 110M chat model, fine-tuned from a from-scratch base

[prahasH10/gpt2-124m-fineweb](https://huggingface.co/prahasH10/gpt2-124m-fineweb) after supervised
fine-tuning (SFT) on 50k conversations from
[smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk). The loss covers the assistant's
replies only. Training took 6 minutes on one A100, $0.16 of GPU time. The tokenizer, model, training loop and chat
template are all our own code.

**What to expect:** the model has learned the chat *format*. It answers as an assistant (often opening with
"Sure, here's ..." and using numbered lists), and short answers end their turn with `<|end|>`. It has not learned
reliable *content*. At 110M parameters,
most answers contain factual errors or repetition. It is a demonstration of the pipeline, not an assistant to rely
on.

## Results

- Held-out loss on assistant tokens (1,000 validation conversations): **2.82 -> 1.873** over 1,000 steps.
- Side by side on 30 fixed prompts (temperature 0.7, same seed):
  - The base model, given the chat template, produces garbage (`ſſſſ...`): its `<|user|>` and `<|assistant|>`
    embeddings were never trained.
  - The SFT model replies in assistant style. Some answers start right, but most go wrong.

Real excerpts, cut with "...":

| prompt | reply |
|---|---|
| What is the capital of France? | The capital of France is Paris. It is a city that is a UNESCO World Heritage Site, ... The capital was founded in 1804 ... |
| Give me three tips for better sleep. | Sure, here are 5 tips for better sleep: 1. Use Sleep-Enhanced Sleep Supplements ... 2. Get enough Sleep: ... Aim for 7-9 hours of sleep per night. ... |
| What is the largest planet in our solar system? | The largest planet in our solar system is our Sun, which is a tiny, massive star ... |

6 of the 30 replies start with "Here's a revised version", a habit from the rewriting tasks in the SFT data.

## Chat format

```
<|endoftext|><|user|>{message}<|end|><|assistant|>{reply}<|end|><|user|>...
```

A system message, if any, is prepended to the first user turn. Generation stops at `<|end|>`. Ordinary text can
never encode to the special tokens, so a user typing `<|assistant|>` cannot inject a role marker.

## Training

| | |
|---|---|
| base | prahasH10/gpt2-124m-fineweb `best.pt` (110.12M params, 2.5B pretraining tokens) |
| data | 49,972 conversations from smol-smoltalk: 46.7M tokens, of which 33.4M (assistant replies) are trained on |
| steps / batch | 1,000 x 65,536 tokens (65.5M tokens, ~1.4 epochs), 16 x 1024 per micro-batch |
| optimizer | AdamW, LR 5e-5, 50 warmup steps, cosine to 0, no weight decay |
| loss | cross-entropy on assistant tokens only, averaged over all trained tokens of each step |
| hardware | 1x A100 80 GB, 208k tokens/s, 11.7 GB peak; 0.094 h, $0.16 |

One detail that mattered: 11.7% of the 1024-token training windows contain no assistant token at all. A
per-micro-batch mean loss is 0/0 there, so the first laptop test went NaN. The trainer therefore divides the summed
loss by the number of trained tokens in the whole step.

## How to use

```python
from llm.evaluate import load_model
from llm.inference import chat_ids, chat_stop_ids, stream_text

lm = load_model("hf:prahasH10/gpt2-124m-chat/best.pt", device="cpu")
msgs = [{"role": "user", "content": "What is the capital of France?"}]
print("".join(stream_text(lm.model, lm.tok, chat_ids(lm.tok, msgs), 120, chat_stop_ids(lm.tok),
                          temperature=0.7, top_k=50)))
```

## Files

`best.pt` (weights + config, lowest validation loss), `last.pt` (full training state), `tokenizer.json`,
`config.json`, `log.csv` (training log).

## Preference tuning (DPO, not in this repo)

DPO on 16,000 UltraFeedback pairs raised held-out reward accuracy to 0.663, but made replies 33% longer and more
repetitive (ended on their own: 57% -> 17%), so this repository keeps the SFT weights. Report:
https://github.com/PrahasHegde/LLM/blob/main/READ/results/dpo/report.md

## Limitations

- Frequent factual errors, repetition and off-topic answers. Do not use its output as information.
- No preference tuning (RLHF/DPO) and no safety tuning.
- English only. Conversations were packed into 1024-token windows without per-conversation attention masks.
