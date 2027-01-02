# Resume bullets and LinkedIn post

Every number below is from the project's logs (see [results/](results/) and [COSTS.md](COSTS.md)).

## Resume bullets

- **Built a GPT-style language model from scratch in PyTorch:** a byte-level BPE tokenizer with a Rust/PyO3
  encoder (23.7x faster than the uncached Python reference, identical output), a configurable transformer (RoPE, RMSNorm,
  SwiGLU, GQA, KV cache), the training loop, the evaluation and chat fine-tuning. No Hugging Face `transformers`
  model code; 134 tests and CI.
- **Pretrained a 110M-parameter model on 2.5B FineWeb-Edu tokens** on one A100 in 3.27 h, at 54% MFU, for $5.62.
  It came within 0.6% of OpenAI GPT-2 124M on bits per byte (1.037 vs 1.031) under the same evaluation code, then
  was fine-tuned into a chat model in 6 minutes. Total cloud spend: $6.41 of a $50 budget.
- **Engineered for cost and reliability:** bit-exact resume, in-trainer dollar caps, 30-minute checkpoints to the
  Hugging Face Hub, and laptop testing that caught 9 bugs before they could cost GPU time. One was a NaN in SFT from
  fully masked batches (11.7% of training windows). Ran a 12-run architecture ablation: the GPT-2 recipe cost
  +0.035 validation loss vs RoPE/RMSNorm/SwiGLU.
- **Went past the tutorials, on a laptop for $0:** fitted scaling laws on 4 small runs (5M-27M) that predicted the
  110M cloud model's loss within 3.2%. Wrote int8/int4 quantization from scratch (int8 4x smaller for +0.0002
  loss) and traced naive int8's +0.40 loss to activation outliers in one layer type (3,252x the median); keeping it
  fp32 cut that to +0.008. Implemented DPO with cached reference log-probs to fit a 4 GB GPU: held-out reward
  accuracy 0.663 vs 0.585 for a length heuristic, and measured the length bias it introduced (+33% reply length).
- **Built retrieval-augmented QA from scratch:** a BM25 index over 359k Simple English Wikipedia passages (3 ms per
  query, answer in the top 3 for 73-83% of questions) plus a fine-tuned reader. Measuring each stage showed the
  110M reader was the bottleneck (25% end to end on held-out questions) and exposed a data-mix bug: 7% answer
  tokens. Fixing it nearly doubled reader accuracy.

**Short version (one line):** GPT from scratch (Rust BPE tokenizer, 110M model within 0.6% of GPT-2 on bits/byte for
$6.41), with a scaling law that predicted the cloud run within 3.2%, from-scratch int8/int4 quantization and DPO.

## LinkedIn post

I built a GPT from scratch: tokenizer, model, training loop, evaluation and chat fine-tuning. The cloud GPU bill
for the whole project was about $6.

Everything is my own PyTorch code, with no Hugging Face `transformers` model classes. The tokenizer is a
byte-level BPE with a Rust encoder that matches the Python reference exactly and runs 23.7x faster than it (uncached).

The main run trained a 110M-parameter model (GPT-2 small size) on 2.5B tokens of FineWeb-Edu. It used one A100
for 3.27 hours, at 54% MFU, and cost $5.62. On the same validation text, it came within 0.6% of OpenAI's GPT-2
124M on bits per byte. GPT-2 still wins on HellaSwag, 0.297 vs 0.278.

Fine-tuning on 50k conversations took 6 more minutes. The chat model learned the format; it did not learn to be
right. At 110M parameters it will tell you the Sun is the largest planet.

What I learned:
- Most of the work happens before the GPU. Testing every path on my laptop first caught 9 bugs before they could
  cost GPU time. One was a NaN in fine-tuning: 11.7% of training windows contained no assistant token, so the loss divided by zero.
- Measure, don't assume. My ablations showed the original GPT-2 block is clearly worse than RoPE + RMSNorm +
  SwiGLU at this scale (+0.035 loss, 15x the seed noise). But swapping RoPE for learned positions, or RMSNorm for
  LayerNorm, alone made no measurable difference.
- Make the training run unbreakable: exact resume, checkpoints every 30 minutes, and a dollar cap inside the
  trainer.

Then I ran three experiments on my laptop, for $0:
- Scaling laws: four small models (5M-27M parameters) predicted my 110M cloud model's loss within 3.2%. The
  cloud run was left out of the fit.
- Quantization from scratch: int8 weights make the model 4x smaller for +0.0002 loss. PyTorch's int8 activations
  cost +0.40, and the cause is one layer type with activation outliers 3,252x the median. Keeping those layers in
  fp32 brings it to +0.008.
- DPO: preference tuning worked by its own metric (66% held-out accuracy) and made the model worse to talk to. It
  learned that longer answers win, because they usually do in the preference data.
- Retrieval (RAG): my search found the answer to easy factual questions 73-83% of the time, but the 110M model read
  it out correctly only about a third of the time. Measure each stage, not only the end result.

Models: huggingface.co/prahasH10/gpt2-124m-fineweb and huggingface.co/prahasH10/gpt2-124m-chat
Code: github.com/PrahasHegde/LLM

#MachineLearning #LLM #PyTorch #DeepLearning

## Write-up: three experiments a 4 GB laptop can run

After pretraining a 110M GPT for $6.41, I wanted to answer three questions without spending more money.

**1. Could I have predicted the cloud run?** I trained four models from 5M to 27M parameters with the same
recipe (same data, 22.6 tokens per parameter, learning rate scaled with width), 4.95 GPU-hours on the laptop. Then I
fitted power laws to those four points only. The saturating law `L = E + A N^-alpha`, with N the non-embedding
parameters, predicted 3.418 for the 110M model; it reached 3.313 (+3.2%). A plain power law said 3.143 (-5.1%).
The lesson about the method: the two forms bracket the truth, and the fitted floor E is not trustworthy from four
points. One fit even put the floor above the loss the big model actually reached.

**2. How small can the model get?** I wrote weight quantization from scratch: absmax int8 with one scale per output
channel, and int4 with one scale per 64 or 128 weights, packed two per byte. int8 cut 441 MB to 110 MB for +0.0002
loss; int4 reached 57 MB for +0.05. PyTorch's dynamic int8, which also quantizes activations, was 2x faster but
lost 0.40 nats. Quantizing one layer type at a time found the cause: the input to the MLP down-projection (the
SwiGLU output) has values up to 3,252x its median, so one int8 scale per tensor rounds almost everything to zero.
Keeping those 12 layers in fp32: +0.008 loss, still 1.9x faster. This is the problem LLM.int8() and SmoothQuant
address, reproduced at 110M.

**3. Does preference tuning help a small chat model?** I implemented DPO and cached the frozen reference model's
log-probs, so only one model had to fit in 4 GB. On 16k UltraFeedback pairs, held-out reward accuracy reached
0.663. Picking the longer reply gets 0.585, so the model learned more than length. But its replies got 33% longer,
and the share that ended on their own fell from 57% to 17%. The chosen replies in the data are 20% longer than the
rejected ones, and at 110M parameters length is the easiest thing to copy. The metric went up and the chat got
worse, which is why the demo still uses the SFT model.

All numbers, logs and code: github.com/PrahasHegde/LLM (READ/results/).
