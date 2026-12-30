# Resume bullets and LinkedIn post

Every number below is from the project's logs (see [results/](results/) and [COSTS.md](COSTS.md)).

## Resume bullets

- **Built a GPT-style language model from scratch in PyTorch:** a byte-level BPE tokenizer with a Rust/PyO3
  encoder (23.7x faster than the uncached Python reference, identical output), a configurable transformer (RoPE, RMSNorm,
  SwiGLU, GQA, KV cache), the training loop, the evaluation and chat fine-tuning. No Hugging Face `transformers`
  model code; 121 tests and CI.
- **Pretrained a 110M-parameter model on 2.5B FineWeb-Edu tokens** on one A100 in 3.27 h, at 54% MFU, for $5.62.
  It came within 0.6% of OpenAI GPT-2 124M on bits per byte (1.037 vs 1.031) under the same evaluation code, then
  was fine-tuned into a chat model in 6 minutes. Total cloud spend: ~$6.36 of a $50 budget.
- **Engineered for cost and reliability:** bit-exact resume, in-trainer dollar caps, 30-minute checkpoints to the
  Hugging Face Hub, and laptop testing that caught 9 bugs before they could cost GPU time. One was a NaN in SFT from
  fully masked batches (11.7% of training windows). Ran a 12-run architecture ablation: the GPT-2 recipe cost
  +0.035 validation loss vs RoPE/RMSNorm/SwiGLU.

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

Models: huggingface.co/prahasH10/gpt2-124m-fineweb and huggingface.co/prahasH10/gpt2-124m-chat

#MachineLearning #LLM #PyTorch #DeepLearning
