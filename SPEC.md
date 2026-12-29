# Project spec (from the project owner; source of truth for scope)

Portfolio project: a GPT-style language model built FROM SCRATCH, developed on the laptop
and trained cheaply on a cloud GPU. Must impress ML engineers: clean code, tested, measured,
cost-aware and well documented.

## Resources
- Laptop: ASUS TUF, RTX 3050 Ti laptop GPU 4 GB, Ryzen 7 6800H, Windows 11 (see CLAUDE.md).
  torch.compile/Triton and NCCL need WSL2.
- Cloud: NVIDIA Brev. Chosen: A100 80GB @ $1.68/h (see CLAUDE.md for alternatives considered).
  HARD CAP for the whole project: $50. Target: under $30. Never exceed a phase budget without asking.
- Billing per hour while an instance runs; storage may also cost credits; if credits run out,
  resources get deleted.

## Cost rules (follow strictly)
1. Cloud GPU time ONLY for training runs already proven on the laptop. Downloading, tokenizing,
   debugging, tests, evaluation, plotting and docs happen on the laptop.
2. Tokenize FineWeb-Edu on the laptop and upload shards to a private HF dataset repo; the
   instance only downloads ready shards.
3. cloud/setup.sh gets a fresh instance training in under 10 minutes. Pinned versions; nothing interactive.
4. Every cloud session: 5-min smoke test -> print measured tokens/s, MFU, estimated hours,
   estimated $ at the GPU price and remaining budget -> wait for the owner's OK -> train -> push
   checkpoints to HF Hub -> tell the owner to STOP/DELETE the instance. Brev docs: no confirmation
   that shutting down from inside the instance stops billing -> print the `brev stop`/`brev delete`
   command instead of relying on auto-stop.
5. train.py: --gpu_price_per_hour, --max_budget_usd, --max_hours; checkpoint every 30 min and on
   SIGTERM; exact resume. A crash must never lose more than 30 minutes of paid time.
6. If Brev offers a cheaper interruptible/spot instance, report the price (exact resume makes it viable).
7. Keep COSTS.md updated: every session, hours, $ spent, remaining budget.

## Goals
- Tier 1 (laptop, $0): ~14M-param model on TinyStories (roneneldan/TinyStories).
- Ablation (laptop, $0): ~10M-param models on TinyStories, same data/budget/seed, ONE change per
  variant (baseline, learned_pos, layernorm, gelu_mlp, gpt2_style, gqa), 2 seeds each. Sized to
  finish in about one night on the 4 GB GPU.
- Tier 2 (cloud, <= $20): GPT-2-small shape (12 layers, 768 dim, 12 heads, 1024 context; ~110M
  params with the 32k vocab) on ~2.5B tokens of FineWeb-Edu (sample-10BT). HellaSwag every ~250M
  tokens. Compare with OpenAI GPT-2 124M under the same evaluation. Only propose training longer
  (up to 5B tokens) if HellaSwag is still clearly rising, with the extra cost stated.
- Tier 3 (cloud, <= $5, or laptop if it fits): SFT the Tier 2 model into a small chat model
  (HuggingFaceTB/smol-smoltalk, subsampled), loss on assistant tokens only.
- Efficiency report in the README: tokens/s, MFU, GPU-hours and total $ per tier.

Write the core yourself. Do NOT use HF transformers model classes or Trainer, tiktoken or
sentencepiece for the core. Allowed: torch, numpy, regex, tqdm, matplotlib, datasets/huggingface_hub
(download/upload), gradio, pytest, wandb (optional), Rust/PyO3 for the fast encoder.

## Code to build
1. Tokenizer: bpe.py (byte-level BPE, GPT-4 regex, byte base vocab, <|endoftext|> <|user|>
   <|assistant|> <|end|>, incremental pair counts + lazy heap, JSON save/load, exact round-trip);
   Rust/PyO3 fast encoder with tests proving identical output + benchmark of both. Vocab 8192 for
   TinyStories, 32768 for FineWeb-Edu (justify). [DONE]
2. model.py: pre-norm decoder-only, SDPA, tied embeddings, scaled residual init; switches
   pos_emb rope|learned, norm rms|layer, mlp swiglu|gelu, n_kv_head (GQA); KV cache;
   temperature/top-k/top-p/greedy; AdamW groups (decay only 2D); num_params; FLOPs/token. [DONE]
3. Data: prepare_data.py (TinyStories / any .txt -> tokenizer.json, train.bin, val.bin, meta.json);
   prepare_fineweb.py --tokens 2.5e9 (sample-10BT, tokenizer on a sample, fast encoder on all
   cores, ~100M-token shards + val shard, resumable, upload to private HF dataset);
   prepare_sft.py (chat template, assistant-only mask, upload). [IN PROGRESS]
4. train.py: presets debug (CPU ~1 min), laptop_small (~14M, fits 4 GB), ablation (~10M),
   gpt2_124m, sft (--init_from local or hf: checkpoint). bf16 autocast (fp16+GradScaler fallback),
   optional torch.compile, grad accumulation to a target batch in tokens (~0.5M for 124M),
   warmup + cosine, grad clipping, fused AdamW. DDP via torchrun. Shard dataloader with exact
   resume. Checkpoints best + last, every 30 min and on SIGTERM; optional HF Hub push; --resume.
   Logs: loss, lr, grad norm, tokens/s, MFU, peak memory, elapsed, estimated $; CSV + optional
   wandb. --max_budget_usd / --max_hours: save and exit cleanly.
5. Evaluation: evaluate.py (full val loss/perplexity; HellaSwag completion-style; same script
   scores OpenAI GPT-2 124M from HF weights loaded into our own model class; fixed-prompt samples
   to a markdown table per checkpoint). Chat eval: ~30 fixed prompts, base vs SFT side by side.
6. Tools: sample.py (--benchmark: KV cache vs none), chat.py (multi-turn CLI), app.py (Gradio:
   base + chat tabs, free CPU HF Space), ablate.py, plot_logs.py (loss curves, ablation overlays,
   HellaSwag vs tokens), cloud/ (setup.sh, run_tier2.sh, run_tier3.sh, COSTS.md template,
   pre-flight checklist: tests pass, 20-step run works, resume tested, Hub push works).
7. Quality: pytest (tokenizer round-trip, fast == reference, save/load, forward shapes per
   variant, causality, KV cache == full recompute, weight tying, overfit one batch, SFT loss mask,
   dataloader resume); GitHub Actions CI on CPU; requirements.txt; .gitignore; MIT LICENSE;
   type hints; docstrings.
8. Docs: README.md (recruiter-facing: pitch, mermaid architecture diagram, demo link at top,
   results table (params, tokens, val loss, HellaSwag vs GPT-2, GPU, hours, MFU, $), loss curves,
   ablation table + plot, chat examples, model card links, what I learned, limitations;
   placeholders for numbers not produced yet; NEVER invent results).
   developer_guide.md (teaching-oriented, interview prep): 1 LLM end to end; 2 BPE worked example
   + why the fast encoder; 3 embeddings, residual stream, tying; 4 attention math, multi-head, GQA,
   FlashAttention; 5 learned vs RoPE; 6 LayerNorm vs RMSNorm, pre vs post-norm; 7 GELU vs SwiGLU,
   2/3 rule; 8 init; 9 cross-entropy, perplexity, HellaSwag scoring; 10 AdamW, decay groups, LR
   schedules, batch size in tokens; 11 memory budgeting with formulas and real numbers (4 GB laptop
   vs cloud GPU); 12 mixed precision, torch.compile, MFU; 13 DDP; 14 scaling laws / Chinchilla,
   6ND, why 124M on 2.5B tokens; 15 SFT: templates, masking, limits; 16 sampling, KV cache
   complexity; 17 fair ablations (seeds, noise); 18 cloud workflow + cost control; 19 debugging
   (NaNs, spikes, OOM, slow dataloader, Windows issues); 20 code tour; 21 30+ interview Q&A; 22 glossary.

## How to work
1. Plan approved (2026-12-29).
2. Build in stages: tokenizer -> model -> data -> training -> evaluation -> SFT -> tools -> docs.
   Run tests after each stage and fix failures before moving on. Commit after each working stage.
   After each stage, give a short explanation of the key code for review.
3. Laptop validation: debug and laptop_small on TinyStories; measure tokens/s and peak VRAM; tune
   batch_size/grad_accum to fit 4 GB with headroom. Then gpt2_124m for 20 steps with a tiny batch
   and test resume, before any cloud spend.
4. Write a step-by-step cloud runbook. Never launch paid instances; the owner does.
5. Order: Tier 1 -> ablations -> FineWeb prep -> Tier 2 -> Tier 3 -> evaluation -> demo. After each
   run, update COSTS.md and the README from the real logs.
6. Finally: HF model cards, Space deployment, 3 resume bullets and a LinkedIn post using only real
   measured numbers and the real total cost.
