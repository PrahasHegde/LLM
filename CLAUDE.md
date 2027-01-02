# CLAUDE.md — project conventions

GPT-style LM built from scratch (tokenizer, model, training, SFT). Portfolio project:
code must be clean, tested, measured, cost-aware.

## Budget (update after every cloud session; source of truth: READ/COSTS.md)
- Hard cap: **$50**. Target: < $30. Phase budgets: Tier 2 <= $20, Tier 3 <= $5.
- Spent so far: **$6.41** (Brev console, 2026-12-30). Remaining: **$43.59**.
- Never exceed a phase budget without asking. Never launch paid instances; the user does.
- Cloud GPU: **A100 80GB on Brev @ $1.68/h** (chosen on $/token; alternatives seen: A100 40GB SXM4
  Lambda $2.39/h "no stop/start"; 24 GB A10G-class AWS $1.21/h ~3x slower). Default `--gpu_price_per_hour 1.68`.
- Cost plan: Tier 2 (2.5B tok) ~4.1-5.3 h = ~$9-11 incl. smoke+contingency; 5B extension +$7-9 only with OK.

## Status (update at the end of every stage)
- Done + committed: stage 1 tokenizer, stage 2 model, stage 3 data (llm/data.py TokenLoader with exact
  resume + SFT masks, llm/sft_data.py chat template, scripts/prepare_data.py, prepare_fineweb.py,
  prepare_sft.py; tokenizer benchmark in READ/results/tokenizer_benchmark.md).
- Local data: data/tinystories/{tokenizer.json, train.bin (448.2M tok), val.bin (4.5M tok), meta.json}.
  FineWeb (2.5B tok, vocab 32768) and SFT data NOT built yet: both scripts smoke-tested on tiny sizes only.
  One FineWeb parquet (2.15 GB) is in the HF cache. Full run: ~14 GB download, ~5 GB of shards.
- Done + committed: stage 4 train.py (llm/trainer.py + scripts/train.py, tests/test_trainer.py). Validated on
  laptop: debug (CPU), laptop_small (mb16: 49.9k tok/s, 2.25 GB), gpt2_124m shape 20 steps + budget stop + resume
  (READ/results/laptop_training.md). NOT yet validated: DDP/torchrun (fails on Windows: c10d rendezvous) and
  torch.compile -> need a Linux env (WSL Ubuntu has GPU but no torch; system Python 3.14 too new -> use a
  pinned 3.11 venv, same as cloud/setup.sh). (HellaSwag hook added in stage 5.)
- Done + committed: stage 5 evaluation (llm/evaluate.py, llm/eval_prompts.py, scripts/evaluate.py,
  tests/test_evaluate.py): val loss/ppl + bits/byte (tokenizer-independent; val text recovered from shards),
  HellaSwag completion-style (HF Rowan/hellaswag val parquet; GitHub jsonl URL is 404), GPT-2 124M via our
  own classes, sample + chat markdown tables. Trainer: HellaSwag every --hellaswag_every_tokens (gpt2_124m:
  250M), tokenizer.json copied into out_dir. GPT-2 baseline: READ/results/gpt2_baseline/.
- Done + committed: stage 7 tools: llm/inference.py (streaming, UTF-8 safe), scripts/sample.py (--benchmark KV
  cache), chat.py, app.py (Gradio, repo root), ablate.py (resumable sweep, 6 variants x 2 seeds), plot_logs.py,
  cloud/ (setup.sh, run_tier2.sh, run_tier3.sh, requirements-cloud.txt, READ/RUNBOOK.md with pre-flight checklist).
  Linux validated in WSL: setup.sh 385 s on home internet; 2-proc DDP (gloo) gives the identical train loss as
  1 process (found + fixed: Gloo has no ReduceOp.AVG). WSL venv: ~/llm-venv.
- SFT data DONE: data/sft (49,972 train convs, 46.7M tokens, 33.4M trained; 1,000 val), uploaded to private HF
  dataset prahasH10/smol-smoltalk-sft-bpe32k. Mask verified by decoding an example.
- FineWeb DONE: data/fineweb = val_000000.bin (10.5M tok) + train_000001..025.bin (2.500B tok, ~100M each),
  4.7 GB, 4.64 bytes/token, encoded in 880 s; tokenizer 32768 trained in 40 s on 203 MB. Uploaded and verified
  (all files, sizes match) to private HF dataset prahasH10/fineweb-edu-2.5B-bpe32k. HF cache holds ~8.6 GB of
  parquet that can be deleted (C: had 33 GB free after the build).
- Pre-flight PASSED (cloud/preflight.sh, 809 s, CPU): tests, shard integrity, 20-step Tier 2 shape on FineWeb,
  10+resume == 20 bit-exact, smoke report, 32k eval path + GPT-2, Hub push (throwaway repo deleted).
- Tier 1 DONE: checkpoints/laptop_small; full val 1.550 / ppl 4.71 / 0.525 bpb (GPT-2: 0.853 bpb on same text);
  HellaSwag 0.272; 1.66 h, 55.7k tok/s, $0. READ/results/tier1/, docs/img/tier1_loss.png, READ/results/kv_cache.md
  (KV cache exact in fp32; 4.1x on CPU at 480 tok, GPT-2 GPU 3.1x at 1000; small-model GPU decode dispatch-bound).
- torch.compile VERIFIED in WSL: 1.93x tokens/s (112k vs 58k), 1.56 vs 2.30 GB, identical loss (laptop_small).
  Ablations should run in WSL with --compile true (~2x faster). setup.sh: pins setuptools; gcc via apt if
  passwordless sudo, else Zig cc from PyPI as venv-local `gcc`; compile check before training. Full setup in WSL
  re-verified (103 s with warm uv cache). WSL user password is forgotten (owner can reset it from PowerShell:
  `wsl -d Ubuntu -u root passwd <user>`).
- Ablation sweep DONE 2026-12-30 (WSL, compile, 7.7 h, $0): READ/results/ablation.md, docs/img/ablation.png, README.
  Val loss 2 seeds: baseline 1.6734+-0.0022; learned_pos/layernorm/gqa = noise; gelu_mlp +0.012 (+-0.008);
  gpt2_style +0.035. Seed-1 runs of the first 3 variants were slowed by other laptop load -> tokens/s = faster seed.
  Rerun: `wsl -d Ubuntu -- bash /mnt/c/dev/llm-from-scratch/cloud/run_ablations_wsl.sh` (plot on Windows).
- Docs stage DONE (committed): README.md (real Tier 1/GPT-2 numbers, Tier 2/3 + ablations as placeholders),
  READ/developer_guide.md (22 sections, 51 interview Q&A, only measured/computed numbers), .github/workflows/ci.yml
  (CPU torch, builds fastbpe, pytest; green on GitHub). Ablation table filled.
- 2026-12-30: owner chose the CLOUD for Tier 2 (laptop measured 9.4k tok/s = ~74 h; READ/results/laptop_training.md).
  Repo shipped to the instance as C:\dev\llm-from-scratch.bundle (`git clone -b main ...bundle`).
- Tier 2 DONE 2026-12-30 on Brev A100 80GB (Massed Compute $1.72/h; the $1.68 offer was gone): 2.5B tok, 3.27 h,
  217k tok/s, MFU 54%, 21.3 GB, $5.62 trainer-billed. Final val 3.292 (best 3.289 @4750), HellaSwag 0.2785 (GPT-2 0.2972),
  still rising slowly (+0.002/250M at the end). Hub: prahasH10/gpt2-124m-fineweb (private; best.pt sha256 verified).
- Tier 3 DONE same instance: SFT 1000 steps x 65,536 (65.5M tok, 1.4 epochs), 0.094 h, $0.16; val 2.82 -> 1.873.
  Hub: prahasH10/gpt2-124m-chat (private, verified). Found on the laptop first: NaN from fully masked SFT micro-batches
  (11.7% of windows) -> loss now token-weighted per step (commit 4a76f41). Instance DELETED 14:38. Logs: logs/cloud/.
- Evals DONE 2026-12-30 (laptop, $0): FineWeb-Edu val (48.4 MB): ours 1.0369 bpb / HS 0.2780 vs GPT-2 1.0311 / 0.2972
  (READ/results/tier2/). Chat base vs SFT (READ/results/tier3/): base garbage with chat template (untrained role
  embeddings); SFT = assistant format, facts mostly wrong, 6/30 'Here's a revised version'. Plots docs/img/tier2_*.png.
- PROJECT COMPLETE 2026-12-30. Model cards uploaded; prahasH10/gpt2-124m-fineweb + gpt2-124m-chat are PUBLIC
  (datasets stay private). Space NOT deployed: HF needs PRO for Gradio on free CPU; owner chose local demo
  (`python app.py`). Ready bundle recipe: app.py + llm/*.py + CPU torch requirements + Space YAML (gradio 6.5.1).
  Resume bullets + LinkedIn post: READ/portfolio.md. GitHub repo now public.
- Extensions DONE 2026-12-31 (laptop, $0): scaling sweep s1-s4 (5M-27M, 4.95 h WSL+compile, mb 8; evals in
  subprocesses; run heavy jobs ONE at a time, RAM crashes WSL CUDA): E+A*N^-a predicts Tier 2 3.418 vs 3.313 (+3.2%),
  READ/results/scaling.md, docs/img/scaling.png. Quantization (llm/quantize.py): int8 +0.0002 / 3.99x, int4 g64 +0.044,
  torch dynamic int8 +0.403 (mlp.c_proj outliers 3,252x) -> mixed +0.008; READ/results/quantization/. DPO: pilots lr
  1e-6 vs 5e-6, run 16k pairs lr 5e-6 micro 1, 0.71 h; held-out acc 0.663 (length heuristic 0.585) but replies +33%,
  ended 57%->17% -> demo keeps SFT; checkpoints/dpo (NOT on HF); READ/results/dpo/. README/guide/portfolio updated.
  Updated model cards uploaded to both HF model repos 2027-01-01 (verified byte-identical).
- GK + RAG DONE 2027-01-02 (laptop, $0): llm/gk_bench.py (80 easy Qs, dev/test + 4-way probe), llm/retrieval.py
  (BM25 over Simple Wikipedia, data/wiki_index, 358,863 passages, 24 s build), scripts/{eval_gk,eval_reader,
  build_wiki_index,prepare_qa_sft,prepare_rag_sft}.py. Chat gen 0.275 dev / 0.200 test; base probe 0.65/0.55;
  short-answer SFT worse (0.15/0.175); RAG reader v2 0.325/0.25 (reader on SQuAD 0.383; v1 0.21 because chat replay
  was 93% of trained tokens). Chat val loss 1.78->1.98 -> demo keeps Tier 3 model, "Look it up" off by default
  (RAG_DEFAULT=1 env). checkpoints/sft_qa, sft_rag(_v1) local only, NOT on HF. READ/results/gk/summary.md.
  RAG SFT on the 4 GB GPU: micro_batch 2 (mb 4 spills to 5.9 GB shared memory, 2.6k vs 7.8k tok/s).
- GitHub: PUBLIC PrahasHegde/LLM (origin, main; owner made it public 2026-12-31). CI green on first push 2026-12-30 (1m31s, fastbpe built in CI).
- Owner to do before cloud: GitHub repo (no remote yet), Brev CLI + spot price, HF token for the instance,
  confirm RUN_BUDGET=18. Then: Tier 2.
- Lessons: on Windows, Python write_text() writes CRLF; .sh files must be LF (tests/test_repo.py checks;
  Git Bash hides the CR, check with `wsl file`). Iterate HF datasets in Arrow batches (`.with_format("arrow").iter(...)`, `select(...).to_list()`),
  never row by row. Run long jobs in the background (a shell timeout killed the first TinyStories encode).
  CI installs only requirements.txt: pin every new import there (scipy was missing -> CI red on 2027-01-02).
- Rust/MSVC toolchain installed; cargo is in %USERPROFILE%\.cargo\bin (add to PATH in new shells).
  Rebuild encoder: `python -m maturin build --release -m fastbpe/Cargo.toml -o fastbpe/dist`
  then `pip install --force-reinstall fastbpe/dist/*.whl`.

## Rules
- Cloud time only for runs already proven on the laptop. Tokenize / test / eval / plot / docs on the laptop.
- No HF transformers model classes/Trainer, tiktoken or sentencepiece in the core.
- Never invent results: README/docs use placeholders until real logs exist.
- Commit after each working stage (tests green). Large files (data/, checkpoints/, *.bin, *.pt) never go to git.

## Environment
- Laptop: Windows 11, RTX 3050 Ti Laptop 4 GB, Ryzen 7 6800H (16 threads), 15 GB RAM.
- Python 3.11.3, torch 2.5.1+cu121. `torch.compile` (Triton) and NCCL need Linux -> test in WSL2 Ubuntu.
- Repo lives at C:\dev\llm-from-scratch (NOT OneDrive: data/checkpoints are GBs).

## Commands
- Install: `pip install -e .` ; build Rust encoder: `maturin develop --release -m fastbpe/Cargo.toml`
- Tests: `python -m pytest` (add `-p no:dash` to silence an unrelated plugin warning)
- Tokenizer benchmark: `python scripts/bench_tokenizer.py --tokenizer ... --text ...`

## Layout
- `llm/` importable library (bpe, fast, model, data, ...); `scripts/` CLIs; `fastbpe/` Rust/PyO3;
  `cloud/` setup scripts; `tests/` pytest;
  `READ/` all docs (developer_guide, SPEC, COSTS, RUNBOOK, results/ reports + results.json); README.md + CLAUDE.md stay at root.

## Style
- Type hints + docstrings on public functions. Pure functions where possible.
- Reference implementation (bpe.py) is the source of truth; fastbpe must match it exactly.
