# CLAUDE.md — project conventions

GPT-style LM built from scratch (tokenizer, model, training, SFT). Portfolio project:
code must be clean, tested, measured, cost-aware.

## Budget (update after every cloud session; source of truth: COSTS.md)
- Hard cap: **$50**. Target: < $30. Phase budgets: Tier 2 <= $20, Tier 3 <= $5.
- Spent so far: **$0.00**. Remaining: **$50.00**.
- Never exceed a phase budget without asking. Never launch paid instances; the user does.
- Cloud GPU: **A100 80GB on Brev @ $1.68/h** (chosen on $/token; alternatives seen: A100 40GB SXM4
  Lambda $2.39/h "no stop/start"; 24 GB A10G-class AWS $1.21/h ~3x slower). Default `--gpu_price_per_hour 1.68`.
- Cost plan: Tier 2 (2.5B tok) ~4.1-5.3 h = ~$9-11 incl. smoke+contingency; 5B extension +$7-9 only with OK.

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
  `cloud/` setup + runbook; `tests/` pytest.

## Style
- Type hints + docstrings on public functions. Pure functions where possible.
- Reference implementation (bpe.py) is the source of truth; fastbpe must match it exactly.
