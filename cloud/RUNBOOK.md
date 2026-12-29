# Cloud runbook

Hard cap **$50** for the whole project (target < $30). Phase budgets: Tier 2 <= $20, Tier 3 <= $5.
GPU: **A100 80GB on Brev @ $1.68/h**. Billing runs per hour while the instance exists in a running
state; a stopped instance may still bill storage. **Only the owner launches, stops and deletes instances.**
Everything that does not need the GPU (tokenizing, tests, evaluation, plots, docs) happens on the laptop.

## 1. Pre-flight checklist (laptop, $0)

Tick every box before launching anything.

- [ ] `python -m pytest -p no:dash` is green.
- [ ] 20-step run of the Tier 2 shape works on the laptop:
      `python scripts/train.py --preset gpt2_124m --data_dir data/fineweb --max_tokens 0 --max_steps 20 --micro_batch_size 2 --total_batch_tokens 4096 --warmup_steps 5 --eval_interval 10 --eval_iters 4 --out_dir checkpoints/preflight`
- [ ] Resume works: rerun the command above with `--max_steps 10` first, then
      `python scripts/train.py --resume --out_dir checkpoints/preflight --max_steps 20`.
- [ ] Hub push works (private repo, small run):
      `python scripts/train.py --preset debug --hub_repo <hf-user>/llm-preflight --out_dir checkpoints/hubtest`
      and the files appear at `https://huggingface.co/<hf-user>/llm-preflight` (delete the repo afterwards).
- [ ] Linux path validated (WSL2 Ubuntu): `cloud/setup.sh` installs cleanly, `torch.compile` runs, and
      2-process DDP (`torchrun --nproc_per_node 2 ... --device cpu`) runs. See section 8.
- [ ] Data shards are on the Hub (section 2) and `data/fineweb/meta.json` says vocab 32768.
- [ ] The repo is reachable from the instance (push to a private GitHub repo, or copy it with `scp`).
- [ ] COSTS.md is up to date and the remaining budget is known.
- [ ] In the Brev console: check whether an interruptible/spot A100 is offered and at what price
      (exact resume makes it viable; record the price in COSTS.md either way).

## 2. Prepare and upload data (laptop, $0)

```bash
python scripts/prepare_fineweb.py --tokens 2.5e9 --out data/fineweb --hub_repo <hf-user>/fineweb-edu-2.5B-bpe32k
python scripts/prepare_sft.py --tokenizer data/fineweb/tokenizer.json --out data/sft \
    --n_train 50000 --hub_repo <hf-user>/smol-smoltalk-sft-bpe32k
```
Both are resumable. FineWeb needs ~14 GB of downloads and writes ~5 GB of shards.

## 3. Launch (owner)

In the Brev console: A100 80GB, smallest disk that fits (data ~5 GB + checkpoints ~2 GB + env ~8 GB:
50 GB is plenty). Note the start time and the instance name.

## 4. Set up (instance, target < 10 minutes)

```bash
git clone <repo-url> llm-from-scratch && cd llm-from-scratch   # or scp the repo
export HF_TOKEN=hf_...   # token with read access to the dataset and write access to the model repo
DATA_REPO=<hf-user>/fineweb-edu-2.5B-bpe32k bash cloud/setup.sh
```
setup.sh prints elapsed seconds per step and ends with the fast tests.

## 5. Smoke test -> OK -> train (instance)

```bash
tmux new -s train        # an SSH drop must not kill a paid run (reattach: tmux attach -t train)
HUB_MODEL_REPO=<hf-user>/gpt2-124m-fineweb INSTANCE=<instance-name> \
BUDGET_REMAINING=<from COSTS.md> RUN_BUDGET=18 bash cloud/run_tier2.sh
```
The 5-minute smoke test prints tokens/s, MFU, step time, peak memory, projected hours and $, and the
budget left after the run. **Decide using that report.** Expected from the plan: ~4.1-5.3 h, ~$7-9.
Type `YES` to start. If the smoke test runs out of memory: `EXTRA="--micro_batch_size 16"`.
If memory is far below 80 GB, `--micro_batch_size 64` may be faster: rerun the smoke test to compare.

During the run: `last.pt` is written every 30 minutes and pushed to the Hub with `best.pt`, `log.csv`,
`config.json` and `tokenizer.json`; HellaSwag runs every 250M tokens. `--max_budget_usd` stops the run
cleanly (checkpoint saved) before the cap. Watch with `tail -f checkpoints/gpt2_124m/log.csv`.

## 6. Stop billing (owner) - immediately after the run

The scripts print this on every exit. Brev's docs do not confirm that shutting down from inside the
instance stops billing, so always use the CLI or console:

```bash
brev stop <instance-name>     # keeps the disk (storage may still bill)
brev delete <instance-name>   # removes everything; checkpoints are safe on the Hub
```
Verify in the console that the instance is stopped/deleted. Then add a row to COSTS.md (template below)
using the console's start/stop times, not the script's estimate.

## 7. If something goes wrong

| Problem | Action |
|---|---|
| Instance preempted / crashed | Launch again, run setup.sh, then `run_tier2.sh` again: it finds no local checkpoint on a new disk, so first download the last one: `python -c "from huggingface_hub import hf_hub_download as d; import shutil, os; os.makedirs('checkpoints/gpt2_124m', exist_ok=True); [shutil.copy(d('<hf-user>/gpt2-124m-fineweb', f), 'checkpoints/gpt2_124m/' + f) for f in ('last.pt', 'log.csv')]"`, then `run_tier2.sh` resumes exactly. At most 30 min of training is lost. |
| Budget cap reached early | The run stopped cleanly. Decide on the laptop whether to continue; resume with a new `RUN_BUDGET`. |
| Loss NaN / spike | The trainer raises on a non-finite loss. Stop the instance, debug on the laptop. |
| OOM | `EXTRA="--micro_batch_size 16"` (grad accumulation keeps the 0.5M-token batch). |
| SSH dropped | `tmux attach -t train`. |

## 8. Linux validation in WSL2 (laptop, $0)

```bash
wsl -d Ubuntu
cd /mnt/c/dev/llm-from-scratch
VENV=$HOME/llm-venv DATA=none bash cloud/setup.sh
source ~/llm-venv/bin/activate
torchrun --standalone --nproc_per_node 2 scripts/train.py --preset debug --max_steps 20 --out_dir /tmp/ddp
python scripts/train.py --preset laptop_small --compile true --max_steps 30 --eval_interval 1000 \
    --sample_tokens 0 --out_dir /tmp/compile
```

## 9. After the run (laptop, $0)

```bash
python scripts/evaluate.py --model gpt2 --model hf:<hf-user>/gpt2-124m-fineweb/best.pt \
    --data_dir data/fineweb --tasks val,hellaswag,samples --prompts web --out_dir docs/results/tier2
python scripts/plot_logs.py loss <dir with log.csv> --out docs/img/tier2_loss.png
python scripts/plot_logs.py hellaswag <dir with log.csv> --out docs/img/tier2_hellaswag.png
```
Only propose training to 5B tokens if HellaSwag is still clearly rising, with the extra cost stated.

## COSTS.md row template

```
| YYYY-MM-DD | Tier 2 (smoke + run) | Brev A100 80GB | <console hours> | <$> | <cumulative $> | <remaining $> | tokens/s, MFU, notes |
```
