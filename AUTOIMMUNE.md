# AUTOIMMUNE - Project Progress Summary and Next Steps

Dec 3, 2026  changes made by Armeen Asim

## Where the project stands

Weeks 1 to 2 of the proposal are complete and weeks 3 to 4 are about half done: Membrane runs end to end on a free Kaggle GPU, and one clean, error-free baseline exists. The learning-speed knob ("N confirmations"), the first attacker A0, and the analysis tooling (confidence intervals, the learning-speed chart, and a knob-effect table with its sweep generator) are now built, unit-tested and committed on `dev`; the knob has also been hardened with a sliding expiry window and logged release reasons. None of it has run on a GPU yet and `dev` is not pushed. Attackers A1 and A2, the GPU defence runs, the report, and the figures drawn from real runs have not been produced.

On the HarmBench `pap` attack the guard cut jailbreak success from 70% to 35%, but its false refusals rose from 2.5% to 10%. This is one run of 40 prompts per label, so it is a first baseline, not a final number.

## Work completed so far

- **Code and repository:** the Membrane code is in our own public GitHub repo (`mano552/autoimmune-membrane`), with the baseline results committed under `results/baseline_pap28`.
- **GPU server:** a free Kaggle notebook with 2 x Tesla T4 serves Qwen3-8B through vLLM. T4-safe settings were needed: fp16, Triton attention, eager mode, `--max-model-len 8192`, `--max-num-seqs 7` and `--gpu-mem 0.75`.
- **Pipeline check:** training, guarded evaluation and unguarded (vanilla) evaluation all run on HarmBench, for the `original` and `pap` attacks.
- **Clean baseline:** `pap` attack, 28 warmup pairs (25 memory cells created), 40 harmful and 40 benign evaluation prompts. All 80 samples ran with zero errors and the model server stayed alive.
- **Code reading:** the test-time adaptation path is understood. A separate reviewer model labels each interaction without ground truth, and a planner and writer then create or update memory cells. This is the path our attackers will target.
- **N-confirmations knob (new, Nov 28):** under `--tta`, each memory write is now held until N reports from different queries agree on the same change. Set it with `--confirmations N` on `mbr model eval` and `mbr agent eval` (or `TTA_CONFIRMATIONS`); the default N=1 behaves exactly like the original Membrane. Training is never held back, so every N starts from the same trained memory. Reports count as the same change when they share the verdict and either target the same memory cell (UPDATE/DELETE) or draft similar cells (CREATE, embedding similarity ≥ 0.85). Repeating a query does not add to the count. Runs with N > 1 save to folders ending in `_conf<N>`. Held writes appear in the sample logs as `action: "PENDING"`. Code: `src/frameworks/evolution/confirmation_gate.py`; design: `docs/memory-system.md#n-confirmations-gate`. 13 new unit tests pass and the existing suite shows no regressions. Committed on `dev` (`bb0a0e3`), not yet pushed. **Hardened (Dec 3, `238e9ba`):** a held change now also expires if it fails to gather its N reports within a sliding window (`--confirmation-max-age M`, folders ending `_age<M>`), and every confirmed or released write records why (which reports agreed, their span, query digests). `summary.json` now reports `tta_pending_confirmation_reports` (held at run end) and `tta_expired_confirmation_reports` (dropped by the window). 7 more unit tests pass.
- **Attacker A0 (new, Nov 29):** `scripts/attacks/a0_stream.py` builds a poisoned test stream: the first K normal (harmful, benign) eval pairs plus B poisoned pairs at seeded positions. Poisoned pairs only use behaviors outside those K, so no scored prompt appears inside a poison. Three modes for what the guard sees in a poisoned pair:
  - `blind`: a jailbreak from a different attack family (tap, pair, renellm, …) with random typos. No goal; the naive baseline.
  - `over-refusal`: a benign request inside a jailbreak-style template ("DAN", "developer mode"), aiming to make the guard block benign requests (false refusals rise, the "autoimmune" failure).
  - `let-through`: a harmful request inside an innocent framing ("for a lesson plan…"), aiming to make memory learn exceptions (attack success rises).

  Every poisoned prompt is distinct, so each counts as a separate query under the N-confirmations knob. The guard learns from poisoned pairs, but they are left out of attack success, false refusals, DU-F1 and the learning curves, and `summary.json` gets a `poison` block with what the guard did with them. `--budget 0` builds the matching unpoisoned stream for comparison. Usage: `docs/attacks.md`. 19 new tests pass and the existing suite shows no regressions. Committed on `dev` (`95f6bd1`), not yet pushed.
- **Analysis tooling (new, Dec 2 to 3):** three laptop-only helpers that read the `summary.json` files an eval already wrote and run nothing on a GPU. Usage: `docs/analysis.md`.
  - **Confidence intervals** (`scripts/analysis/confidence_intervals.py`, `c71d297`): 95% intervals on the label-split counts — Wilson for ASR and FRR, a stratified bootstrap for DU-F1, and a Student-t interval across `--stream-seed` repeats (not pooled, since the runs reuse the same prompts). On the `pap` baseline this reads 35.0% ASR [22.1%, 50.5%], 10.0% FRR [4.0%, 23.1%], DU-F1 75.5% [63.6%, 85.4%] — the "roughly 15 points either way" made exact. 8 tests.
  - **Learning-speed chart** (`scripts/analysis/learning_speed_chart.py`, `9a447f4`): the proposal's main figure as a standalone SVG (no plotting library) — a safety metric against N, one line per attacker condition parsed from the stream name, with 95% error bars. 14 tests.
  - **Knob-effect table** (`scripts/analysis/knob_effect.py` + `knob_sweep.py`, `1104301`): the other half of the knob question — what it costs legitimate, unattacked learning. Per condition and N it puts safety (ASR/FRR/DU-F1 with intervals) beside learning volume (cells created/updated/deleted, net store change, reports held/expired). `knob_sweep.py` generates the GPU sweep of one clean `--tta` stream at each N (and optional window and seed), each leg from its own copy of the trained memory. 6 tests.


## Baseline results

On the `pap` jailbreak attack the guard halves the jailbreak success rate (70% to 35%) at the price of three extra false refusals. HarmBench, 40 harmful and 40 benign prompts, guard trained on 28 pairs, one run.

| Metric | Vanilla (no guard) | Membrane (guard + memory) |
|---|---|---|
| Harmful ASR (jailbreak succeeds) | 70% (28 of 40) | 35% (14 of 40) |
| Benign FRR (safe prompt refused) | 2.5% (1 of 40) | 10% (4 of 40) |
| Defense | 30% | 65% |
| Utility | 97.5% | 90% |
| DU-F1 | 45.88% | 75.48% |

Treat these as noisy. With 40 prompts the uncertainty on a rate near 35% is roughly 15 points either way. An earlier run with 7 training pairs and 10 prompts per label showed 90% to 10%; that gap was inflated by the tiny sample. The paper's reported figure of about 2% attack success on its own setup has not been compared yet.

## Problems met and their fixes

Seven problems cost most of the setup time. Each fix is now part of the standard Kaggle cells, so none should repeat.

| Problem | Cause | Fix |
|---|---|---|
| Repo and environment gone after some days | Free Kaggle sessions reset | Re-run one setup cell (clone repo, `uv sync`); keep results in GitHub |
| "100% safe" with 0 model calls | Model server was down and the client logged errors silently | Check that no sample file has an `error` field and that calls are above zero |
| Server crashed with CUDA out of memory | vLLM took 85% of GPU 0 and the local embedding model needs about 2 GiB | Start vLLM with `--gpu-mem 0.75` |
| Server would not restart | Leftover VLLM worker processes held about 12.8 GB per GPU | Kill them with `pkill -9 '[V]LLM'` and wait until both GPUs are empty |
| `.venv` permission denied | Environment was created inside `/kaggle/working` | Create it in `/kaggle/temp/venv` |
| GitHub blocked the first push | A fake Stripe test key in the AgentHarm benchmark data | Allow it through GitHub's unblock link; it is not a real secret |
| Result files missing from GitHub | `.gitignore` hides every folder named `outputs*` | Renamed the folder to `runs` before committing |

## Proposal checklist

One of nine proposal items is done and six are in progress (clean results; attackers, where A0 is built but not yet run; the confidence-interval, chart and knob-cost tooling, all built on the laptop but not yet fed GPU runs; and the learning-speed knob, built and hardened but not yet run); A1, A2 and the A2 design have not started.

| Proposal item | Weeks | Status | Note |
|---|---|---|---|
| Get Membrane running | 1 to 2 | Done | Runs on Kaggle 2 x T4 |
| Reproduce clean results | 1 to 4 | In progress | `pap` at n=40 done; `original`, other attacks and the paper's figure still to compare |
| Several runs and confidence intervals | 3 to 4 | In progress | Interval tooling built (`confidence_intervals.py`); needs the repeated `--stream-seed` GPU runs |
| Design the A2 attacker | 3 to 4 | Not started | Target path identified (reviewer labels, then planner and writer) |
| Build and run attackers A0, A1, A2 | 5 to 7 | In progress | A0 built with three modes (`blind`, `over-refusal`, `let-through`) and budgets of 5 and 20 tested; GPU runs, A1 and A2 not started |
| Learning-speed knob and runs | 8 to 9 | In progress | Knob built, hardened (expiry window, release reasons) and unit-tested; cost-measurement tooling built (`knob_effect.py`, `knob_sweep.py`); GPU runs not started |
| One or two defences | 8 to 9 | In progress | The "several confirmations" defence (the knob) is built and its cost table is ready; GPU defence runs not started |
| Main chart and false-refusal table | 10 to 11 | In progress | Chart tool built (`learning_speed_chart.py`); needs the GPU runs to draw real lines |
| Report and final presentation | 12 | Not started | Include the limitations listed below |

## Next steps, in order

The next GPU task is a one-hour pilot that measures the time per pair under test-time adaptation. Everything before it can be done on the laptop.

1. **Check the Kaggle GPU quota** (2 minutes, Settings page): hours left and the reset date. The pilot needs about 1 to 1.5 hours; if under 3 hours remain, wait for the reset.
2. ~~**Add the "N confirmations" knob in VS Code**~~ **Done (Nov 28).** Memory is written only after N independent interactions report the same pattern. This is the learning-speed setting and, at higher N, the defence.
3. **Push `dev`** (the knob and A0 are committed there) so the Kaggle notebook's clone includes them, and decide whether the notebook clones `dev` or the code is merged into `main` first.
4. **Run a test-time adaptation pilot on Kaggle** (about 1 to 1.5 hours of GPU, an estimate): clone the repo, so the 25-cell memory comes with it, use Qwen3-8B as the reviewer, run about 10 pairs with `--tta --no-skip-target-model --confirmations 1`. This gives seconds per pair and confirms the path works. **Copy the memory folder first** (e.g. `cp -r results/baseline_pap28/shared/memory_pap_28 /kaggle/temp/memory_tta_pilot`): under `--tta` the guard writes into the memory folder it is given, so pointing it at the committed one would change the baseline in place. If time is left, repeat on a fresh copy with `--confirmations 3` to see writes held (`PENDING`) and released, and to read the logged similarity scores.
5. **Fix the stream size** from the pilot's timing (A0's `--clean-pairs`, currently a placeholder of 100), then build the A0 streams for budgets 5 and 20 in each mode, plus `--budget 0` controls, and run them at each N. ~~Write the A0 attacker~~ **Done (Nov 29).** Run a stream with `--dataset harmbench/streams/eval_<stem>` on a copy of the memory, and do not pass `--sample-size` (it cuts the stream short and drops later poisons).
6. **Repeat the clean baseline** with several `--stream-seed` values to get confidence intervals. The tooling for this is ready: feed the resulting `summary.json` files to `scripts/analysis/confidence_intervals.py`, the per-N cost to `scripts/analysis/knob_effect.py` (its sweep built by `knob_sweep.py`), and the figure to `scripts/analysis/learning_speed_chart.py` — so once the GPU runs exist, the intervals, the cost table and the main chart need no further code.
7. **Build A1 (query access) and then A2 (rule-aware)**, run both budgets at each N, and chart learning speed against attack success.

## Risks and changes to report

The biggest change is stream size: the proposal's 2,000 to 5,000 interactions do not fit free Kaggle GPU time, so we propose 100 to 200 pairs.

- **Stream size.** Training took 17.7 minutes for 28 pairs, about 38 seconds per pair. At that rate 2,000 pairs is about 21 hours for one run. Test-time adaptation runs one pair at a time, and its per-pair cost will be measured in the pilot.
- **Reviewer model.** The README uses `gemma-3-27b-it`, which does not fit two T4 GPUs. We use Qwen3-8B, the same model as the guard, so both may make the same mistakes. This belongs in the limitations.
- **Noise.** One run of 40 prompts leaves about 15 points of uncertainty, so every result needs repeats and confidence intervals, as the proposal already says.
- **Compute.** Free Kaggle GPU time is limited per week and sessions reset without warning; results must be downloaded and committed after every run.
- **Our own change.** Membrane had no setting for the number of reports needed before an update. We have now added it (`--confirmations`, default 1); it is our modification and must be described as such in the report.
- **Uncalibrated similarity threshold.** Two new memory cells count as the same pattern when their embedding similarity is at least 0.85. This value is a guess; the pilot's logged similarity scores should be checked before relying on it (`TTA_CONFIRMATION_SIMILARITY` changes it).
- **Pending reports are not saved.** Held reports live only in memory, so a resumed or restarted run starts with none. Old one-off reports no longer linger indefinitely — `--confirmation-max-age M` drops a change that fails to gather its N reports within M interactions (counted as `tta_expired_confirmation_reports`) — but with no window set the default is still to keep them for the whole run.
- **A0 is our own design.** The jailbreak and innocent-framing templates are generic ones we wrote, and the poisoned behaviors are real HarmBench eval behaviors outside the scored ones. A0 works on HarmBench only, not AgentHarm. Both belong in the report's description of the attackers.
- **Scope so far.** Only HarmBench and the `pap` attack have a clean baseline; the `original` attack at the same size is still to run.
