# CSCI 567 — Does Grokfast Need the Direction of Slow Gradients?

A reproduction and norm-matched gradient control for [Grokfast: Accelerated Grokking by Amplifying Slow Gradients](https://arxiv.org/abs/2405.20233) (2024).

## Start here

The experiment is available as ordinary, browsable files. **No ZIP extraction is needed to review the code or results.**

| What to inspect | Location |
|---|---|
| Training wrapper and norm control | [experiment/study.py](experiment/study.py) |
| Statistical analysis and audit | [experiment/analyze_study.py](experiment/analyze_study.py) |
| Fixed experimental protocol | [experiment/PROTOCOL.md](experiment/PROTOCOL.md) |
| Five-seed aggregate results | [formal_summary.csv](experiment/analysis/formal_summary.csv) |
| Individual-run results | [per_run_results.csv](experiment/analysis/per_run_results.csv) |
| Audit checks | [audit.json](experiment/analysis/audit.json) |
| Raw metrics, manifests and console logs | [experiment/runs/](experiment/runs/) |
| Environment, hardware and source commit | [experiment/evidence/](experiment/evidence/) |
| Original author code and license | [experiment/author/](experiment/author/) |
| Original run drivers | [formal.sh](experiment/formal.sh), [smoke.sh](experiment/smoke.sh) |
| Archive/file SHA-256 records | [docs/](docs/) |

The [original measured archive](Grokfast_Measured_Study_Final.zip) is retained as a backup. Its extracted relative directory structure is preserved under `experiment/`; original source, logs and numerical results were not edited during extraction. The workflow only unpacks and records checksums; it does not train a model.

## Experiment and results

Author implementation: https://github.com/ironjr/grokfast  
Pinned source commit: `93b2248e351d4bb9e4dda8ac32a6999b8970404b`.

Task: modular multiplication modulo 97; two-layer transformer, 422,784 parameters; Adam; 50,000 optimizer updates. Formal seeds 1–5 use paired initialization and data splits across four conditions.

| Condition | First 95% (updates, mean ± sample SD) | Sustained 95% onset (updates) | Final validation accuracy (%) |
|---|---:|---:|---:|
| Baseline, weight decay 0 | 2/5 reached; 3 censored | 0/5 reached | 88.48 ± 7.46 |
| Weight decay only, 0.005 | 4,872 ± 3,511 | 19,820 ± 8,978 | 100 ± 0 |
| Grokfast EMA | 1,150 ± 275 | 7,348 ± 3,489 | 100 ± 0 |
| Norm-only control | 1,496 ± 253 | 25,786 ± 7,010 | 100 ± 0 |

Sustained means 100 consecutive evaluations at or above 95%; evaluations occur every 10 updates. The onset is confirmed 990 updates later. Unreached thresholds are right censored at 50,000, not counted as successful crossings.

![Measured first and sustained threshold comparison](experiment/analysis/threshold_comparison.png)

[Validation trajectories](experiment/analysis/validation_curves.png) · [Analysis notes](experiment/analysis/README.md)

The norm control retains the current gradient direction while matching each hypothetical EMA-filtered tensor's **pre-Adam data-gradient norm along its own trajectory**. It does not match post-decay gradients or final Adam updates. Magnitude partly mimics early threshold crossing but does not reproduce EMA's sustained advantage. This supports a benefit from the historical-vector intervention within this setting; it does not identify a unique or universal frequency mechanism.

## Reproduction limitation

The paper reports first-95% timings of 39,890 updates for its baseline and 910 for EMA. Our separate seed-0 EMA run crosses at 900; the baseline never crosses by 50,000 and finishes at 87.84%. The published baseline timing and headline speedup were not reproduced. These runs remain in the archive and are excluded from the five-seed summaries.

## Recompute statistics without training

The executed scripts deliberately retain their original absolute project path, `/workspace/grokfast-project`. On a **fresh Linux workspace**, clone the repository and copy the contents of `experiment/` into that path. Do not overwrite an existing experiment directory.

```bash
git clone https://github.com/c0wfee/csci567-grokfast-study.git
cd csci567-grokfast-study
mkdir -p /workspace
test ! -e /workspace/grokfast-project && cp -a experiment /workspace/grokfast-project
```

Using Python 3.9, install the analysis dependencies recorded in [the environment file](experiment/evidence/environment_packages.txt): NumPy 1.24.4 and Matplotlib 3.6.2. Then:

```bash
cd /workspace/grokfast-project
python analyze_study.py
```

This regenerates summaries and plots from saved metrics. It does not rerun training and may replace derived files in `analysis/`. Keep a clean checkout for comparison.

## Run a new training experiment

Use the recorded GPU environment (Python 3.9, PyTorch 2.2.2+cu121; see the full environment record). A new EMA run is:

```bash
cd /workspace/grokfast-project
MPLBACKEND=Agg python study.py --tag fresh_check --mode ema --seed 1 --budget 50000
```

Modes are `author_baseline`, `wd_control`, `ema`, and `norm`. Choose a **new tag** for new runs; existing output folders are protected against overwrite. The original formal/smoke shell drivers preserve their original interpreter path `/workspace/kan-env/bin/python` and are execution records for a clean environment, not commands to rerun on top of the archived outputs. Training requires CUDA; the wrapper refuses to silently run the formal experiment on CPU.

## Report and team

The four-page report is submitted separately through Gradescope with this repository link. Expanding the archive changes file navigation only; measured results and scientific conclusions are unchanged.

Assigned responsibility is 25% each, requiring team confirmation against actual completed work:

- Hannah Mo: paper reading, central claim, evidence critique, references.
- Tianyu Wang: reproduction, execution, environment and version records.
- Zeli Zhu: alternative hypothesis, norm control, seed and split audit.
- Yangrong Lan: statistics, figures, report editing and packaging.

## Attribution

We acknowledge NSF ACCESS and Jetstream2 (Indiana University), allocation CIS262089. Original author code retains its [original license](experiment/author/LICENSE) and attribution. This repository is public.
