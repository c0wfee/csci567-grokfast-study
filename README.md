# CSCI 567 — Grokfast mechanism study


Reproduction and a norm-matched gradient control for [Grokfast: Accelerated Grokking by Amplifying Slow Gradients](https://arxiv.org/abs/2405.20233) (2024).


## Experiment


Author implementation: https://github.com/ironjr/grokfast, pinned commit `93b2248e351d4bb9e4dda8ac32a6999b8970404b`.
Modular multiplication modulo 97; author two-layer transformer (422,784 parameters); Adam; 50,000 updates. Formal seeds: 1–5, paired initialization and data splits across four conditions.


| Condition | First 95% validation accuracy (updates, mean ± sample SD) | Sustained 95% onset | Final accuracy (%) |
|---|---:|---:|---:|
| Baseline, weight decay 0 | 2/5 reached; 3 censored | 0/5 reached | 88.48 ± 7.46 |
| Weight decay only, 0.005 | 4,872 ± 3,511 | 19,820 ± 8,978 | 100 ± 0 |
| Grokfast EMA | 1,150 ± 275 | 7,348 ± 3,489 | 100 ± 0 |
| Norm-only control | 1,496 ± 253 | 25,786 ± 7,010 | 100 ± 0 |


Sustained means 100 consecutive evaluations at or above 95%, with evaluations every 10 updates. Onset is confirmed 990 updates later. Unreached thresholds are right censored at 50,000; they are not successful crossings.


The norm control preserves each current gradient tensor's direction and matches the hypothetical EMA-filtered tensor's pre-Adam data-gradient norm along the control's own trajectory. It does not match Adam updates or post-decay gradients.


Magnitude alone approximates early threshold crossing but does not reproduce EMA's sustained advantage. This supports a benefit from the historical-vector intervention in this setting, not a unique or universal frequency mechanism.


## Reproduction limitation


The paper reports seed-0 first crossings of 39,890 updates (baseline) and 910 (EMA). Our separate seed-0 EMA crossed at 900; the baseline never crossed by 50,000 and finished at 87.84%. The published baseline timing was not reproduced.


## Measured artifact status


The completed archive [Grokfast_Measured_Study_Final.zip](Grokfast_Measured_Study_Final.zip) (9,339,548 bytes; GitHub displays 8.91 MB) is committed in this repository. Download and extract it to access the executed code, raw data, and audit records.


Archive contents include executed `study.py`, `analyze_study.py`, protocol, run drivers, original author source and license, raw CSVs and logs, manifests, environment records, and analysis outputs. All 22 full runs returned code 0; each has 5,000 evaluations. Failed or exploratory attempts are retained separately.


The original scripts use `/workspace/grokfast-project` and Python environment `/workspace/kan-env`. After extracting the archive there, a fresh EMA run can use:


```bash
MPLBACKEND=Agg /workspace/kan-env/bin/python study.py --tag fresh_check --mode ema --seed 1 --budget 50000
```


Use a new tag for each new run and preserve recorded run folders. `analyze_study.py` regenerates summaries from recorded formal and reproduction runs. The original formal driver expects clean output directories. See the archived environment record for exact dependencies (Python 3.9, PyTorch 2.2.2+cu121).


## Team responsibility allocation


Each member is assigned 25% responsibility; this allocation requires team confirmation and is not a verified account of individual completed work.


- Hannah Mo: paper reading, central claim, evidence critique, references.
- Tianyu Wang: reproduction, experiment execution, environment and version records.
- Zeli Zhu: alternative hypothesis, norm control, seed and split audit.
- Yangrong Lan: statistics, figures, report editing, packaging.


## Acknowledgment and access


We acknowledge NSF ACCESS and Jetstream2 (Indiana University), allocation CIS262089. This repository is private; course staff need access before submission. Original author code retains its original license and attribution.

