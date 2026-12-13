# Grokfast project protocol
Paper: Lee et al., Grokfast: Accelerated Grokking by Amplifying Slow Gradients (2024), arXiv:2405.20233.
Author source: https://github.com/ironjr/grokfast . Commit recorded in evidence/commit.txt.
Course topics: generalization, optimization, transformers, evaluation.
Question: Is the temporal direction carried by the EMA residual necessary for the reported acceleration, or can a local gradient-magnitude control explain it?
Paper explanation: adding a slowly varying gradient component promotes earlier generalization.
Alternative: much of the benefit is explained by changes to gradient magnitude and its interaction with Adam's adaptive statistics and coupled weight decay; the EMA vector direction is not essential in this setting.
This alternative is a possibility to test, not an asserted flaw or known result.

## Fixed design
Task and model: author's modular multiplication modulo 97, same two-layer Transformer, data split, batch size, Adam optimizer, warmup, lr=.001, betas=(.9,.98).
Conditions: author_baseline (no filter, wd=0); wd_control (no filter, wd=.005); ema (author EMA alpha=.98, lambda=2, wd=.005); norm (same local EMA computation but replace the filtered vector by a rescaling of the CURRENT gradient, matching the hypothetical filtered vector's L2 norm separately for each parameter tensor; wd=.005).
The norm control preserves current-gradient direction. It matches pre-Adam gradient norms, NOT necessarily the final Adam parameter-update norms. Zero raw gradients have no defined direction; sampled exceptions and matching errors are recorded.
Primary mechanistic contrast: ema versus norm. The wd_control comparison separates weight-decay changes from filtering. The authors already examine weight decay in their paper: do not claim this issue was ignored.
Formal seeds: 1,2,3,4,5. Same initialization and train/validation indices across conditions within each seed, and different across seeds; verify stored hashes before interpreting the results.
Budget: 50,000 optimizer updates in every formal run. Do not change model size, pick best seeds, retune conditions using results, or omit failures.
Reproduction: author seed 0 with baseline and EMA, same 50,000-update cap, separate from formal seeds.
Exploratory pilot: unmodified author EMA seed 0 at 3,000 updates first crossed 95% at step900 and ended near90.10%. This pilot motivated the stability diagnostic and is not independent confirmation.

## Predictions and metrics
If the slow-gradient VECTOR direction is needed, EMA should reach sustained high validation accuracy sooner than norm; norm should be closer to wd_control.
If gradient-magnitude/statistics effects suffice, norm should retain much of EMA's acceleration relative to wd_control. An intermediate outcome indicates mixed mechanisms.
A failure of norm does not prove the full paper explanation or a unique mechanism; the intervention changes several optimizer-state consequences of direction, and only one task is tested.
Report author's first >=95% crossing metric and a prespecified sustained threshold: >=95% at 100 consecutive evaluations (roughly1,000 optimizer steps). Record onset AND confirmation steps. Also report 90%/99% threshold sensitivity, full accuracy/loss curves, wall time and variability.
Not reaching a threshold by50,000 is right-censored. Report success counts and censored runs; never encode them as ordinary successes at50,000 or hide them from averages. Means/SD of final metrics can use all seeds; time-to-threshold summaries must explicitly account for censoring.
Existing author result: baseline39,890 steps, EMA910 steps to95% validation accuracy. These are author-reported values, not ours.
No expected direction is required for a successful course project.

## Report and deliverables
Four main-text pages plus references/appendix; claim, load-bearing evidence (Figure2 and AppendixD Table3), precise alternative, prediction table, reproducible protocol, actual results with variability, limitations.
Disclose the pilot, wrapper, norm intervention, PyTorch version, source commit, actual failures and any protocol changes. Include code, all manifests/raw logs/CSV and a GitHub link, plus real group contributions.
Acknowledgment: NSF ACCESS and Jetstream2 at Indiana University.
