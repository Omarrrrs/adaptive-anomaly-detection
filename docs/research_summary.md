# Synthetic flight-telemetry feasibility study

## Abstract
Adaptation may help anomaly detectors tolerate changes in normal data, but it can also mask emerging faults. A controlled synthetic experiment compared three static detectors and two causal offset-adaptation variants of Isolation Forest. The results suggest a trade-off in this simulation: fewer alarm episodes under drift alone, but lower fault-state recall when drift and faults coexist.

## Experimental design
Six correlated channels were generated at 1 Hz for 480 observations per flight. Disjoint sets of 12 training, 6 calibration and 20 test-flight templates were generated with different random seeds. Four paired operating scenarios were examined: stable, drift, fault, and drift plus fault. Drift and fault perturbations were gradual additive changes beginning at samples 120 and 280, respectively. Each detector was evaluated with three model seeds. Scaling and fitting used training data only; calibration set thresholds at the 99th percentile. Adaptation adjusted the input offset after scoring successive 30-sample blocks. Gated adaptation used only samples at or below the alarm threshold.

## Evaluation
Average precision is reported for fault-containing flights, together with fault-state recall, alarm-episode starts per healthy hour, detection delay capped at the remaining horizon for misses, recovery and batch runtime. The 1,200 seed–flight–scenario–model results are not independent observations. Seed averages were calculated within flight before computing paired differences, percentile bootstrap intervals (2,000 resamples of the 20 independent synthetic templates) and paired standardized effect sizes.

## Findings
The four prespecified contrasts are in the results directory.

| Contrast | Mean difference | 95% paired bootstrap interval |
|---|---:|---:|
| Static IF, drift minus stable, alarms/healthy hour | +112.0 | +94.63 to +127.50 |
| Ungated IF minus static IF, drift, alarms/healthy hour | -26.5 | -48.38 to -4.25 |
| Ungated IF minus static IF, drift+fault, recall | -0.6432 | -0.6961 to -0.5899 |
| Gated IF minus ungated IF, drift+fault, recall | +0.1529 | +0.1082 to +0.2008 |

Gating improved recall relative to unrestricted adaptation but did not recover static performance. Ungated adaptation increased the mean false-alarm episode rate under stable conditions. All five detectors raised at least one alarm during the fault state in these scenarios; recall measures the proportion of fault-state samples flagged, not the proportion of flights detected. High false-alarm rates mean that early alarms alone do not establish reliable fault detection.

## Limitations and next steps
This is a synthetic reference study, not a physically validated simulator or an attack-detection benchmark. The six-dimensional signals and perturbation vectors are arbitrary; the fault label begins before the full fault develops; episode counts omit alarm duration; the recovery proxy can precede completion of drift; runtime is machine-dependent. Negative selection uses a finite random detector bank with limited coverage. Bootstrap intervals describe variability across the generated templates, not real-flight uncertainty. Independent reproduction is pending. The next stage is a preregistered evaluation on verified ALFA flight data with session-level splits, causal synchronization and a justified definition of benign drift.
