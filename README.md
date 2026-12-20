# Adaptive Anomaly Detection Under Behavioural Drift

A reproducible synthetic flight-telemetry feasibility study comparing static, adaptive and bio-inspired anomaly detectors.

**Status:** Reference implementation for learning and independent reproduction; independent reproduction and real-data validation are pending. This is not a publication or evidence of operational UAV or cybersecurity performance.

## Research question

Can causal adaptation reduce false alarms under benign drift without learning to accept genuine faults?

The pilot uses six simulated correlated channels, 12 training flights, 6 calibration flights, 20 independent test-flight templates, four paired scenarios and three model seeds. The simulated signals are not a physically validated flight model. ALFA (https://doi.org/10.1184/R1/12707963) is a proposed real-data follow-up.

## Methods

- Isolation Forest (IF)
- Reconstruction-based small neural-network autoencoder (AE)
- Bio-inspired Negative Selection (NS)
- IF with unrestricted causal offset adaptation
- IF with below-threshold gated offset adaptation

Training and calibration use disjoint healthy synthetic flights. Scaling is fitted on training only; thresholds are fixed from the calibration 99th percentile. The adaptation update happens after each scored block. The unit of statistical analysis is the flight template, averaging seeds within each template.

## Reproduce

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py
python -m pytest -q
```

See `protocol.md`, `docs/references.md` and `docs/research_summary.md`. The experiment generates flight-level and aggregate CSVs, including calibration and example traces. Committed summary and contrast files are outputs from the initial pilot; runtime is hardware-dependent.

## Results

Mean fault-state recall under combined synthetic drift and fault:

| Model | Recall |
|---|---:|
| Static Isolation Forest | 95.0% |
| Autoencoder | 91.4% |
| Negative Selection | 21.1% |
| Ungated adaptive IF | 30.7% |
| Gated adaptive IF | 46.0% |

Ungated adaptation reduced drift-only false-alarm episodes from 145.25 to 118.75 per healthy hour but increased stable-condition false alarms from 33.25 to 78.50. The observed reduction in fault recall under combined drift and faults motivates more careful adaptation design. All results are conditional on the synthetic generator and chosen settings.

## Limitations

High alarm rates, short simulated sequences, arbitrary perturbation vectors, a single feature dimension and a single adaptation rule. The fault label begins before the gradual fault becomes observable. Episode starts do not measure alarm duration; recovery is the first 30-second alarm-free interval after drift starts, not sustained recovery after the full drift ramp. Runtime includes batch scoring and update overhead. Negative selection may miss regions of high-dimensional space. No real UAV or cyberattack validation, claims of novelty or safety guarantees.

## Real-data follow-up

Inspect ALFA metadata and labels, group by original recording session, synchronize channels causally, exclude fault flags from features, freeze the protocol before test access, and evaluate genuine faults separately from simulated drift. Do not assume recorded operating changes are benign without evidence.

