# ICU mortality example

This reference simulation compares local training, FedProx and BRIDGE on prepared binary classification data. It implements a common checkpoint sensitivity analysis. It includes no clinical records, trained weights or historical run outputs.

## Quick start

Run from this directory in a Python 3.10+ environment. A CPU is sufficient for the demonstration.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_checks
python demo.py
```

The demo generates four artificial clients, runs two local epochs and two collaborative rounds, prints an aggregate JSON summary, and deletes the temporary files. Expect nine passing tests and metrics under `common` and `fixed`. The synthetic values have no clinical interpretation. The demo took about four seconds with a single CPU thread on Linux using Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and PyTorch 2.8.0 (CPU). For input validation alone, use `python demo.py --validate-only` with NumPy and SciPy.

## Prepared inputs

Keep inputs and outputs outside the source tree in an authorized environment. Set `INPUT` to a prepared directory and `OUTPUT` to a new directory. The seeds below are examples.

```sh
python run.py "$INPUT" --validate-only
python run.py "$INPUT" --seeds 1 2 3 4 5 --rounds 100 --out "$OUTPUT"
```

Use `--expected-sites` and `--expected-stays` to enforce known counts. Otherwise the loader accepts any positive multiple of four clients with equal quartiles. The default is a single seed of zero. Use the same prepared partitions for all initialization seeds.

* Supply `manifest.csv` with header `hospital,score,quartile`, one row per alias. Compute the score from training data alone, rescaled to [0, 1]. Assign quartiles 1–4 in ascending order with ties resolved before fitting.
* Under each alias, supply `train.npz`, `agg_val.npz`, `sel_val.npz` and `test.npz`. Each partition needs both classes. Use one eligible stay per patient. The loader checks uniqueness of stable pseudonymous tokens across hospitals and partitions.
* Each file holds `patient_id` (N Unicode tokens), `labels` (N binary outcomes), `mask` (N × 5 binary availability indicators), and five finite N × D matrices in mask order. Their keys are `stream__demographics`, `stream__vitals`, `stream__labs`, `stream__meds_interventions` and `stream__diagnoses_severity`. Width can differ between streams. Match feature definitions across hospitals. Use training-only imputation within observed streams. Each row needs an observed stream. See `demo.py` for a complete schema example.

The analyst is responsible for patient eligibility, endpoint construction, the 24-hour landmark, partition provenance and training-only score calculation. The code starts with prepared inputs and does not extract raw eICU records.

## Training and interpretation

The local comparator and FedProx disable latent completion and private adapters. BRIDGE enables both in its feedback reference and collaborative model. Its feedback reference is trained separately. All three arms start from scratch. Within each arm the seeded generator initializes clients sequentially. Collaborative clients start with the first client's shared parameters. The private residual stays local. The stand-alone local comparator supplies the same test baseline for both methods.

The ICU controller uses harmonic class support with half-saturation 50, a deficit decay of 0.9, a target of 0.02 × (2 − score) and an extra penalty of twice the negative part of shrunk gain. It clips standardized composite scores to [−3, 3] before unit-temperature softmax. These are ICU reference settings. The CT module has its own protocol.

Local models select by local validation AUROC with patience ten. Both collaborative arms use the same budget. Each selects the earliest round maximizing mean hospital validation AUROC and also evaluates the last round. This differs from the primary study's priority-gain selection under a FedProx performance floor. The test set is evaluated after selection. The demo does not reproduce the paper's clinical estimates.

The only result file is `summary.json`. The runner averages metrics over seeds after giving each hospital equal weight within its group. Minimum AUROC is computed within seed. Negative fraction counts evaluations below the local baseline. Mean shortfall counts nonnegative gains as zero. Contrast equals the BRIDGE-minus-FedProx improvement in the lowest quartile minus the improvement elsewhere. A one-site quartile or a minimum can reveal individual performance. Review all results before sharing. The simulation runs in one process without differential privacy or secure aggregation.
