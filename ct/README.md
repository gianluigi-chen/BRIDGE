# CT and report matching

This offline research example trains five client heads on frozen image and text vectors. The local reference, FedProx, FedAvg, private size weighting, private absolute-AUROC weighting and BRIDGE run on the same computer. The script requires no clinical data or external model downloads.

## Run a CPU example

Run the following from this directory in a clean Python 3.12 environment. The example uses new or empty directories outside the repository. The shell commands work on Linux and macOS.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
work=$(mktemp -d)
python -m bridge5 demo --root "$work/input" --patients 32 --seed 2026
python -m bridge5 simulate --config configs/smoke.json --data-root "$work/input" --out "$work/output"
```

On Python 3.12.16 with the pinned dependencies, nine tests passed. The simulation took about three seconds on one Linux CPU environment. The smoke run printed `selected` for the local reference and all five federated methods. Inspect `summary.json` under the output directory for checkpoint choices. The coordinator can leave a method unselected if the validation rule fails. These synthetic outcomes are software checks.

## How the example works

The generator assigns artificial cases to train, aggregation feedback, checkpoint selection and test before building pairs. Each image appears once with its own text vector and once with the next text vector in a shuffled sequence from the same client and split. The last case wraps to the first. The `patient_id` column is a unique synthetic **pair-row key**. The loader does not establish patient disjointness for new data. Paired bootstrap draws resample rows within class, using the same rows for both predictors. They do not account for examination-level clustering.

The reduced demo uses `configs/smoke.json`. The longer `configs/matching.json` documents the interaction head and training budget with generic client names. Inputs for each client are defined in `bridge5/data.py`. The offline entry point and synthetic pairing example adapt the study software for distribution. No clinical vectors, scans, reports, frozen encoders, fitted models, patient-linkage or clinical duplicate-screening pipelines are distributed here. Clinical results require the separately governed study inputs and preprocessing. Keep input files, site summaries, logs and checkpoint directories out of version control.
