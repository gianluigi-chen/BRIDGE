# BRIDGE

Reference software for *Redistributing the benefits of collaborative critical-care AI across data-unequal hospital sites*.

BRIDGE uses a hospital's validation gain over its own local predictor to adjust its influence on a shared model. A shortfall relative to a target contributes to a running deficit. The controller also uses validation support, uncertainty and a training-data score. The ICU and imaging experiments have separate controllers and protocols.

## Quick start

Tested with Python 3.12.16 on Linux x86-64, CPU only. Use a fresh environment. No credentials, clinical records, weights or external services are required to run the examples after installation.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify.py
~~~

The checks run in about 15 seconds on the test machine after installation. Expect three successful test suites, a synthetic ICU summary, CT selection statuses and the message “Completed both synthetic demonstrations.” Temporary examples are removed automatically. The artificial numbers only check software behavior. Exact runtimes and model outputs can vary.

For a standard-library example of the endpoint calculations, run **python evaluation.py** without installing the training packages. Its synthetic example selects rounds 1 and 2 for FedProx and BRIDGE, respectively.

## Code map

| Entry | Purpose |
| --- | --- |
| [ICU](icu/README.md) | Local, FedProx and BRIDGE training on five structured input streams. Four artificial clients illustrate validation, missing streams and shared versus private parameters. |
| [CT](ct/README.md) | Five simulated clients train matching heads on synthetic image and report vectors. Includes alternative aggregation signals and checkpoint eligibility. |
| [Evaluation](evaluation.py) | Selection from validation trajectories and paired summaries of gains, negative transfer and between-group differences. The functions accept arrays in memory. |

## Interpretation and scope

The main ICU study selected BRIDGE by priority-group validation gain among checkpoints whose mean validation AUROC was at least the selected FedProx value minus 0.01. The standalone function select_validation implements this comparison given the candidate trajectories and a fixed local validation reference. It returns no BRIDGE round when none qualifies. The ICU training example instead compares a common mean-validation rule and the final round. The standalone selector is not applied automatically by the example.

Use the same test cases and local reference in each paired comparison. A negative gain means that the collaborative predictor falls below the local predictor. Mean loss averages the shortfall over all evaluations, including zeros for nonnegative gains. The priority contrast subtracts the improvement elsewhere from that at priority hospitals. The difference between two within-seed minima can involve different hospitals.

This release demonstrates the method and evaluation logic. It does not regenerate the original clinical tables. Historical cohort membership, data preparation from raw clinical sources, original fitted states, supplementary cohort analyses and figure-generation projects are outside this package. The CT example starts with feature vectors. The simulations run locally and make no secure aggregation, differential privacy or clinical deployment claim.

## Data and licensing

The [eICU Collaborative Research Database](https://physionet.org/content/eicu-crd/2.0/) is governed by its own access terms. CT examinations and reports remain under institutional controls. Keep clinical inputs, site mappings, outputs and model files outside the repository. Do not attach them to issues or pull requests.

[MIT License](LICENSE) covers the software and documentation in this repository. Data, external models and third-party dependencies are governed by their respective terms.
