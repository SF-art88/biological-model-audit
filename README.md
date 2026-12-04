# Biological Model Audit

A Python implementation of *Biological auditing of medical imaging AI: a statistical framework for deep learning and radiomics models*. The framework compares a frozen predictor with measurements collected on the same subjects. The recorded outcome and provenance define the groups within which comparisons are made. Users supply tables of predictions, measurements and, where needed, representations or feature-edit responses.

[![Four panels show target coverage and variation (Q1), score association within outcome and provenance groups (Q2), prediction gain from stored features (Q3), and the effect of matched donor feature replacement on model predictions (Q4).](docs/figures/Figure_1.png)](docs/figures/Figure_1.png)

**Figure 1. Biological auditing framework.**

| Question | Quantity | Main output |
| --- | --- | --- |
| Q1. Who was measured, and how did the target vary? | Coverage, within-group variation and prespecified, provenance-standardised outcome contrasts | Counts, distributions, contrasts and eligible intervals |
| Q2. Does the predictor's score vary with a target within outcome and provenance groups? | Stratified permutation omnibus test of conditional independence | Component diagnostics, permutation counts, raw and within-model Holm-adjusted P values |
| Q3. Do features improve target prediction beyond outcome, score and provenance? | Paired difference in held-out loss between specified auxiliary readers | Absolute and percentage gains, patient losses, tuning, influence and pointwise group-deletion intervals |
| Q4. How does the original predictor respond to a matched donor's features? | Native probability response to a change of selected components with the recipient complement fixed | Supported recipients, signed contrasts or slopes, absolute changes, Brier loss changes and omission results |

## Installation

Use Python 3.11 or later. From the unpacked repository, create a virtual environment and activate it.

```sh
python -m venv .venv
```

On macOS or Linux, run `source .venv/bin/activate`. In PowerShell, run `.venv\Scripts\Activate.ps1`. Then install the package.

```sh
python -m pip install .
biological-model-audit --version
```

NumPy, SciPy, pandas and scikit-learn are runtime dependencies. The optional `plot` extra supplies Matplotlib. No raw images, weights or patient records are distributed.

For the direct numerical dependency versions used in the release verification on Python 3.12, install with `python -m pip install -c constraints/verified-py312.txt .`.

## Quick start

The example generates two development collections, four audit sites and a frozen nonlinear predictor. It evaluates the original and edited probabilities directly with that predictor, saves replay diagnostics, and runs the four modules on the resulting tables.

```sh
python examples/make_example.py example-data
biological-model-audit run example-data/audit.json --output audit-results
```

Open `audit-results/q1/coverage.csv` to see how a missing measurement changes the coverage denominator. Compare `q2/tests.csv` with `q3/risks.csv` to examine the separate questions of conditional association and prediction gain. In `q4/recipients.csv`, each supported recipient has one row per target and setting regardless of how many donors were available.

The example uses three components and 199 sampled permutations for speed. The paper used the supported three-, four- and eight-component settings and 9,999 sampled permutations whenever enumeration was infeasible. The synthetic values illustrate input preparation and interpretation.

## Inputs

Use UTF-8 CSV with a header, one record per key and a blank field for missing data. The loader preserves leading zeroes in subject IDs and literal provenance labels such as `NA`. JSON input paths are relative to the configuration file. The Python API accepts pandas DataFrames with the same column names. Subject IDs must be globally unique, including across partitions.

| Table | Key | Required fields and meaning |
| --- | --- | --- |
| `metadata` | `sample_id` | `partition` is `development` or `external`. `outcome` is the observed binary reference outcome (0 or 1). `cohort` specifies the development collection or the recorded external provenance used for conditioning and holdout. Add one column per target and any prespecified scope, assay or donor covariates. |
| `predictions` | `sample_id, model` | `score` is the finite native model output used for ranking and target readers, oriented towards outcome 1. It can be a logit, decision value or native probability. `probability` is the frozen positive-class probability used for Q4; it must reproduce the unedited native pipeline. |
| `representations` | `sample_id, model, layer` | Wide numeric coordinates in their original order and units. Use the same coordinates in development and evaluation. Separate layers or models can declare distinct feature columns. A partially observed feature vector cannot be projected. |
| `edits` | `model, layer, components, sample_id, donor_id` | `sample_id` denotes the recipient. `edited_score` is the frozen positive-class **probability** after replacing the named components. Supply every directed nonself within-outcome, within-provenance pair at each supported setting. Optional `in_range` describes whether all edited coordinates lie within the development ranges. |

Set `targets` to an ordered list of objects such as `{"name":"marker","type":"binary","levels":[0,1],"contrast":"exact"}`. A target's optional `scope` names an observed Boolean or 0/1 metadata column. Define scope before interpreting coverage. Out-of-scope subjects and missing measurements have different denominators. Missing measurements are never filled with a negative value. Preserve true provenance whenever available. Q1 reports unknown provenance separately; conditional comparisons require observed provenance.

Continuous, binary and ordered categorical targets have distinct estimands. State the order of categorical levels explicitly when labels differ from 0 and 1. Q2 needs an explicit numerical encoding for nonnumeric ordered labels. Q4 uses the configured bank order and reports ordinal donor support. Unordered multiclass targets have no published Q2–Q4 method. Use each module's `target_names` option to prespecify its family or target subset. See [the example configuration](examples/audit.json) and the linked methods below for the exact options.

## Running questions independently

The command reads only the tables required for the selected questions. Use a new output directory for each run.

```sh
biological-model-audit run example-data/audit.json --only q1 --output audit-results-q1
biological-model-audit run example-data/audit.json --only q2 --output audit-results-q2
biological-model-audit run example-data/audit.json --only q3 --output audit-results-q3
biological-model-audit run example-data/audit.json --only q4 --output audit-results-q4
```

For Q1, metadata alone is sufficient. Q2 requires a score for every subject in the external ranking population, including subjects with missing target measurements. Q3 needs independent development representations for its frozen maps and development scores or verified frozen knots. It fits and evaluates the auxiliary readers **within the external audit cohort** using patient folds or provenance holdouts. Q4 accepts complete edited-pair tables for models whose native replay has been checked. To generate new edits, provide a frozen prediction callable, its original-coordinate input features and a verified component map. Saved scores alone cannot determine how a nonlinear head responds to a feature change. The [synthetic generator](examples/make_example.py) illustrates this adapter.

## Python API

```python
from pathlib import Path
from biological_model_audit import run_audit
from biological_model_audit.config import load_config
from biological_model_audit.io import read_table

config, paths = load_config(Path("example-data/audit.json"))
tables = {name: read_table(path) for name, path in paths.items()}
results = run_audit(config=config, **tables)
print(results["q2"]["tests"][["model", "target", "p_raw", "p_adjusted"]])
```

The [standalone Python example](examples/python_api.py) calls `run_q1`, `run_q2`, `run_q3` and `run_q4` directly, then reweights saved losses and evaluates a donor restriction.

```sh
python examples/python_api.py example-data
```

## Outputs and interpretation

Each question writes CSV tables under its own directory. The run manifest records the analysis settings, environment versions, table schemas, row counts and SHA-256 fingerprints. Missing numerical entries denote unavailable or undefined quantities. Consult the status, support and denominator fields before comparing settings. Individual-level outputs contain the identifiers and measurements supplied by the analyst.

- [Q1 methods and outputs](docs/methods-q1.md) cover type-7 quartiles, pooled-patient stratum weights, simultaneous Clopper–Pearson cell limits and the continuous interval calibration gate.
- [Q2 methods and outputs](docs/methods-q2.md) specify spline, linear, residual-variation, kernel and quadratic components, exchangeability, ties and the multiplicity family.
- [Q3 methods and outputs](docs/methods-q3.md) describe development maps, four readers, nested tuning, paired losses, patient and site weighting, and full refit deletions. Positive gain denotes a lower held-out loss for the enriched reader. Gain is specific to the chosen readers, loss and evaluation design.
- [Q4 methods and outputs](docs/methods-q4.md) define the replacement, adapter checks, support and equal-recipient summaries. The binary contrast is bank 0 minus bank 1. A positive Brier change denotes worse prediction against the recorded outcome.
- [Paired sensitivities](docs/paired-sensitivities.md) describe layer contrasts, common-recipient and common-pair analyses, and Q3 risks among supported Q4 recipients. [Donor covariate readers](docs/donor-readers.md) describe held-provenance prediction of within-bank edit responses.

To plot Q1 coverage, install `python -m pip install ".[plot]"` and use the public plotting function.

```python
from biological_model_audit.visualization import plot_coverage

fig = plot_coverage(results["q1"]["coverage"])
fig.savefig("coverage.png", dpi=160, bbox_inches="tight")
```

## Reproducibility and scope

Freeze the model, score orientation, development map, native feature order, target coding, sampling unit, intended family and scope before inspecting results. A patient is the independent input unit. Repeated visits, dependent subjects, censored targets and multiclass reference outcomes require additional methodology. A cohort name should encode the provenance relevant to exchangeability in the intended study.

Keep the input files, configuration, software versions, replay diagnostics and run manifest with each analysis. Fixed seeds govern sampled permutations, Q1 calibration and patient fold order. The archived study used frozen score and feature maps; changing the input matrices, rank population, knots, fold assignments, component direction or right inverse can change the estimand or numerical results. Pointwise Q3 intervals are exploratory. Q4 feature replacement can produce combinations outside the observed feature distribution. The results describe conditional association, predictive information and computational response. Biological or clinical causation requires separate evidence.

## Tests

```sh
python -m pip install ".[dev]"
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

Tests use synthetic inputs and independent reference calculations. The [verification report](docs/verification.md) records the comparisons against archived calculations. See [contribution guidance](CONTRIBUTING.md) for reporting a reproducible discrepancy.

## Citation and license

Cite the software version in [CITATION.cff](CITATION.cff) and the accompanying manuscript, *Biological auditing of medical imaging AI: a statistical framework for deep learning and radiomics models*. The citation is anonymized for review.

The software is released under the Apache License 2.0. See [LICENSE](LICENSE).

This repository is intended for research and reproducibility purposes. It has not been validated, certified, or approved as a clinical medical device.

