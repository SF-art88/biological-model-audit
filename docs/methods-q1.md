# Q1. Measurement coverage and variation

Q1 uses the external sample roster, measured targets and provenance. It can run before model
predictions are available. Its outcome-group summaries include every in-scope measurement.
Standardised contrasts describe only those measured subjects in strata with sufficient overlap.
Pooling the two populations or attributing the contrast to a causal effect would change its
interpretation.

## Configuration

```python
from biological_model_audit import run_q1

tables = run_q1(
    metadata,
    {
        "targets": [
            {
                "name": "marker",
                "type": "binary",
                "contrast": "exact",
                "scope": "marker_in_scope",
                "extra_strata": ["assay"],
            },
            {"name": "measurement", "type": "continuous", "contrast": "point"},
            {"name": "stage", "type": "ordinal", "levels": [1, 2, 3]},
        ],
        "family_size": 3,
        "seed": 42,
    },
)
```

`sample_id` must uniquely identify the sampling unit. Subjects with repeated measurements
require a prespecified rule for selecting or deriving one target value. `outcome` is coded 0
and 1. `cohort` identifies the recorded provenance group. Missing provenance is allowed and is
kept distinct from every recorded group. The analysis uses rows with `partition == "external"`.

| Target setting | Meaning |
| --- | --- |
| `type` | `binary` and `ordinal` accept numerical values or declared text labels. `continuous` accepts finite numerical measurements. `nominal` provides descriptive counts of unordered categories. |
| `levels` | List binary or ordinal text labels in their scientific order. For a binary target, the second label defines the event, with `[0, 1]` as the default. All declared levels remain visible even if unobserved. For a shared ordinal target with text labels, Q2 also needs numerical `codes`. |
| `scope` | Optional name of a complete Boolean or 0/1 metadata column. False removes the person from that target's denominator. A missing target in scope contributes to the denominator only. |
| `contrast` | `none` (default) gives coverage and distributions. `point` adds crude and standardised binary or continuous contrasts. `exact` adds binary intervals. `welch` requests a continuous interval and runs its full calibration screen. |
| `extra_strata` | Optional list of prespecified provenance subdivisions, such as assay platform. They apply to the between-outcome contrast. A missing required subdivision excludes the measurement from that contrast. |

Set `family_size` to the prespecified number of targets allocated interval error, including
targets for which an interval may ultimately be withheld. The default is the count requesting
`exact` or `welch` intervals (minimum 1). A larger value reserves additional allocations.
Use 3 for the manuscript's three-target family. `seed` controls the continuous-interval screen
and defaults to 0. Changing the seed or the observed stratum counts can change its decision.

## Calculations

For each outcome, coverage is measured divided by in-scope count. The mean and type-7 quartiles
use all measured continuous values. Category fractions use the measured count. A provenance
cell is variable if it contains at least two distinct measured values. The numerator of the
variable-cell fraction counts all measured subjects in such cells. Its denominator counts
measured subjects with known provenance. For a continuous target, within-cell RMS is the square
root of the sum of squared deviations from the respective cell means divided by this same
denominator. Empty denominators produce missing estimates.

Manuscript Equation (1) uses outcome 1 minus outcome 0. Each retained stratum requires at
least one measured subject per outcome for a binary target and two for a continuous target.
Its weight is its pooled measured count divided by the total retained count. Both the crude
and standardised contrasts use exactly those patients. The crude contrast is the difference
between pooled outcome-group means. The standardised contrast is the weighted sum of
within-stratum mean differences. Binary results use percentage points and measure the
prevalence of the second declared level. For example, with `levels: ["absent", "present"]`,
a positive contrast indicates higher prevalence of “present” among subjects with outcome 1.

For a binary contrast with $h$ strata and target-level error $a$, Equation (2) allocates
$a/(2h)$ to each two-sided Clopper–Pearson cell interval. The lower bound combines the lower
group-1 and upper group-0 limits in each stratum, and the upper bound reverses those choices.
Applied to independent Bernoulli observations with a common probability within each cell,
the bound is conservative conditional on observed counts, strata and weights. The package
reports individual error 0.05 and, for a family larger than one, allocated error
$0.05/\text{family size}$. Withheld allocations are never reassigned.

Equation (3) uses $v_{ys}=w_s^2s_{ys}^2/n_{ys}$ with the unbiased sample variance.
Its standard error is $\sqrt{\sum v_{ys}}$, and its Welch–Satterthwaite degrees of freedom
are $(\sum v_{ys})^2 / \sum [v_{ys}^2/(n_{ys}-1)]$. An individual cell can contribute zero
variance. Zero total variance or a nonfinite calculation precludes an interval. When a
candidate can be computed, the calibration uses the observed retained counts and the 13
scenario laws of Supplementary Table S3B. Each scenario generates 20,000 independent data
sets and evaluates both requested levels on the same draws.

The scenarios use standardised normal, lognormal, two-component lognormal mixture, Student
$t_5$ and asymmetrically contaminated normal errors. A heteroscedastic cell has SD 2.5 or 1
according to group size. The registered designs include null, common and heterogeneous
effects. The protocol's location and effect patterns cycle in stratum order for designs
with additional strata. Different site names can change random draws assigned to cells.
All attempted draws enter the miss and refusal denominators. Clopper–Pearson Monte Carlo
limits allocate total error 0.05 equally over scenarios and distinct error levels. Each
nominal scenario must have an upper bound at most $1.3a$ and a refusal rate at most 1%.
The family-level interval also requires all its allocated-level screens to pass.
Inputs that meet the screen can still depart from the simulated assumptions.

## Output tables

| Table | Contents |
| --- | --- |
| `coverage` | Outcome-level scope, measurement counts, coverage, provenance completeness, cell variation and within-cell RMS. |
| `distributions` | Group-level mean and quartiles, or category counts and fractions. |
| `cells` | Outcome-by-provenance roster and measured counts, number of distinct values, variation indicator and centred sum of squares for continuous measurements. |
| `contrast_cells` | Counts, means and sample variances by outcome, overlap decision and pooled weight. A JSON object encodes the provenance fields forming each stratum. |
| `contrasts` | Retained counts, crude and standardised contrasts, units, overlap status and the event level for binary targets. |
| `intervals` | Limits at each requested error level, decision and, for continuous contrasts, estimated standard error and degrees of freedom. A withheld bound is missing. |
| `calibration` | Monte Carlo attempts, misses, refusals, simultaneous bounds and decision by scenario and error level. |

## Reconciliation with the research implementation

The original analysis separated outcome-group descriptions from six prespecified overlap
contrasts. Three were point-only, two used binary exact limits and one continuous interval
was subject to simulation qualification. The public interface requires explicit selection
of the contrast and its strata. This preserves the distinction between a measured target
and a prespecified inferential contrast. The application used assay subdivisions in one
contrast and provenance alone for its variation summary.

An archival crude-summary utility used the entire measured population. Supplementary Table
S3A explicitly compares crude and standardised contrasts on the same retained patients.
This implementation follows the table. The historical calibration protocol also specified
two-sided simultaneous Monte Carlo intervals, a nominal screen before either interval
could be issued, and a separate allocated-level screen. These details resolve the shorter
description in Section 2.3.1. A reproducibility check compared the generator and decision
rules with Supplementary Table S3B using the archived design and seed. The repository's
examples use synthetic rosters.
