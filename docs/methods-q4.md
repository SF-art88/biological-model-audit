# Q4 · Response to donor replacement

The Donor Replacement Response Audit measures how a frozen predictor's positive-class probability changes when another sample supplies a defined part of its representation. It applies to a binary prediction outcome with recorded provenance. No auxiliary predictor can supply the edited probabilities for this analysis.

## Constructing an edit

Let $a_i=S^{-1}(z_i-m)$, $U_i=c+Ma_i$ and $W_i=a_i-L(U_i-c)$. The fixed diagonal scale $S$ is positive, $M$ has full row rank, and the chosen right inverse satisfies $ML=I$. Equations (10) and (11) give the edit

$$z^*_{ij}=z_i+SL(U_j-U_i).$$

It substitutes the entire donor summary and retains the recipient complement $W_i$. The Moore–Penrose inverse yields the minimum-norm displacement in standardized coordinates. A user-supplied right inverse may define a different edit, even when the two edits have the same summary.

For each layer and component prefix, use the frozen map fitted in development. The Q3 `component_map` table can be filtered on model, layer and component and passed to `component_map_from_table`. This constructs the Moore–Penrose lift. If the original procedure used a different lift, construct a `ComponentMap` with its verified `right_inverse`. Its loading matrix has components in rows and named input coordinates in columns. Offsets default to zero.

The native generation API is illustrated in [the runnable example](../examples/make_example.py). Pass `generate_edits` a frozen callable accepting a two-dimensional feature array and the corresponding recipient IDs. It must return a one-dimensional array of positive-class probabilities, including the original downstream preprocessing and calibration. Use recipient IDs to retrieve other frozen recipient inputs. Flatten multiaxis features in a documented order and restore that shape in the callable. Specify the original input dtype. The independent `predictions.probability` column anchors replay. Internally generated checks include:

- Unedited predictions and zero-displacement replay at the declared tolerances (`atol`, `rtol`).
- Achieved summary and complement before and after casting. Algebraic checks before casting raise an exception when they exceed tolerance. The native residuals are retained on each pair.
- Original and edited feature-wise range membership when a complete development feature table is available. Set `nonnegative=True` for layers with a known nonnegativity constraint. Failing either check is recorded, and the edit remains in the primary analysis.

The feature envelope uses inclusive, coordinate-wise development minima and maxima. Joint plausibility requires further subject-matter information. Preserve the returned `pairs`, `replay` and `diagnostics` tables when generating external inputs. The CLI also accepts pairs produced with a separately validated frozen native pipeline. It can check pair completeness and values. Verification of the original map and scorer must accompany externally generated pairs.

## Required tables

| Table | Required columns | Convention |
| --- | --- | --- |
| Metadata | `sample_id`, `partition`, `cohort`, `outcome`, target columns | A single row per sample. External samples form the audit roster. `cohort` records provenance and `outcome` is coded 0/1. |
| Predictions | `sample_id`, `model`, `probability` | Independent frozen positive-class probability for each external sample of the model with recorded provenance. |
| Pairs | `sample_id`, `donor_id`, `model`, `layer`, `components`, `edited_score` | `sample_id` is the recipient. `edited_score` is the positive-class probability after editing. Each setting contains every directed nonself same-outcome, same-provenance pair exactly once. |

Native generation also writes `original_probability` and the replay tolerances on each pair. This paired unedited return is used for changes after checking it against the independent probability. An externally supplied table without that column must use the original native return as `predictions.probability`. Only external samples with recorded provenance enter the matching roster. They require unique IDs, independent frozen probabilities and, for native generation, complete frozen feature vectors. An external sample with unrecorded provenance can remain in the shared metadata and prediction tables; Q4 excludes it from both roles and rejects edits involving it. The generation diagnostics count all such external samples. For each outcome and target, `summary.excluded_unknown_provenance` counts the measured, in-scope samples excluded for missing provenance. Target eligibility is applied after pair generation. Both donor and recipient need a measured target within the stated analytical scope. Missing values exclude that sample from both roles for that target. Outcome group and provenance must agree. The binary bank order comes from `levels` (default `[0, 1]`). Specify all ordinal levels, including levels absent in a particular site or group. The measured target scale and any filtering should be fixed before comparing models. `settings` can declare an expected list of model/layer/component counts and is required to identify settings when every outcome-by-site cell is a singleton.

## Estimates

Within each recipient, a binary contrast requires at least one qualifying donor in *each* bank. Donors within a bank receive equal weight. Recipients receive equal weight within each outcome group. With $h_{ij}$ the edited probability, $p_i$ the frozen probability, and $\mu_{ib}$ the mean $h_{ij}$ in bank $b$, the outputs are:

| Output | Estimate |
| --- | --- |
| `contrast` | Mean of $\mu_{i0}-\mu_{i1}$ across recipients (Eq. 12). |
| `absolute_contrast` | Mean of $\lvert\mu_{i0}-\mu_{i1}\rvert$ across recipients. |
| `absolute_change` | Average of the two within-bank means of $\lvert h_{ij}-p_i\rvert$, then averaged across recipients (Eq. 13). |
| `brier_bank0`, `brier_bank1` | Bank-specific mean of $(h_{ij}-Y_i)^2-(p_i-Y_i)^2$ with the same recipient weighting (Eq. 14). Positive values indicate increased Brier loss. |

For continuous targets, each recipient needs two or more distinct measured donor values with a measurable span. The within-recipient ordinary least-squares fit includes an intercept. The output `slope` averages those slopes within the recipient outcome group. `slope_unit` is the positive increment of donor target used for reporting (one by default, ten for a decade of age recorded in years). `absolute_change` and `brier_change` use equal weights per recipient after averaging over that recipient's donors. Probability differences and slopes are in probability units. Multiply by 100 to express them in percentage points.

For ordinal targets, the published analysis assessed whether all categories were available to each recipient. Q4 reports that support, including per-bank counts for a supported recipient. It does not estimate an unprespecified scalar trend or assign numerical distances to categories.

`summary` records outcome-specific sample, donor, site and pair counts, support status and estimates. `recipients` contains the supported recipients with their individual contributions. A zero is a computed value. An undefined endpoint is missing and carries a status. `omissions` enumerates deletions and `omission_ranges` gives the number of defined trials, range and largest absolute shift. The omission types are `person` (both roles), `site` (all records at that site) and `donor` (donor role only). Each omission rebuilds support, banks and weights. Deletion ranges describe influence within this finite roster. Repeated use of the same samples precludes treating pairs as independent observations.

See [matched bank sensitivities](paired-sensitivities.md) for the Supplementary Table S8 procedures and [donor-covariate readers](donor-readers.md) for the within-bank held-site comparison in Supplementary Table S9. In layer comparisons, submit the same frozen predictor and external population, varying the layer and its associated map and suffix. Each setting is checked against the same directed graph. Estimates can then be compared by model, component count, target and outcome, retaining their support counts. Q3 case losses can also be summarized on the supported Q4 recipients (Supplementary Figure S2).

## Numerical and source decisions

- The supplementary description specifies measurable variation for slopes. The final upstream donor-design implementation evaluates the donor span against $64\epsilon\max(1,\max_j|Z_j|)$ in double precision and requires positive centered sum of squares. The earlier endpoint reducer only required distinct values. The package uses the final threshold. A span below one tenth of the measured outcome-group IQR and a single donor accounting for more than half the centered sum of squares are descriptive diagnostics.
- An earlier binary deletion implementation restricted omissions to active participants. The final upstream reduction enumerated every measured, in-scope sample or site and rebuilt the graph. The latter determines the deletion census here. Trials with lost support retain an undefined estimate.
- The original application had analytic proofs of affine margin invariance for particular layer/head pairs, and retained the finite-precision replay residual separately. The package preserves measured responses without rounding them to zero. For a user-verified affine margin with original-coordinate direction $w$, `ComponentMap.affine_margin_diagnostics(w)` checks $w^\top S L$ using exact arithmetic on the stored coefficients. Exact zero in every component establishes algebraic invariance of that affine predictor (and any fixed scalar calibration) for this lift. It does not establish the architecture of a caller's model. Report any certified value separately from native numerical output.
- The supplement identifies an unresolved upstream model identity and a calibrated pathway for which the original calibration implementation could not be checked on edited inputs. Their study-specific model bindings are excluded from the generic software. Specify and qualify each actual endpoint independently; identical unedited probabilities alone cannot establish equivalence on edited inputs.

These edits describe responses of a computational model to constructed feature vectors. The donor's other measurements, site and model can remain associated. The estimands do not identify effects of intervening on a biological characteristic of a patient.
