# Q3 · Paired representation gain

Q3 estimates how much a specified reader's held-out target loss changes when it receives a frozen representation summary. The conditioning information comprises the recorded binary outcome, the oriented native model score and recorded provenance. Positive gain means lower loss on the same held-out participants. A restricted reader can benefit from a representation that reorganises information already present in its other inputs. This comparison establishes neither unique biological information nor a causal effect.

## Inputs and frozen maps

Use `run_q3(metadata, predictions, representations, config)`. The configuration contains the shared target specifications and a list of maps. The external audit cohort provides the measurements for training and testing auxiliary readers. A disjoint development partition provides the representation axes and score knots. The original predictor stays fixed.

```json
{
  "seed": 12,
  "targets": [{"name": "measurement", "type": "continuous", "scope": "eligible"}],
  "components": [3, 4, 8],
  "maps": [
    {"model": "predictor_a", "layer": "last", "mode": "within_collection"},
    {"model": "predictor_a", "layer": "previous", "mode": "within_collection"}
  ],
  "layer_pairs": [{"model": "predictor_a", "reference": "last", "comparison": "previous"}]
}
```

| Input | Required information |
| --- | --- |
| Metadata | One row per independent participant. `cohort` identifies a development collection or an external provenance group. Participant keys and recorded outcomes are required. Missing external provenance excludes a participant before the fold roster is constructed. |
| Native outputs | One `score` per measured participant and model. Supply the same native output scale and orientation in both partitions. A native margin and its calibrated probability can give different spline fits. |
| Representations | One row per `sample_id,model,layer` and one numerical column per coordinate. A map can provide an ordered `features` list to select its columns. Otherwise all columns with any recorded value for the specified model and layer are used. Omit a missing vector or leave its entire row of features missing. Partial vectors and infinite values are invalid. |
| Targets | A continuous measurement, a binary value (levels default to 0, 1), or an ordinal measurement with at least three explicit ordered `levels`. The second binary level is the positive class. Provide `scope` for a prespecified Boolean scope column. Eligibility also requires an observed measurement, score and complete representation. |
| Components | The study used prefixes 3, 4 and 8. A smaller set or other positive prefix sizes can be prespecified for another application. Unavailable prefixes retain their denominator and status in the risk table. |

For a **within-collection map**, subtract the corresponding collection mean from each development feature vector and compute the right singular vectors. Project new rows using the pooled development mean with unit scales. This implements the neural-feature construction in Supplementary Methods Q3. When the frozen linear classifier direction must be removed, supply `margin_direction` as a mapping from each input feature name to its signed margin coefficient. The package removes its normalised direction before fitting axes. Native-space projection then uses the resulting orthogonal loadings. A nonlinear upstream boundary has no unique downstream linear direction. Its mode and any restriction of its coordinates are scientific choices for the user. Neural prefixes require numerical rank above the study tolerance of 1000 machine epsilons times the development matrix norm, and a relative singular-value gap above 0.000001 at an interior prefix boundary.

For a **pooled-scaled map**, set `mode` to `pooled_scaled`. Standardise by the pooled development mean and sample standard deviation (divisor n − 1) and fit PCA to these coordinates. The study used this construction for shared radiomic features. A constant coordinate does not have a positive scale. Remove it consistently before supplying the features. An identical development matrix and mode give the same map across predictors. The sign convention places the largest absolute loading of each component on its positive side. Q3 and Q4 can share these frozen maps using the `component_map` table.

The four-column restricted cubic spline uses five type-7 development-score quantiles at 0.05, 0.275, 0.50, 0.725 and 0.95. The boundary knots determine its origin and scale. A model can specify `score_knots` as a configuration-level mapping from model name to five increasing finite frozen knots. This supports published scores with a separately registered development reference. The package never estimates knots on the external cohort or reduces the number of knots when ties prevent a five-knot fit.

## Readers and evaluation

| Arm | Inputs | Prediction |
| --- | --- | --- |
| Reference | Training target observations | Training mean or class proportions |
| Summary | First k development components | Penalised reader |
| Baseline | Recorded outcome, score spline, provenance indicators | Penalised reader |
| Enriched | Baseline inputs plus the same k components | Penalised reader |

Continuous targets use ridge regression and squared error. Binary targets use penalised logistic regression and Brier loss. Ordered targets use multinomial logistic regression with mean squared cumulative-probability error over the first J − 1 thresholds. Three ordered levels reproduce the two-threshold score in the paper. The order of all saved probabilities follows the declared level order.

Five patient folds are assigned on the external roster before applying target masks. A separate design holds out each whole provenance group. Within every outer training set, three patient folds select the first minimum pooled per-patient validation loss for penalties 10, 1, 0.1 and 0.01. Every training fit standardises its own numerical covariates using population SD (scales below 1e-12 become one). It then appends full, unscaled provenance indicators for the categories present in training. A new provenance group has zero in all those positions. The intercept is unpenalised. Ridge uses alpha = n times the selected penalty. Logistic and multinomial readers use C = 1/(n times the penalty). Missing training classes make the complete comparison unavailable. A failed group deletion leaves the primary point estimate intact and the corresponding interval undefined.

The archived split implementation orders participant keys by a salted SHA-256 digest, collects them into outcome-by-provenance cells in first-appearance order, concatenates these cells and deals consecutive participants to folds round-robin. Inner folds repeat this procedure on the outer training roster. This preserves the recorded split mechanism without requiring the original participant identifiers. `seed` supplies the default salt. Supply the exact previous `fold_salt` to reproduce an existing split. Independent row ordering of the three input tables does not affect estimates. Repeated observations from the same individual need to be reduced to a single observation before analysis.

## Results and influence

Equal-patient risk is the mean held-out loss. Equal-group risk averages the within-group means. Both estimands use the same paired predictions. Incremental gain equals baseline risk minus enriched risk. Its percentage is 100 times the gain divided by baseline risk. Standalone gain compares the reference and summary risks in the same way. A zero reference risk leaves its relative gain undefined.

| Table | Contents |
| --- | --- |
| `risks` | Four risks and standalone/incremental changes by model, layer, target, prefix, outer design and weighting. Includes evaluated sample/group counts, status and, for whole-group holdout, pointwise intervals. |
| `predictions` | Held-out forecasts and losses for all four arms. Ordered class-probability vectors are JSON arrays. Includes keys, outcome, group and outer fold. |
| `fold_roster`, `tuning` | Target-independent outer patient-fold assignment and each selected penalty, its full validation-loss grid, training/evaluation counts, fold and any omitted group. |
| `fixed_influence` | Paired gain after omitting one patient's or one group's stored losses and recalculating the weights. Forecasts stay fixed. |
| `deletions` | Paired gains after omitting an entire group, repeating group-held-out training and retuning all baseline and enriched readers on the remaining groups. |
| `component_map`, `map_diagnostics`, `knots` | Loading, centre and scale by feature/component. Diagnostics report rank and prefix support, development and external counts, missing provenance, and the frozen score knots. |
| `layer_comparisons` | Paired group-weighted incremental gain differences and intervals for declared layer pairs with matching participants, held-out groups and baseline losses. See the paired sensitivities guide. |

For g group deletions, the jackknife standard error is the square root of (g − 1)/g times the sum of squared deviations of the deletion estimates from their mean. The nominal 95% interval is centred on the full-data estimate and uses a Student t multiplier with g − 1 degrees of freedom (manuscript Equations 8–9). For percentage gains, calculate each deletion's percentage first. A complete set of deletion estimates is required. Few groups, overlapping training sets and exploratory selection limit coverage. The manuscript applies no multiplicity or selection adjustment. Patient-fold results and fixed-forecast omissions do not receive group-refit intervals.

## Implementation checks against the study

The primary reading follows manuscript Section 2.3.3, Equations 5–9, Supplementary Methods Q3, Table S6 and the layer comparison in Table S11. The final analysis code resolves details absent from the text, including slope penalties, full indicator coding, split construction, score-knot quantiles, population versus sample scales and native-margin projection. Historical map comparisons included pooled neural PCA and external-cohort or fold-specific PCAs. The package uses the final collection-centred, development-fitted definition. Earlier numerical fallback ladders allowed fewer spline knots. The final manuscript used five. The final-layer margin removal depends on the recorded classifier and must be declared when that boundary applies. A map cannot verify the identity of the supplied model or its layer.

The Q3 tests compare ridge forecasts with an independent library fit, PCA projectors with a correlation eigensystem, and ordinal scores and jackknife limits with direct calculations. Additional tests check held-out-group label leakage, row-order reproducibility, unsupported prefixes, missing classes, scope masks and fixed-forecast influence. A supplementary replay on original archived inputs is described in the verification report. Independent users can run the tests with synthetic inputs alone.
