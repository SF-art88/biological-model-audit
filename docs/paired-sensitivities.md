# Comparisons on matched patients

### Representation layers

Supplementary Tables S6 and S11 compare incremental gain on the same samples and group holdouts, with equal total weight per provenance group. Specify an ordered layer pair in the Q3 options, for example `"layer_pairs": [{"model":"model_a","reference":"final","comparison":"upstream"}]`. The `layer_comparisons` table reports comparison minus reference in percentage points. Its point estimate uses the full-data gains. For each omitted group, subtract the two gains after retuning and refitting. With $g$ groups and paired deletion differences $d_s$, the jackknife standard error is $[(g-1)\sum_s(d_s-\bar d)^2/g]^{1/2}$. The pointwise interval uses a two-sided 95% Student quantile with $g-1$ degrees of freedom.

The calculation requires matching sample identifiers, group labels, outer folds and baseline losses. An unmatched evaluation yields no paired estimate. Missing or failed deletion fits preclude the interval and leave a defined full-data contrast available.

### Saved reader losses among eligible recipients

Figure S2 and Table S11 evaluate Q3 readers in the subset with supported Q4 edits. Pass the Q3 held-out losses and Q4 recipient table from the same analysis. Each eligible recipient has equal weight within its recorded outcome. The gain is the difference of mean paired losses. Its percentage uses the mean baseline loss on **the same recipients**. The default uses the group-holdout predictions. The training scheme and frozen predictions are identical to those used for the full audit.

```python
from biological_model_audit.reweight import reweight_q3

eligible_risks = reweight_q3(q3["predictions"], q4["recipients"])
```

By default model, layer, component count and target match across tables. Supply `recipient_layer="upstream"` to evaluate all available Q3 layers on the same upstream Q4 recipient set. A missing supported recipient's held-out loss makes the estimate unavailable. A zero baseline loss leaves the percentage undefined. The smaller group answers a different population question and the resulting contrast is descriptive.

### Donor restrictions and alternative banks

Supplementary Table S8 uses two comparisons. The first changes donor eligibility. An extra matching field requires equal, measured donor and recipient values. The range restriction uses the edit's precomputed Boolean `in_range` indicator. Each recipient must retain both banks after the restriction. The original and restricted results use those **same recipients**. The second comparison regroups the **same directed pairs** according to a different measured binary variable. Both bank definitions must have support within each retained recipient.

```python
from biological_model_audit.q4_sensitivity import bank_sensitivity

restricted = bank_sensitivity(
    metadata,
    predictions,
    edits,
    target="binary_target",
    match="matching_variable",
    require_in_range=True,
)
relabeled = bank_sensitivity(
    metadata,
    predictions,
    edits,
    target="binary_target",
    alternate_target="other_binary_target",
)
```

Here `edits` is the complete, precomputed Q4 edit table. Default target levels are 0 and 1. Set `levels` and `alternate_levels` to give another explicit bank order. Use `scope_column` for a prespecified target population. Each comparison reports patient, group, donor and pair counts. `contrast` is the mean bank-0 minus bank-1 difference. `contrast_magnitude` is the magnitude of that signed mean. `absolute_contrast` averages the absolute recipient-specific bank differences. `absolute_change` instead averages absolute movement from each recipient's original probability, with equal total weight for both banks. Multiply these probability-scale measures by 100 to express percentage points. Changes in Brier loss are on the squared-probability scale.
