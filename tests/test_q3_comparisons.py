import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

from biological_model_audit.q3_comparisons import compare_layers
from biological_model_audit.reweight import reweight_q3


def layer_tables():
    keys = dict(model="M", components=3, target="z", design="group")
    risk_rows, saved_rows, deletion_rows = [], [], []
    for layer, percent, refits in [("a", 1.0, [10, 12, 14]), ("b", 3.0, [10, 13, 16])]:
        setting = {**keys, "layer": layer}
        risk_rows.append({**setting, "weighting": "group", "incremental_percent": percent})
        for i, refit in enumerate(refits):
            site = f"c{i}"
            baseline = [1, 3, 5][i]
            saved_rows.append(
                {
                    **setting,
                    "sample_id": f"s{i}",
                    "fold": i,
                    "cohort": site,
                    "baseline_loss": baseline,
                    "enriched_loss": [0.5, 2, 6][i],
                    "reference_loss": 4.0,
                    "summary_loss": 2.0,
                }
            )
            deletion_rows.append(
                {
                    **setting,
                    "weighting": "group",
                    "omitted_group": site,
                    "incremental_percent": refit,
                }
            )
    return dict(
        risks=pd.DataFrame(risk_rows),
        predictions=pd.DataFrame(saved_rows),
        deletions=pd.DataFrame(deletion_rows),
    )


def test_paired_difference_interval_and_order():
    tables = layer_tables()
    tables["deletions"] = tables["deletions"].sample(frac=1, random_state=9)
    result = compare_layers(tables, [dict(model="M", reference="a", comparison="b")]).iloc[0]
    assert result.status == "ok" and result.difference_pp == 2
    # Omission differences are 0, 1, 2, centred at 1.
    se = (4 / 3) ** 0.5
    assert result.jackknife_se_pp == pytest.approx(se)
    assert result.lower_pp == pytest.approx(2 - t.ppf(0.975, 2) * se)
    assert result.upper_pp == pytest.approx(2 + t.ppf(0.975, 2) * se)


def test_unmatched_predictions_and_incomplete_refits():
    pair = [dict(model="M", reference="a", comparison="b")]
    tables = layer_tables()
    tables["deletions"] = tables["deletions"].iloc[:-1]
    result = compare_layers(tables, pair).iloc[0]
    assert result.status == "incomplete_paired_refits" and result.difference_pp == 2
    assert np.isnan(result.lower_pp)
    tables["predictions"].loc[0, "fold"] = 9
    result = compare_layers(tables, pair).iloc[0]
    assert result.status == "unmatched_evaluation" and np.isnan(result.difference_pp)


def test_reweight_fixed_predictions_on_same_recipients():
    predictions = layer_tables()["predictions"]
    recipients = pd.DataFrame(
        {
            "model": ["M", "M"],
            "target": ["z", "z"],
            "components": [3, 3],
            "layer": ["a", "a"],
            "sample_id": ["s0", "s2"],
            "outcome": [1, 1],
        }
    )
    rows = reweight_q3(predictions, recipients, recipient_layer="a")
    result = rows.loc[rows.outcome.eq(1)]
    assert set(result.layer) == {"a", "b"}
    assert set(result.status) == {"ok"} and set(result.n) == {2}
    assert np.allclose(result.incremental_gain, -0.25)
    assert np.allclose(result.incremental_percent, -100 / 12)
    assert np.allclose(result.standalone_percent, 50.0)
    assert set(rows.loc[rows.outcome.eq(0), "status"]) == {"no_supported_recipients"}
    recipients.loc[0, "sample_id"] = "missing"
    assert "missing_recipient_predictions" in set(reweight_q3(predictions, recipients).status)
    with pytest.raises(ValueError, match="one row"):
        reweight_q3(predictions, pd.concat([recipients] * 2))


def test_saved_scores_and_support_require_consistent_subject_metadata():
    saved = layer_tables()["predictions"].assign(outcome=0)
    support = pd.DataFrame(
        [dict(model="M", layer="a", components=3, target="z", sample_id="s0", outcome=1)]
    )
    with pytest.raises(ValueError, match="Inconsistent outcome"):
        reweight_q3(saved, support)
    support["target"] = "unfittable"
    support["outcome"] = 0
    result = reweight_q3(saved, support)
    row = result.loc[result.target.eq("unfittable") & result.outcome.eq(0)].iloc[0]
    assert row.status == "missing_recipient_predictions" and row.n == 1
