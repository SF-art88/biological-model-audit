import numpy as np
import pandas as pd
import pytest

from biological_model_audit.donor_readers import donor_covariate_audit, held_site_readers


def panel():
    rng = np.random.default_rng(873)
    rows = []
    for site in range(3):
        for bank in range(2):
            for j in range(5):
                a, b = rng.uniform(-1, 1, 2)
                rows.append(
                    dict(
                        sample_id=f"r{site}",
                        donor_id=f"d{site}_{bank}_{j}",
                        cohort=site,
                        bank=bank,
                        a=a,
                        b=b,
                        weight=(j + 1) / 90,
                        edited_score=0.4 + 0.1 * bank + 0.08 * a - 0.03 * b,
                    )
                )
    return pd.DataFrame(rows)


def test_weighted_held_site_coefficients_and_site_contributions():
    frame = panel()
    frame.loc[0, "b"] = np.nan
    tables = held_site_readers(frame, ["a"], ["b"])
    risks = tables["risk"]
    pooled = risks[risks.scope == "pooled"].iloc[0]
    assert pooled.pairs == len(frame) - 1
    assert pooled.retained_weight == pytest.approx(frame.weight.iloc[1:].sum())
    assert pooled.joint_mse < 1e-28 and pooled.baseline_mse > 0
    assert pooled.gain_pct == pytest.approx(100)
    assert risks.loc[risks.scope == "cohort", "pooled_gain_contribution_pp"].sum() == pytest.approx(
        100
    )
    joint = tables["coefficients"].query("reader == 'joint'")
    np.testing.assert_allclose(joint.loc[joint.covariate == "a", "coefficient"], 0.08)
    np.testing.assert_allclose(joint.loc[joint.covariate == "b", "coefficient"], -0.03)


def test_constant_bank_responses_and_singular_donor_reader():
    frame = panel()
    frame["edited_score"] = 0.23 + 0.13 * frame.bank
    risks = held_site_readers(frame, ["a"], ["b"])["risk"]
    assert (risks.joint_mse == 0).all() and risks.gain_pct.isna().all()
    with pytest.raises(ValueError, match="rank-deficient"):
        held_site_readers(frame.assign(b=frame.a), ["a"], ["b"])


def test_reject_cross_site_subject():
    frame = panel()
    frame.loc[1, "donor_id"] = frame.donor_id.iloc[-1]
    with pytest.raises(ValueError, match="multiple provenance"):
        held_site_readers(frame, ["a"], ["b"])


def test_panel_selection_preserves_weight_before_screening():
    ids = np.arange(12)
    meta = pd.DataFrame(
        {
            "sample_id": ids,
            "partition": "external",
            "outcome": 1,
            "cohort": ids // 6,
            "marker": ids % 2,
            "a": ids**2,
            "b": (ids + 1) ** 3,
            "eligible": ids != 1,
        }
    )
    pairs = pd.DataFrame(
        [
            dict(model="m", layer="z", components=3, sample_id=i, donor_id=j, edited_score=0.5)
            for i in ids
            for j in ids
            if i != j and i // 6 == j // 6
        ]
    )
    design = dict(
        bank_target="marker", outcome=1, baseline=["a"], added=["b"], donor_scope="eligible"
    )
    target = [{"name": "marker", "type": "binary"}]
    result = donor_covariate_audit(meta, pairs, target, design)
    # Recipient 0 originally has three bank-1 donors, now only two retain measurements.
    retained = result["donor_predictions"].query("sample_id == 0 and bank == 1")
    assert len(retained) == 2
    assert all(retained.weight == 1 / (12 * 2 * 3))
    assert result["donor_support"].retained_weight.iat[0] < 1
    same = donor_covariate_audit(
        meta.assign(extra=np.where(meta.eligible, 1, np.nan)),
        pairs,
        target,
        {**design, "complete_case": ["extra"]},
    )
    pd.testing.assert_frame_equal(result["donor_risk"], same["donor_risk"])
    unavailable = donor_covariate_audit(meta.assign(eligible=False), pairs, target, design)
    assert "two or more sites" in unavailable["donor_support"].status.iat[0]
