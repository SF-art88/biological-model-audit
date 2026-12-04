import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest, ttest_ind

from biological_model_audit import q1
from biological_model_audit._q1_calibration import _qualify


def roster(site, outcome, values):
    return pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(len(site))],
            "cohort": site,
            "outcome": outcome,
            "partition": "external",
            "marker": values,
        }
    )


def config(kind, mode="none", **kwargs):
    return {"targets": [{"name": "marker", "type": kind, "contrast": mode, **kwargs}]}


def test_type7_coverage_and_within_cell_rms():
    frame = roster(
        ["a", "a", "a", "b", None, "b", "b", "a"],
        [1, 1, 1, 1, 1, 1, 0, 1],
        [1, 3, 5, 20, 6, np.nan, 33, 900],
    )
    frame["eligible"] = [1, 1, 1, 1, 1, 1, 0, 1]
    frame.loc[7, "partition"] = "development"
    data = q1.run_q1(frame, config("continuous", scope="eligible"))
    by_group = data["coverage"].set_index("outcome")
    row = by_group.loc[1]
    assert row.n_measured == 5 and row.n_scope == 6 and row.n_measured_cells == 2
    assert row.n_known_provenance == 4 and row.n_unknown_provenance == 1
    assert row.fraction_at_variable_cells == 3 / 4
    assert row.rms == pytest.approx(np.sqrt(8 / 4))
    assert np.isnan(by_group.loc[0, "coverage"])
    dist = data["distributions"].query("outcome == 1").set_index("statistic")["value"]
    assert dist.to_dict() == {"mean": 7.0, "q25": 3, "median": 5, "q75": 6}


def test_exact_standardisation_and_common_patient_crude():
    frame = roster(
        ["a"] * 4 + ["b"] * 8 + ["unsupported", None],
        [1, 1, 1, 0, 1, 1] + [0] * 8,
        [1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
    )
    cfg = {**config("binary", "exact"), "family_size": 3}
    out = q1.run_q1(frame, cfg)
    row = out["contrasts"].iloc[0]
    assert row.n1 == 5 and row.n0 == 7 and row.n_strata == 2
    assert row.crude == pytest.approx(100 * (3 / 5 - 5 / 7))
    assert row.standardised == pytest.approx(100 * (1 / 3 - (2 / 3) * (5 / 6)))
    for ci in out["intervals"].itertuples():
        conf = 1 - ci.alpha / 4
        a1, a0, b1, b0 = [
            binomtest(k, n).proportion_ci(conf, "exact")
            for k, n in [(3, 3), (0, 1), (0, 2), (5, 6)]
        ]
        assert ci.lower == pytest.approx(100 * (a1.low - a0.high + 2 * (b1.low - b0.high)) / 3)
        assert ci.upper == pytest.approx(100 * (a1.high - a0.low + 2 * (b1.high - b0.low)) / 3)


def test_target_specific_platform_and_no_overlap():
    frame = roster(["x"] * 5, [0, 1, 0, 1, 0], [0, 1, 1, 1, 0])
    frame["platform"] = ["a", "a", "b", None, "b"]
    result = q1.run_q1(frame, config("binary", "point", extra_strata=["platform"]))
    assert result["coverage"]["n_measured"].sum() == 5
    contrast = result["contrasts"].iloc[0]
    assert contrast.standardised == 100 and contrast.n0 == contrast.n1 == 1
    assert result["contrast_cells"].weight.tolist() == [1, 0]
    frame["platform"] = frame.outcome
    result = q1.run_q1(frame, config("binary", "exact", extra_strata=["platform"]))
    assert result["contrasts"].iloc[0].status == "no_overlap"
    assert result["intervals"].empty


@pytest.mark.parametrize(
    "family_pass,expected", [(True, "reported"), (False, "withheld_calibration")]
)
def test_welch_agrees_with_two_sample_reference_and_respects_gate(
    monkeypatch, family_pass, expected
):
    def completed_screen(counts, alphas, seed):
        np.testing.assert_equal(counts, [[3, 4]])
        return pd.DataFrame({"alpha": list(alphas), "passed": [True, family_pass]})

    monkeypatch.setattr(q1, "_qualify", completed_screen)
    a, b = [0.2, 0.5, -0.4], [2, 7, 1, 8]
    frame = roster(["x"] * 7, [1] * 3 + [0] * 4, a + b)
    out = q1.run_q1(frame, {**config("continuous", "welch"), "family_size": 3})
    ref = ttest_ind(a, b, equal_var=False)
    low, high = ref.confidence_interval()
    nominal, adjusted = list(out["intervals"].itertuples())
    assert nominal.lower == pytest.approx(low)
    assert nominal.upper == pytest.approx(high)
    assert nominal.degrees_of_freedom == pytest.approx(ref.df)
    assert adjusted.status == expected
    if not family_pass:
        assert np.isnan(adjusted.lower) and np.isnan(adjusted.upper)


def test_constant_and_sparse_continuous_cells():
    frame = roster(["x"] * 4 + ["y"] * 2, [1, 1, 0, 0, 1, 0], [3, 3, 1, 1, 8, 9])
    data = q1.run_q1(frame, config("continuous", "welch"))
    assert data["contrasts"].iloc[0].standardised == 2
    assert data["intervals"].iloc[0].status == "refused_zero_or_nonfinite_variance"
    assert data["calibration"].empty


def test_seeded_calibration_and_simultaneous_mc_bounds():
    counts = np.array([[2, 5], [7, 3]])
    alphas = (0.05, 0.05 / 3)
    first = _qualify(counts, alphas, seed=67, replicates=20)
    pd.testing.assert_frame_equal(first, _qualify(counts, alphas, seed=67, replicates=20))
    assert len(first) == 26 and first.attempts.eq(20).all() and first.refusals.eq(0).all()
    for row in first.itertuples():
        reference = binomtest(row.misses, 20).proportion_ci(1 - 0.05 / 26, "exact")
        assert row.mc_upper == pytest.approx(reference.high)
        assert row.mc_lower == pytest.approx(reference.low)


def test_nominal_zero_count_and_explicit_ordinal_levels():
    frame = roster(["s"] * 5, [0, 0, 1, 1, 1], ["a", "b", "a", "a", None])
    result = q1.run_q1(frame, config("nominal", levels=["a", "b", "c"]))
    subset = result["distributions"].query("outcome == 1 and statistic == 'count'")
    assert dict(zip(subset.level, subset.value, strict=True)) == {"a": 2, "b": 0, "c": 0}
    frame.marker = [1, 3, 2, 3, 2]
    assert q1.run_q1(frame, config("ordinal", levels=[1, 2, 3]))["intervals"].empty
    with pytest.raises(ValueError, match="outside declared"):
        q1.run_q1(frame, config("ordinal", levels=[1, 2]))


def test_binary_text_levels_preserve_labels_and_orient_contrast():
    frame = roster(["site"] * 5, [0, 0, 1, 1, 1], ["absent", "present", "present", "present", None])
    result = q1.run_q1(frame, config("binary", "exact", levels=["absent", "present"]))
    numeric = frame.assign(marker=frame.marker.map({"absent": 0, "present": 1}))
    reference = q1.run_q1(numeric, config("binary", "exact"))
    pd.testing.assert_frame_equal(result["intervals"], reference["intervals"])
    assert result["contrasts"].iloc[0].standardised == 50
    assert result["contrasts"].iloc[0].event_level == "present"
    counts = result["distributions"].query("outcome == 1 and statistic == 'count'")
    assert dict(zip(counts.level, counts.value, strict=True)) == {"absent": 0, "present": 2}
    reverse = q1.run_q1(frame, config("binary", "exact", levels=["present", "absent"]))
    assert reverse["contrasts"].iloc[0].standardised == -50
    assert reverse["contrasts"].iloc[0].event_level == "absent"
    assert reverse["intervals"].iloc[0].lower == pytest.approx(-result["intervals"].iloc[0].upper)


def test_ordinal_text_labels_keep_prespecified_unobserved_category():
    frame = roster(["site"] * 3, [1, 1, 1], ["high", "high", "low"])
    result = q1.run_q1(frame, config("ordinal", levels=["low", "medium", "high"], codes=[1, 3, 9]))
    counts = result["distributions"].query("outcome == 1 and statistic == 'count'")
    assert counts.level.tolist() == ["low", "medium", "high"]
    assert counts.value.tolist() == [1, 0, 2]
    with pytest.raises(ValueError, match="outside declared"):
        q1.run_q1(frame, config("ordinal", levels=["low", "medium"]))


@pytest.mark.parametrize(
    "kind,value,msg", [("binary", 2, "binary"), ("continuous", np.inf, "nonfinite")]
)
def test_invalid_values(kind, value, msg):
    frame = roster(["s"] * 3, [0, 0, 1], [0, 1, value])
    with pytest.raises(ValueError, match=msg):
        q1.run_q1(frame, config(kind))


def test_invalid_scope_duplicate_keys_and_family_size():
    frame = roster(["s"] * 3, [1, 0, 1], [0, 1, 1])
    frame["eligible"] = [True, None, False]
    with pytest.raises(ValueError, match="scope"):
        q1.run_q1(frame, config("binary", scope="eligible"))
    frame["another"] = frame.marker
    with pytest.raises(ValueError, match="family_size"):
        q1.run_q1(
            frame,
            {
                "targets": [
                    *config("binary", "exact")["targets"],
                    {"name": "another", "type": "binary", "contrast": "exact"},
                ],
                "family_size": 1,
            },
        )
    frame.loc[0, "sample_id"] = frame.loc[1, "sample_id"]
    with pytest.raises(ValueError, match="duplicate"):
        q1.run_q1(frame, config("binary"))
