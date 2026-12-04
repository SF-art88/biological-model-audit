"""Finite-roster Q4 reference calculations and frozen-suffix qualification."""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from biological_model_audit.q4 import (
    ComponentMap,
    component_map_from_table,
    generate_edits,
    run_q4,
    validate_pairs,
)


def roster():
    meta = pd.DataFrame(
        {
            "sample_id": list("abcdefg"),
            "cohort": ["u"] * 4 + ["v"] * 3,
            "outcome": [1] * 7,
            "partition": ["external"] * 7,
            "bank": [0, 0, 1, 1, 0, 1, 1],
            "measure": [1, 2, 4, 7, 0, 2, 5],
            "rank": [1, 2, 3, 1, 1, 2, 2],
        }
    )
    features = pd.DataFrame(
        {"sample_id": meta.sample_id, "x": meta.measure, "y": np.arange(1, 8) * 0.4}
    )
    other = meta.set_index("sample_id").bank

    def head(x, ids):
        return (x[:, 0] + 2 * x[:, 1] + other.loc[ids].to_numpy() + 1) / 20

    predictions = pd.DataFrame(
        dict(
            sample_id=meta.sample_id,
            model="M",
            probability=head(features[["x", "y"]].to_numpy(), meta.sample_id),
        )
    )
    mapping = ComponentMap(["x", "y"], [0, 0], [1, 1], [[1, 0]])
    return meta, predictions, features, mapping, head


def edges(meta, prediction, features, mapping, head):
    return generate_edits(
        meta, prediction, features, mapping, head, model="M", layer="B", input_dtype="float64"
    )["pairs"]


def evaluate(meta, prediction, pairs, **kwargs):
    targets = [
        {"name": "bank", "type": "binary"},
        {"name": "measure", "type": "continuous", "slope_unit": 10},
        {"name": "rank", "type": "ordinal", "levels": [1, 2, 3]},
    ]
    return run_q4(meta, prediction, {"targets": targets, **kwargs}, edits=pairs)


def test_oblique_lift_with_offset_and_nonunit_scaling():
    m = ComponentMap(["a", "b"], [2, -3], [2, 4], [[1, 1]], [7], [[1], [0]])
    recipient = np.array([5, 2])
    donor = np.array([3, 12])
    edited = m.replace(recipient, m.summary(recipient), m.summary(donor))
    np.testing.assert_allclose(edited, [8, 2])
    np.testing.assert_allclose(m.summary(edited), m.summary(donor))
    np.testing.assert_allclose(m.complement(edited), m.complement(recipient))
    assert m.affine_margin_diagnostics([0, 1]).exact_zero.all()
    assert not m.affine_margin_diagnostics([1e-16, 1]).exact_zero.any()


def test_map_from_q3_table_and_minimum_norm_lift():
    table = pd.DataFrame(
        dict(feature=["b", "a"], component=[1, 1], loading=[1, 1], center=[2, 1], scale=[1, 2])
    )
    m = component_map_from_table(table)
    assert m.feature_names == ("b", "a")
    np.testing.assert_allclose(m.right_inverse, [[0.5], [0.5]])
    with pytest.raises(ValueError, match="full row rank"):
        ComponentMap(["x", "y"], [0, 0], [1, 1], [[1, 1], [2, 2]])
    with pytest.raises(ValueError, match="lift"):
        ComponentMap(["x", "y"], [0, 0], [1, 1], [[1, 0]], right_inverse=[[0], [1]])
    with pytest.raises(ValueError, match="positive"):
        ComponentMap(["x"], [0], [0], [[1]])


def test_native_replay_and_boundaries():
    meta, pred, feature, mapping, head = roster()
    dev = meta.iloc[:2].copy().assign(sample_id=["d0", "d1"], partition="development")
    records = generate_edits(
        pd.concat([meta, dev]),
        pred,
        pd.concat([feature, pd.DataFrame(dict(sample_id=["d0", "d1"], x=[1, 5], y=[0, 3]))]),
        mapping,
        head,
        model="M",
        layer="B",
        input_dtype="float32",
        batch_size=2,
        nonnegative=True,
    )
    pairs = records["pairs"]
    assert len(pairs) == 18
    assert records["replay"].in_range.sum() == 5
    assert pairs.nonnegative.all()
    assert set(pairs.in_range) == {True, False}
    assert records["diagnostics"].development_rows.item() == 2
    assert pairs.native_complement_residual.max() < 2e-7
    assert pairs.native_complement_residual.max() > 0
    assert pairs.summary_residual.max() == 0
    for r in pairs.itertuples():
        recipient = feature.set_index("sample_id").loc[r.sample_id]
        donor = feature.set_index("sample_id").loc[r.donor_id]
        expected = head(np.array([[donor.x, recipient.y]]), [r.sample_id])
        assert r.edited_score == pytest.approx(expected[0], abs=1e-7)
    with pytest.raises(ValueError, match="disagree"):
        edges(meta, pred.assign(probability=pred.probability + 0.05), feature, mapping, head)
    with pytest.raises(ValueError, match="probability"):
        edges(meta, pred, feature, mapping, lambda x, ids: np.full(len(x), np.inf))


def test_endpoints_against_independent_bank_means_and_ols():
    meta, pred, feat, mapping, head = roster()
    pairs = edges(meta, pred, feat, mapping, head)
    result = evaluate(meta, pred, pairs)
    b = result["summary"].query("target == 'bank' and outcome == 1").iloc[0]
    assert b.recipients == 6
    idx = meta.set_index("sample_id")
    baseline = pred.set_index("sample_id").probability
    comparisons = []
    for ident, group in pairs.groupby("sample_id"):
        bank = idx.loc[group.donor_id, "bank"].to_numpy()
        if set(bank) != {0, 1}:
            continue
        h = group.edited_score.to_numpy()
        original = baseline.loc[ident]
        diff = h[bank == 0].mean() - h[bank == 1].mean()
        comparisons.append(
            [
                diff,
                abs(diff),
                np.mean([np.abs(h[bank == k] - original).mean() for k in [0, 1]]),
                *[np.mean((h[bank == k] - 1) ** 2 - (original - 1) ** 2) for k in [0, 1]],
            ]
        )
    metrics = ["contrast", "absolute_contrast", "absolute_change", "brier_bank0", "brier_bank1"]
    np.testing.assert_allclose(b[metrics].to_numpy(dtype=float), np.mean(comparisons, axis=0))
    assert abs(b.contrast) <= b.absolute_contrast + 1e-14 <= 2 * b.absolute_change + 2e-14
    slopes = []
    for _, group in pairs.groupby("sample_id"):
        x = idx.loc[group.donor_id, "measure"]
        slopes.append(np.polyfit(x, group.edited_score, 1)[0] * 10)
    c = result["summary"].query("target == 'measure' and outcome == 1").iloc[0]
    assert c.slope == pytest.approx(np.mean(slopes))
    assert c.slope == pytest.approx(0.5)
    ordinal = result["summary"].query("target == 'rank' and outcome == 1").iloc[0]
    assert ordinal.status == "support_only" and ordinal.recipients == 2
    assert np.isnan(ordinal.contrast)
    trial = (
        result["omissions"]
        .query("target == 'bank' and outcome == 1 and omission == 'person' and omitted == 'e'")
        .iloc[0]
    )
    assert trial.recipients == 4 and trial.pairs == 12
    omitted = meta.loc[meta.sample_id != "e"]
    p0 = pred.loc[pred.sample_id != "e"]
    new = edges(omitted, p0, feat.loc[feat.sample_id != "e"], mapping, head)
    refit = evaluate(omitted, p0, new, omissions=[])["summary"].query(
        "outcome == 1 and target == 'bank'"
    )
    assert trial.contrast == pytest.approx(refit.contrast.item())


def test_identity_exact_and_coverage_with_scope():
    meta, pred, feat, mapping, head = roster()
    meta["in_scope"] = [True, True, True, True, False, False, False]
    idx = pred.set_index("sample_id").probability
    pairs = edges(meta, pred, feat, mapping, head)
    pairs["edited_score"] = pairs.sample_id.map(idx)
    cfg = {"targets": [{"name": "bank", "type": "binary", "scope": "in_scope"}]}
    summary = run_q4(meta, pred, cfg, edits=pairs)["summary"].query("outcome == 1").iloc[0]
    assert summary.contrast == summary.absolute_change == summary.brier_bank1 == 0
    assert summary.recipients == 4 and summary.pairs == 12
    assert summary.donors_bank0 == summary.donors_bank1 == 2


def test_roundoff_only_continuous_variation_is_ineligible():
    meta, pred, feat, mapping, head = roster()
    pairs = edges(meta, pred, feat, mapping, head)
    meta["measure"] = 1.0 + np.arange(len(meta)) * np.finfo(float).eps
    row = (
        evaluate(meta, pred, pairs)["summary"].query("outcome == 1 and target == 'measure'").iloc[0]
    )
    assert row.status == "insufficient_donors" and np.isnan(row.slope)


@pytest.mark.parametrize(
    "problem", ["duplicate", "absent", "self", "cross_site", "cross_outcome", "bad_probability"]
)
def test_edit_table_validation(problem):
    meta, pred, feat, mapping, head = roster()
    pairs = edges(meta, pred, feat, mapping, head)
    if problem == "duplicate":
        pairs = pd.concat([pairs, pairs.iloc[:1]])
    elif problem == "absent":
        pairs = pairs.iloc[1:]
    elif problem == "self":
        pairs.loc[0, "donor_id"] = pairs.loc[0, "sample_id"]
    elif problem == "cross_site":
        pairs.loc[0, "donor_id"] = "f"
    elif problem == "cross_outcome":
        meta.loc[meta.sample_id == "b", "outcome"] = 0
    else:
        pairs.loc[0, "edited_score"] = 1.1
    with pytest.raises(ValueError):
        validate_pairs(meta, pred, pairs)


def test_native_workflow_invariant_to_sample_order():
    meta, pred, feat, mapping, head = roster()
    a = evaluate(meta, pred, edges(meta, pred, feat, mapping, head), omissions=[])["summary"]
    m = meta.sample(frac=1, random_state=18)
    pairs = edges(
        m, pred.sample(frac=1, random_state=7), feat.sample(frac=1, random_state=5), mapping, head
    )
    expected = {
        pair for _, group in meta.groupby("cohort") for pair in permutations(group.sample_id, 2)
    }
    assert set(zip(pairs.sample_id, pairs.donor_id)) == expected
    b = evaluate(m, pred, pairs, omissions=[])["summary"]
    pd.testing.assert_frame_equal(a, b, atol=1e-14, rtol=1e-14)


def test_empty_graph_and_explicit_settings():
    meta, pred, feat, mapping, head = roster()
    meta["cohort"] = meta.sample_id
    pairs = edges(meta, pred, feat, mapping, head)
    assert pairs.empty
    settings = [{"model": "M", "layer": "B", "components": 1}]
    result = evaluate(meta, pred, pairs, settings=settings)
    assert result["summary"].recipients.eq(0).all()
    assert result["omission_ranges"].empty
    assert result["summary"].slope.isna().all()
    with pytest.raises(ValueError, match="Declare settings"):
        evaluate(meta, pred, pairs)
    with pytest.raises(ValueError, match="component counts"):
        evaluate(meta, pred, pairs, settings=[dict(model="M", layer="B", components=2.5)])


def test_omission_ranges_use_defined_results():
    meta, pred, feat, mapping, head = roster()
    result = evaluate(meta, pred, edges(meta, pred, feat, mapping, head))
    d = result["omissions"].query("target == 'bank' and outcome == 1 and omission == 'person'")
    ranges = (
        result["omission_ranges"]
        .query(
            "target == 'bank' and outcome == 1 and omission == 'person' and metric == 'contrast'"
        )
        .iloc[0]
    )
    assert ranges.trials == 7 and ranges.defined == len(d.contrast.dropna())
    assert ranges.minimum == pytest.approx(d.contrast.min())
    assert ranges.max_abs_influence == pytest.approx((d.contrast - ranges.full).abs().max())


def test_native_paired_loss_uses_replayed_unedited_probability():
    meta, pred, features, mapping, _ = roster()

    def invariant(x, ids):
        return 0.2 + x[:, 1] * 0.1

    benchmark = invariant(features[["x", "y"]].to_numpy(), meta.sample_id)
    pred["probability"] = benchmark + 1e-9
    pairs = edges(meta, pred, features, mapping, invariant)
    result = (
        evaluate(meta, pred, pairs, omissions=[])["summary"]
        .query("outcome == 1 and target == 'bank'")
        .iloc[0]
    )
    assert result.absolute_change == result.brier_bank0 == result.brier_bank1 == 0
    with pytest.raises(ValueError, match="independent benchmark"):
        validate_pairs(meta, pred, pairs.assign(original_probability=0.5))


def test_unknown_provenance_excluded_from_edits_and_counted_per_target():
    meta, pred, features, mapping, head = roster()
    reference = edges(meta, pred, features, mapping, head)
    unknown = meta.iloc[:1].assign(sample_id="unknown", cohort=pd.NA, bank=np.nan)
    augmented = pd.concat([meta, unknown], ignore_index=True)
    score_only = pd.concat(
        [pred, pd.DataFrame({"model": ["M"], "sample_id": ["unknown"], "probability": [np.nan]})]
    )
    result = generate_edits(
        augmented, score_only, features, mapping, head, model="M", layer="B", input_dtype="float64"
    )
    assert result["diagnostics"].excluded_unknown_provenance.item() == 1
    assert "unknown" not in result["replay"].sample_id.tolist()
    pd.testing.assert_frame_equal(result["pairs"], reference)
    # The full metadata roster may also be paired with a Q4-only frozen output table.
    full = evaluate(augmented, pred, result["pairs"], omissions=[])["summary"]
    valid = evaluate(meta, pred, reference, omissions=[])["summary"]
    pd.testing.assert_frame_equal(
        full.drop(columns="excluded_unknown_provenance"),
        valid.drop(columns="excluded_unknown_provenance"),
    )
    excluded = full.query("outcome == 1").set_index("target").excluded_unknown_provenance
    assert excluded.to_dict() == {"bank": 0, "measure": 1, "rank": 1}
    for role in ["sample_id", "donor_id"]:
        broken = reference.copy()
        broken.loc[0, role] = "unknown"
        with pytest.raises(ValueError, match="recorded provenance"):
            validate_pairs(augmented, pred, broken)
    with pytest.raises(ValueError, match="frozen probability"):
        validate_pairs(augmented, pred.iloc[1:], reference)


def test_no_recorded_sites_gives_empty_graph_and_explicit_support():
    meta, pred, features, mapping, head = roster()
    meta["cohort"] = None
    result = generate_edits(
        meta,
        pred.iloc[:0],
        features.iloc[:0],
        mapping,
        head,
        model="M",
        layer="B",
        input_dtype="float64",
    )
    assert result["diagnostics"].excluded_unknown_provenance.item() == len(meta)
    assert result["replay"].empty and result["pairs"].empty
    config = [dict(model="M", layer="B", components=1)]
    output = evaluate(meta, pred.iloc[:0], result["pairs"], settings=config)["summary"]
    assert output.query("outcome == 1").status.eq("no_measured_with_known_provenance").all()
    assert output.query("outcome == 1").excluded_unknown_provenance.eq(len(meta)).all()
