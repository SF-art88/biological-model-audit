import json

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import t
from sklearn.linear_model import Ridge

from biological_model_audit.q3 import jackknife_interval, run_q3
from biological_model_audit.q3_maps import fit_component_map, score_basis
from biological_model_audit.q3_readers import fold_inputs, predict_penalties, proper_loss


def sample_data():
    rng = np.random.default_rng(71)
    n_dev, n_audit = 26, 30
    n = n_dev + n_audit
    ids = [f"s{i:03d}" for i in range(n)]
    x = rng.normal(size=(n, 5))
    groups = ["d0", "d1"] * 13 + ["s0"] * 8 + ["s1"] * 10 + ["s2"] * 12
    metadata = pd.DataFrame(
        {
            "sample_id": ids,
            "cohort": groups,
            "outcome": np.arange(n) % 2,
            "partition": ["development"] * n_dev + ["external"] * n_audit,
            "target": x[:, 2] + 0.15 * rng.normal(size=n),
        }
    )
    pred = pd.DataFrame({"sample_id": ids, "model": "m", "score": x[:, 0] - x[:, 1]})
    rep = pd.DataFrame(x, columns=list("abcde")).assign(sample_id=ids, model="m", layer="z")
    config = {
        "components": [3],
        "maps": [{"model": "m", "layer": "z", "mode": "within_collection"}],
        "targets": [{"name": "target", "type": "continuous"}],
        "seed": 19,
    }
    return metadata, pred, rep, config


def test_map_with_margin_and_collection_offsets():
    x = pd.DataFrame([[1, -2, 10], [3, 2, 10], [3, 8, -8], [1, 12, -8]], columns=list("abc"))
    g = np.array(["x", "x", "y", "y"])
    m = fit_component_map(x, g, "within_collection", {"a": 2, "b": 0, "c": 0})
    assert m.rank == 1
    assert_allclose(m.loadings[:, 0], [0, 1, 0], atol=1e-12)
    assert_allclose(m.transform(x.to_numpy(), 1)[:, 0], x.b - x.b.mean())
    with pytest.raises(ValueError, match="identifiable"):
        m.transform(x.to_numpy(), 2)


def test_scaled_pca_is_correlation_matrix_pca():
    _, _, rep, _ = sample_data()
    x = rep.loc[:25, list("abcde")]
    m = fit_component_map(x, np.zeros(len(x)), "pooled_scaled")
    e, v = np.linalg.eigh(x.corr())
    assert_allclose(m.scale, x.std(ddof=1))
    assert_allclose(m.loadings[:, :3] @ m.loadings[:, :3].T, v[:, -3:] @ v[:, -3:].T)
    assert_allclose(m.singular_values**2 / (len(x) - 1), e[::-1])
    with pytest.raises(ValueError, match="positive finite"):
        fit_component_map(x.assign(a=1.0), np.zeros(len(x)), "pooled_scaled")


def test_frozen_restricted_cubic_basis_and_linear_tails():
    knots = np.arange(5.0)
    x = np.array([-3.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    out = score_basis(x, knots)
    assert_allclose(out[:, 0], (x - 2) / 4)
    assert_allclose(out[:2, 1:], 0)
    assert_allclose(out[3, 1:], [0.125, 1 / 64, 0])
    assert_allclose(out[-1] - out[-2], out[-2] - out[-3])
    with pytest.raises(ValueError, match="five distinct"):
        score_basis(x, [1, 2, 2, 3, 4])


def test_ridge_and_indicator_encoding_match_reference():
    x = np.array([[2.0], [3.0], [7.0], [9.0], [18.0]])
    y = np.array([1.0, 2.0, -1.0, -1.0])
    a, b = fold_inputs(x, np.array(["a", "a", "b", "b", "c"]), np.arange(4), np.array([4]), True)
    assert_allclose(a[:, 0].mean(), 0, atol=1e-15)
    assert_allclose(a[:, 0].std(), 1)
    assert_array_equal(b[0, 1:], [0, 0])
    for p, fitted in zip(
        [10.0, 1.0, 0.1, 0.01],
        predict_penalties(a, b, y, "continuous", 0, np.array([10.0, 1.0, 0.1, 0.01])),
    ):
        reference = Ridge(alpha=p * len(y)).fit(a, y).predict(b)
        assert_allclose(fitted[:, 0], reference, atol=1e-12)


def test_classification_loss_and_intercept_reference():
    probabilities = np.array([[0.3, 0.4, 0.3], [0.1, 0.2, 0.7]])
    assert_allclose(
        proper_loss(probabilities, np.array([1, 2]), "ordinal"),
        [(0.3**2 + (0.7 - 1) ** 2) / 2, (0.1**2 + 0.3**2) / 2],
    )
    assert_allclose(
        proper_loss(np.array([[0.7, 0.3], [0.2, 0.8]]), np.array([0, 1]), "binary"), [0.09, 0.04]
    )
    for kind, y in [("ordinal", [0, 1, 2, 2, 2]), ("binary", [1, 1, 0, 1, 1])]:
        yp = np.array(y)
        pred = predict_penalties(
            np.ones((5, 1)), np.ones((2, 1)), yp, kind, len(set(y)), np.array([1.0])
        )[0]
        assert_allclose(pred[0], np.bincount(yp) / len(yp), atol=1e-6)


def test_jackknife_uses_full_point_and_all_refits():
    se, low, high = jackknife_interval(1.5, np.array([1.0, 2.0, 3.0]))
    expected = np.sqrt(2 / 3 * 2)
    assert_allclose(
        [se, low, high],
        [expected, 1.5 - t.ppf(0.975, 2) * expected, 1.5 + t.ppf(0.975, 2) * expected],
    )
    assert np.isnan(jackknife_interval(1.0, np.array([1.0, np.nan]))).all()


def test_end_to_end_risks_refits_and_intersections():
    metadata, pred, rep, config = sample_data()
    metadata["in_scope"] = True
    metadata.loc[[28, 29], "in_scope"] = False
    metadata.loc[27, "target"] = np.nan
    config["targets"][0]["scope"] = "in_scope"
    out = run_q3(metadata, pred, rep, config)
    risk = out["risks"].set_index(["design", "weighting"])
    assert risk.status.eq("ok").all()
    assert risk.n.eq(27).all()
    assert risk.loc[("group", "group"), "successful_refits"] == 3
    records = out["predictions"].loc[lambda f: f.design.eq("group")]
    expected = records.groupby("cohort")[["baseline_loss", "enriched_loss"]].mean().mean()
    assert_allclose(
        risk.loc[("group", "group"), "incremental_gain"], expected.iloc[0] - expected.iloc[1]
    )
    observed = metadata.set_index("sample_id").target.loc[records.sample_id].to_numpy()
    assert_allclose(records.baseline_loss, (observed - records.baseline_prediction) ** 2)
    assert records.groupby("cohort").fold.nunique().eq(1).all()
    omitted = out["fixed_influence"].query(
        "design=='group' and weighting=='group' and unit=='group'"
    )
    for row in omitted.itertuples():
        rest = records.loc[records.cohort.ne(row.omitted)]
        assert_allclose(
            row.incremental_gain,
            (rest.baseline_loss - rest.enriched_loss).groupby(rest.cohort).mean().mean(),
        )
    for frame in (metadata, pred, rep):
        frame.sort_values("sample_id", ascending=False, inplace=True)
    again = run_q3(metadata, pred, rep, config)
    pd.testing.assert_frame_equal(out["risks"], again["risks"])


def test_held_out_site_labels_cannot_train_own_reader():
    metadata, pred, rep, config = sample_data()
    original = run_q3(metadata, pred, rep, config)
    metadata.loc[metadata.cohort.eq("s1"), "target"] += 1000
    modified = run_q3(metadata, pred, rep, config)
    for out in (original, modified):
        out["p"] = out["predictions"].query("design=='group' and cohort=='s1'")
    for arm in ("reference", "summary", "baseline", "enriched"):
        assert_allclose(original["p"][arm + "_prediction"], modified["p"][arm + "_prediction"])
    pd.testing.assert_frame_equal(original["component_map"], modified["component_map"])
    pd.testing.assert_frame_equal(original["knots"], modified["knots"])


def test_ordinal_and_binary_heldout_forecasts_have_declared_class_order():
    metadata, pred, rep, config = sample_data()
    levels = ["low", "intermediate", "high"]
    metadata["grade"] = np.resize(levels, len(metadata))
    metadata["binary"] = np.resize(["no", "yes"], len(metadata))
    config["targets"] = [
        {"name": "grade", "type": "ordinal", "levels": levels},
        {"name": "binary", "type": "binary", "levels": ["no", "yes"]},
    ]
    out = run_q3(metadata, pred, rep, config)
    assert out["risks"].status.eq("ok").all()
    p = out["predictions"]
    o = p.query("target=='grade' and design=='group'")
    y = metadata.set_index("sample_id").grade.loc[o.sample_id].map(dict(zip(levels, range(3))))
    probs = np.stack(o.enriched_prediction.map(json.loads))
    assert_allclose(probs.sum(axis=1), 1)
    expected = ((probs[:, 0] - (y == 0)) ** 2 + (1 - probs[:, 2] - (y <= 1)) ** 2) / 2
    assert_allclose(o.enriched_loss, expected)
    b = p.query("target=='binary' and design=='group'")
    obs = metadata.set_index("sample_id").binary.loc[b.sample_id].eq("yes").to_numpy()
    assert_allclose(b.enriched_loss, np.square(b.enriched_prediction.to_numpy(float) - obs))


def test_sparse_classes_unsupported_prefix_and_invalid_table():
    metadata, pred, rep, config = sample_data()
    metadata["target"] = 0
    metadata.loc[len(metadata) - 1, "target"] = 1
    config["targets"][0]["type"] = "binary"
    config["components"] = [3, 8]
    r = run_q3(metadata, pred, rep, config)["risks"]
    assert r.loc[r.components.eq(3)].status.str.contains("class").all()
    assert r.loc[r.components.eq(8)].status.str.contains("prefix").all()
    assert r.incremental_percent.isna().all()
    with pytest.raises(ValueError, match="finite vector"):
        run_q3(
            metadata,
            pred,
            rep.mask(rep.index.to_series().eq(3), axis=0).assign(
                sample_id=rep.sample_id, model=rep.model, layer=rep.layer, a=rep.a
            ),
            config,
        )
