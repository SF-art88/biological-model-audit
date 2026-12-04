"""Scientific regression checks for conditional score–target association."""

from fractions import Fraction
from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import CubicSpline
from scipy.stats import norm

from biological_model_audit.q2 import _combine, _Components, _holm, run_q2


def _tables(score, target, sites=None):
    n = len(score)
    ids = [f"s{i:02d}" for i in range(n)]
    metadata = pd.DataFrame(
        {
            "sample_id": ids,
            "cohort": sites if sites is not None else "A",
            "outcome": 0,
            "partition": "external",
            "value": target,
        }
    )
    predictions = pd.DataFrame({"model": "predictor", "sample_id": ids, "score": score})
    return metadata, predictions


def _config(**kwargs):
    return {"targets": [{"name": "value", "type": "continuous"}], **kwargs}


def test_five_statistics_against_independent_scalar_calculations():
    # Independent natural-spline interpolation basis, weighted cell correlations
    # and double-centred kernels. No permutation helper from the implementation.
    rng = np.random.default_rng(727)
    x, z = rng.normal(size=(2, 16))
    groups = [np.arange(7), np.arange(7, 16)]
    action = np.r_[rng.permutation(7), 7 + rng.permutation(9)]
    actual = _Components(x, z, groups, "continuous")
    statistics = actual.evaluate(action[None, :])
    knots = norm.ppf([0.05, 0.35, 0.65, 0.95])
    spline = CubicSpline(knots, np.eye(4), bc_type="natural")
    bounded = np.clip(x, knots[0], knots[-1])
    design = spline(bounded) + spline(bounded, nu=1) * (x - bounded)[:, None]
    zres = np.empty_like(z)
    ares = np.empty_like(z)
    linear, quadratic, kernel, shift = 0.0, 0.0, 0.0, 0.0
    for rows in groups:
        m = len(rows)
        y = z[rows]
        zres[rows] = y - y.mean()
        residual = np.abs(zres[rows]) / y.std()
        ares[rows] = residual - residual.mean()
        design[rows] -= design[rows].mean(axis=0)
        xp = x[action[rows]]
        linear += (m - 1) * np.corrcoef(y, xp)[0, 1] ** 2
        quadratic += (m - 1) * np.corrcoef(y, xp**2)[0, 1] ** 2
        matrices = []
        for data in (xp, y):
            distances = np.abs(data[:, None] - data)
            bandwidth = np.median(distances[distances > 0])
            gram = np.exp(-(distances**2) / (2 * bandwidth**2))
            matrices.append(gram - gram.mean(0) - gram.mean(1)[:, None] + gram.mean())
        first, second = matrices
        weight = (m - 1) / (np.trace(first) * np.trace(second))
        shift += weight * np.linalg.norm(first) * np.linalg.norm(second)
        kernel += weight * np.sum(first * second)
    expected = {"L": linear, "Q": quadratic, "K": kernel + shift}
    for component, residual in (("M", zres), ("V", ares)):
        fitted = design[action] @ np.linalg.lstsq(design[action], residual, rcond=None)[0]
        expected[component] = np.sum(fitted**2)
    for component in expected:
        assert statistics[component][0] == pytest.approx(expected[component], abs=2e-12)


@pytest.mark.parametrize(("tied", "size", "numerator"), [(False, 720, 64), (True, 360, 254)])
def test_exact_reference_matches_archived_independent_engine(tied, size, numerator):
    rng = np.random.default_rng(198)
    scores, values = rng.normal(size=(2, 6))
    if tied:
        scores[2] = scores[0]
    meta, pred = _tables(scores, values)
    output = run_q2(meta, pred, _config(return_reference=True))
    record = output["tests"].iloc[0]
    assert (record.reference_size, record.numerator) == (size, numerator)
    assert record.reference_mode == "exact" and record.active_components == "MLVKQ"
    reference = output["reference"]
    observed = output["components"].set_index("component").observed_quantized
    assert np.array_equal(reference.loc[0, list("MLVKQ")].astype(int), observed.astype(int))
    literal = [
        np.sum(component[:, None] >= component[None, :], axis=0)
        for component in reference[list("MLVKQ")].to_numpy().T
    ]
    minimum = np.min(literal, axis=0)
    assert sum(minimum <= minimum[0]) == numerator
    assert record.reference_floor == pytest.approx(np.mean(minimum == min(minimum)))


def test_mc_regression_and_row_order_invariance():
    rng = np.random.default_rng(198)
    rng.normal(size=12)
    score, value = rng.normal(size=(2, 17))
    meta, pred = _tables(score, value, ["A"] * 9 + ["B"] * 8)
    config = _config(seed=982, n_permutations=523, return_reference=True)
    first = run_q2(meta, pred, config)
    second = run_q2(meta.sample(frac=1, random_state=13), pred.iloc[::-1], config)
    assert first["tests"].loc[0, "reference_mode"] == "monte_carlo"
    assert first["tests"].loc[0, "numerator"] == 10
    assert first["tests"].loc[0, "reference_size"] == 524
    for key in first:
        pd.testing.assert_frame_equal(first[key], second[key])
    changed = run_q2(meta, pred, {**config, "seed": 983})
    assert not first["reference"].equals(changed["reference"])


def test_rank_before_scope_missingness_and_blocking():
    meta, pred = _tables([5, 2, 2, 4, 8, 7, 10, -6], [0, 3, 5, 1, 4, 2, np.nan, 9])
    meta["scope"] = [1, 1, 1, 1, 1, 1, 1, 0]
    meta.loc[5, "cohort"] = None
    meta.loc[3:4, "outcome"] = 1
    # Neither development rows nor their extreme scores enter the rank roster.
    dev = meta.iloc[[0]].assign(sample_id="development", partition="development")
    meta = pd.concat([meta, dev], ignore_index=True)
    actual = run_q2(
        meta, pred, _config(targets=[{"name": "value", "type": "continuous", "scope": "scope"}])
    )
    record = actual["tests"].iloc[0]
    assert (
        record.n_roster,
        record.n_in_scope,
        record.n_measured,
        record.n_selected,
        record.n_cells,
    ) == (8, 7, 6, 5, 2)
    z = actual["ranked_scores"].normal_score
    np.testing.assert_allclose(z, norm.ppf((pred.score.rank() - 0.5) / 8))
    # First group alone meets L eligibility. Only three unique allocations there
    # (two tied scores). The second group's two actions duplicate each statistic.
    assert record.active_components == "L" and record.reference_size == 6
    possible = set(permutations(z.iloc[:3]))
    values = np.array([0, 3, 5])
    scores = [np.corrcoef(a, values)[0, 1] ** 2 for a in possible]
    observed = np.corrcoef(z[:3], values)[0, 1] ** 2
    assert record.p_raw == pytest.approx(np.mean(np.array(scores) >= observed - 1e-12))


def test_holm_ties_and_ineligible_family_member():
    p = {"a": Fraction(1, 60), "b": Fraction(1, 60), "unmeasured": Fraction(1)}
    assert _holm(p) == {"a": Fraction(1, 20), "b": Fraction(1, 20), "unmeasured": Fraction(1)}
    counts, tails = _combine({"M": np.array([1, 1, 4]), "K": np.array([1, 4, 1])})
    assert counts.tolist() == [3, 1, 1] and tails == {"M": 3, "K": 3}
    meta, pred = _tables(range(8), range(8))
    meta["empty"] = np.nan
    config = _config(
        targets=[{"name": name, "type": "continuous"} for name in ["value", "empty"]],
        n_permutations=150,
    )
    tests = run_q2(meta, pred, config)["tests"].set_index("target")
    assert tests.at["empty", "status"] == "no_test" and pd.isna(tests.at["empty", "p_raw"])
    assert tests.at["empty", "p_adjusted"] == 1
    assert tests.at["value", "p_adjusted"] == min(1, 2 * tests.at["value", "p_raw"])


def test_binary_and_ordinal_use_declared_scales():
    meta, pred = _tables(np.arange(7), [0, 1, 1, 2, 2, 1, 2])
    meta["group"] = meta.value.map({0: "low", 1: "middle", 2: "high"})
    meta["code"] = meta.value.map({0: 0, 1: 3, 2: 7})
    meta["flag"] = meta.value > 0
    ordinal = {
        "name": "group",
        "type": "ordinal",
        "levels": ["low", "middle", "high"],
        "codes": [0, 3, 7],
    }
    targets = [ordinal, {"name": "code", "type": "continuous"}, {"name": "flag", "type": "binary"}]
    output = run_q2(meta, pred, _config(targets=targets))
    tests = output["tests"].set_index("target")
    assert tests.at["group", "p_raw"] == tests.at["code", "p_raw"]
    assert (
        "V" in tests.at["group", "active_components"]
        and "V" not in tests.at["flag", "active_components"]
    )
    del ordinal["codes"]
    with pytest.raises(ValueError, match="ordinal text"):
        run_q2(meta, pred, _config(targets=[ordinal]))


def test_no_test_for_constant_fractional_score_or_target():
    meta, pred = _tables(np.arange(7), [0.1] * 7)
    assert run_q2(meta, pred, _config())["tests"].at[0, "status"] == "no_test"
    meta["value"] = np.arange(7)
    pred["score"] = 0.1
    assert run_q2(meta, pred, _config())["tests"].at[0, "status"] == "no_test"


def test_failure_suppresses_entire_familys_holm_decisions():
    meta, pred = _tables(range(6), [1e200, 0, 1e200, 0, 1e200, 0])
    meta["safe"] = range(6)
    targets = [{"name": name, "type": "continuous"} for name in ["safe", "value"]]
    tests = run_q2(meta, pred, _config(targets=targets))["tests"].set_index("target")
    assert tests.at["value", "status"] == "numerical_failure"
    assert tests.at["safe", "status"] == "tested"
    assert tests.family_status.eq("undecided").all() and tests.p_adjusted.isna().all()


def test_invalid_score_roster_duplicate_and_nominal_target():
    meta, pred = _tables(np.arange(6), np.arange(6))
    with pytest.raises(ValueError, match="finite score"):
        run_q2(meta, pred.iloc[1:], _config())
    with pytest.raises(ValueError, match="duplicate"):
        run_q2(meta, pd.concat([pred, pred.iloc[:1]]), _config())
    with pytest.raises(ValueError, match="numerically coded ordinal"):
        run_q2(meta, pred, _config(targets=[{"name": "value", "type": "nominal"}]))


def test_archived_seed_override_and_oriented_roster():
    rng = np.random.default_rng(172)
    meta, pred = _tables(*rng.normal(size=(2, 12)))
    direct = run_q2(meta, pred.assign(score=-pred.score), _config(seed=49, n_permutations=113))
    mapped = run_q2(
        meta,
        pred,
        _config(
            seed=5,
            per_test_seeds={"predictor": {"value": 49}},
            score_orientation={"predictor": -1},
            n_permutations=113,
        ),
    )
    pd.testing.assert_frame_equal(direct["tests"], mapped["tests"])
    np.testing.assert_array_equal(
        direct["ranked_scores"].normal_score, mapped["ranked_scores"].normal_score
    )
    with pytest.raises(ValueError, match="known targets"):
        run_q2(meta, pred, _config(per_test_seeds={"predictor": {"unknown": 11}}))


def test_null_experiment_retains_each_cohort():
    from biological_model_audit.q2 import simulate_q2_null

    config = dict(
        cell_sizes=[8, 5, 4], inclusion_probability=0.6, replicates=7, n_permutations=47, seed=59
    )
    first = simulate_q2_null(**config)
    pd.testing.assert_frame_equal(first, simulate_q2_null(**config))
    assert first.replicate.tolist() == list(range(7))
    assert first.n_selected.between(1, 17).all()
    assert (first.reject == first.p_raw.le(0.05)).all()
