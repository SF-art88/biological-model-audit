"""Paired representation gain on held-out patients and held-out provenance groups."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t

from .q3_comparisons import compare_layers
from .q3_maps import fit_component_map, score_basis
from .q3_readers import (
    PENALTIES,
    ReaderData,
    UnsupportedFit,
    patient_folds,
    proper_loss,
    roster_order,
)
from .validation import (
    scope_mask,
    validate_metadata,
    validate_predictions,
    validate_representations,
)

ARMS = ("reference", "summary", "baseline", "enriched")
KEYS = ["model", "layer", "target", "components"]


def _percent(gain: float, base: float) -> float:
    return float(100 * gain / base) if base > 0 else np.nan


def _risk(losses: np.ndarray, groups: np.ndarray, weighting: str) -> np.ndarray:
    if weighting == "patient":
        return losses.mean(axis=0)
    return np.mean([losses[groups == g].mean(axis=0) for g in np.unique(groups)], axis=0)


def _increment(values: np.ndarray) -> dict:
    base, enriched = values[-2:]
    return {
        "incremental_gain": base - enriched,
        "incremental_percent": _percent(base - enriched, base),
    }


def _summary(values: np.ndarray) -> dict:
    reference, summary = values[:2]
    return {
        **dict(zip([f"{arm}_risk" for arm in ARMS], values)),
        **_increment(values),
        "standalone_gain": reference - summary,
        "standalone_percent": _percent(reference - summary, reference),
    }


def jackknife_interval(point: float, deletions: np.ndarray) -> tuple[float, float, float]:
    """Return SE and pointwise t limits only when every planned refit exists."""
    x = np.asarray(deletions, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(point):
        return np.nan, np.nan, np.nan
    se = np.sqrt((len(x) - 1) / len(x) * np.square(x - x.mean()).sum())
    half_width = t.ppf(0.975, len(x) - 1) * se
    return float(se), float(point - half_width), float(point + half_width)


def _target_array(frame: pd.DataFrame, target: Mapping) -> tuple[np.ndarray, int]:
    name, kind = target["name"], target["type"]
    if name not in frame:
        raise ValueError(f"No metadata column for Q3 target {name!r}")
    scoped = frame[name].where(scope_mask(frame, target))
    if kind == "continuous":
        y = pd.to_numeric(scoped, errors="raise").to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(y).any():
            raise ValueError(f"Target {name!r} contains infinity")
        return y, 0
    if kind not in {"binary", "ordinal"}:
        raise ValueError(f"Q3 target {name!r} requires a continuous, binary or ordinal type")
    levels = target.get("levels", [0, 1] if kind == "binary" else [])
    if (
        not isinstance(levels, (list, tuple))
        or len(levels) != len(set(levels))
        or pd.isna(levels).any()
        or (len(levels) != 2 if kind == "binary" else len(levels) < 3)
    ):
        raise ValueError(f"Target {name!r} requires distinct ordered levels for {kind} loss")
    if not scoped.dropna().isin(levels).all():
        raise ValueError(f"Target {name!r} contains values outside its declared levels")
    return scoped.map(dict(zip(levels, range(len(levels))))).to_numpy(dtype=float), len(levels)


@dataclass
class HeldOut:
    rows: np.ndarray
    folds: np.ndarray
    losses: np.ndarray
    forecasts: dict[str, np.ndarray]
    tuning: list[dict]


def _holdout(
    data: ReaderData,
    rows: np.ndarray,
    k: int,
    design: str,
    refit: bool,
    outer_patient: list[np.ndarray],
    cache: dict,
) -> HeldOut:
    if design == "group":
        groups = np.unique(data.groups[rows])
        if len(groups) < 2:
            raise UnsupportedFit("group holdout requires at least two observed groups")
        folds = [(group, rows[data.groups[rows] == group]) for group in groups]
    else:
        folds = [(str(j), np.intersect1d(rows, f)) for j, f in enumerate(outer_patient)]
    if len(rows) == 0:
        raise UnsupportedFit("no eligible patients with a target, score and representation")
    arms = ARMS[-2:] if refit else ARMS
    losses = np.empty((len(rows), len(arms)))
    forecasts = {arm: np.empty((len(rows), data.classes or 1)) for arm in arms}
    labels = np.empty(len(rows), dtype=object)
    tuning = []
    for fold, test in folds:
        if not len(test):
            # Outer folds are fixed on the complete roster before target-specific eligibility.
            continue
        train = np.setdiff1d(rows, test)
        inner = patient_folds(train, data.order, data.groups, data.outcome, 3)
        pos = np.searchsorted(rows, test)
        labels[pos] = fold
        for j, arm in enumerate(arms):
            # B and R do not use components and are shared across prefixes of the same map.
            key = (arm, train.tobytes(), test.tobytes())
            reusable = arm in ("reference", "baseline")
            if reusable and key in cache:
                pred, grid = cache[key]
            else:
                pred, grid = data.evaluate(arm, k, train, test, inner)
                if reusable:
                    cache[key] = pred, grid
            forecasts[arm][pos] = pred
            losses[pos, j] = proper_loss(pred, data.y[test], data.kind)
            if grid is not None:
                tuning.append(
                    {
                        "fold": fold,
                        "arm": arm,
                        "n_train": len(train),
                        "n_test": len(test),
                        "penalty": PENALTIES[np.argmin(grid)],
                        **{f"validation_loss_{lam:g}": val for lam, val in zip(PENALTIES, grid)},
                    }
                )
    return HeldOut(rows, labels, losses, forecasts, tuning)


def _fixed_influence(
    losses: np.ndarray, groups: np.ndarray, ids: np.ndarray, weighting: str
) -> list[dict]:
    """Delete stored losses with fixed forecasts and renormalise the remaining weights."""
    records = []
    sums = losses.sum(axis=0)
    levels, group_index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    by_group = np.zeros((len(levels), losses.shape[1]))
    np.add.at(by_group, group_index, losses)
    means = by_group / counts[:, None]
    mean_sum = means.sum(axis=0)
    for i, (label, h) in enumerate(zip(ids, group_index)):
        if len(ids) < 2:
            continue
        if weighting == "patient":
            estimate = (sums - losses[i]) / (len(ids) - 1)
        elif counts[h] == 1:
            estimate = (mean_sum - means[h]) / (len(levels) - 1)
        else:
            new_mean = (by_group[h] - losses[i]) / (counts[h] - 1)
            estimate = (mean_sum - means[h] + new_mean) / len(levels)
        records.append({"unit": "patient", "omitted": label, **_increment(estimate)})
    if len(levels) > 1:
        for h, label in enumerate(levels):
            if weighting == "patient":
                estimate = (sums - by_group[h]) / (len(ids) - counts[h])
            else:
                estimate = (mean_sum - means[h]) / (len(levels) - 1)
            records.append({"unit": "group", "omitted": label, **_increment(estimate)})
    return records


def _pred_value(values: np.ndarray, kind: str) -> Any:
    if kind == "ordinal":
        return json.dumps(values.tolist(), separators=(",", ":"))
    return values[1] if kind == "binary" else values[0]


def _audit_prefix(
    data: ReaderData,
    ids: np.ndarray,
    keys: np.ndarray,
    key: dict,
    outer: list[np.ndarray],
    output: dict,
    cache: dict,
    structural_issue: str,
) -> None:
    k = key["components"]
    groups = data.groups[ids]
    levels = np.unique(groups)
    support = dict(n=len(ids), groups=len(levels))
    for design in ("patient", "group"):
        base = dict(**key, design=design)
        try:
            if structural_issue:
                raise UnsupportedFit(structural_issue)
            result = _holdout(data, ids, k, design, False, outer, cache)
        except (UnsupportedFit, np.linalg.LinAlgError) as exc:
            for weighting in ("patient", "group"):
                output["risks"].append(
                    dict(
                        **base,
                        **support,
                        weighting=weighting,
                        status=str(exc),
                        incremental_gain=np.nan,
                        incremental_percent=np.nan,
                    )
                )
            continue
        output["tuning"].extend(dict(**base, omitted_group=None, **row) for row in result.tuning)
        for h, row in enumerate(ids):
            output["predictions"].append(
                dict(
                    **base,
                    sample_id=keys[row],
                    cohort=groups[h],
                    fold=result.folds[h],
                    outcome=data.outcome[row],
                    **{f"{arm}_loss": result.losses[h, j] for j, arm in enumerate(ARMS)},
                    **{
                        f"{a}_prediction": _pred_value(x[h], data.kind)
                        for a, x in result.forecasts.items()
                    },
                )
            )
        refits: dict[str, list] = {"patient": [], "group": []}
        if design == "group":
            for g in levels:
                remaining = ids[groups != g]
                try:
                    dropped = _holdout(data, remaining, k, design, True, outer, cache)
                    output["tuning"].extend(
                        dict(**base, omitted_group=g, **r) for r in dropped.tuning
                    )
                    failure = ""
                except (UnsupportedFit, np.linalg.LinAlgError) as exc:
                    dropped, failure = None, str(exc)
                for weighting in ("patient", "group"):
                    values = (
                        _risk(dropped.losses, data.groups[remaining], weighting)
                        if dropped is not None
                        else np.full(2, np.nan)
                    )
                    estimate = _increment(values)
                    output["deletions"].append(
                        dict(
                            **base,
                            weighting=weighting,
                            omitted_group=g,
                            n=len(remaining),
                            status=failure or "ok",
                            **estimate,
                        )
                    )
                    refits[weighting].append(estimate)
        for weighting in ("patient", "group"):
            weighted = dict(**base, weighting=weighting)
            risk = _summary(_risk(result.losses, groups, weighting))
            if design == "group":
                for metric in ("incremental_gain", "incremental_percent"):
                    vals = np.array([v[metric] for v in refits[weighting]])
                    se, low, high = jackknife_interval(risk[metric], vals)
                    risk.update(
                        {f"{metric}_se": se, f"{metric}_lower": low, f"{metric}_upper": high}
                    )
                risk["successful_refits"] = int(
                    sum(np.isfinite(v["incremental_gain"]) for v in refits[weighting])
                )
            output["risks"].append(dict(**weighted, **support, status="ok", **risk))
            output["fixed_influence"].extend(
                dict(**weighted, **r)
                for r in _fixed_influence(result.losses[:, -2:], groups, keys[ids], weighting)
            )


def run_q3(
    metadata: pd.DataFrame,
    predictions: pd.DataFrame,
    representations: pd.DataFrame,
    config: dict,
) -> dict[str, pd.DataFrame]:
    """Evaluate four paired readers across both validation designs and weighting schemes.

    Configuration requires targets and maps. The component counts default to 3, 4 and 8.
    See docs/methods-q3.md for the input contract and output table definitions.
    """
    validate_metadata(metadata)
    if unknown := set(config) - {
        "targets",
        "maps",
        "components",
        "seed",
        "fold_salt",
        "score_knots",
        "layer_pairs",
    }:
        raise ValueError(f"Unknown Q3 configuration keys: {sorted(unknown)}")
    validate_predictions(predictions, metadata, required=("score",))
    validate_representations(representations, metadata)
    components = config.get("components", [3, 4, 8])
    if (
        not isinstance(components, list)
        or not components
        or any(type(k) is not int or k < 1 for k in components)
        or len(set(components)) != len(components)
    ):
        raise ValueError("components must be a nonempty list of distinct positive integers")
    maps, targets = config.get("maps"), config.get("targets")
    if not maps or not targets:
        raise ValueError("Q3 requires at least one map and one target")
    if len({(m["model"], m["layer"]) for m in maps}) != len(maps):
        raise ValueError("Each Q3 model/layer needs one map specification")
    if len({target["name"] for target in targets}) != len(targets):
        raise ValueError("Q3 target names must be unique")
    all_external = metadata.loc[metadata.partition.eq("external")]
    ext = all_external.dropna(subset=["cohort"]).set_index("sample_id").sort_index()
    dev = metadata.loc[metadata.partition.eq("development")].set_index("sample_id").sort_index()
    if ext.empty or dev.empty:
        raise ValueError(
            "Q3 requires development features and an independent external audit roster"
        )
    keys, groups, outcome = ext.index.to_numpy(), ext.cohort.to_numpy(), ext.outcome.to_numpy(float)
    salt = str(config.get("fold_salt", config.get("seed", 0)))
    order = roster_order(keys, salt)
    outer = patient_folds(np.arange(len(ext)), order, groups, outcome, 5)
    label_arrays = {target["name"]: _target_array(ext, target) for target in targets}
    output: dict[str, list] = defaultdict(list)
    for j, fold in enumerate(outer):
        output["fold_roster"].extend({"sample_id": keys[i], "patient_fold": j} for i in fold)
    for spec in maps:
        if unknown := set(spec) - {"model", "layer", "mode", "features", "margin_direction"}:
            raise ValueError(f"Unknown map configuration keys: {sorted(unknown)}")
        model, layer = spec["model"], spec["layer"]
        pair = {"model": model, "layer": layer}
        rep = (
            representations.loc[representations.model.eq(model) & representations.layer.eq(layer)]
            .set_index("sample_id")
            .drop(columns=["model", "layer"])
        )
        if rep.empty:
            raise ValueError(f"No representation rows for {pair}")
        features = spec.get("features", rep.dropna(axis=1, how="all").columns.tolist())
        if (
            not features
            or len(set(features)) != len(features)
            or not set(features).issubset(rep.columns)
        ):
            raise ValueError(f"Invalid feature list for {pair}")
        rep = rep.loc[:, features].apply(pd.to_numeric, errors="raise")
        partial = rep.isna().any(axis=1) & rep.notna().any(axis=1)
        if partial.any() or np.isinf(rep.to_numpy(float)).any():
            raise ValueError(
                f"Q3 representations require a whole finite vector or a missing row for {pair}"
            )
        train_x = rep.reindex(dev.index).dropna()
        component_map = fit_component_map(
            train_x,
            dev.loc[train_x.index, "cohort"].to_numpy(),
            spec["mode"],
            spec.get("margin_direction"),
        )
        test_x = rep.reindex(ext.index)
        model_scores = predictions.loc[predictions.model.eq(model)].set_index("sample_id").score
        if model_scores.empty:
            raise ValueError(f"No native scores for model {model!r}")
        dev_scores = model_scores.reindex(dev.index).dropna().to_numpy(float)
        specified_knots = config.get("score_knots", {}).get(model)
        if specified_knots is None and not len(dev_scores):
            raise ValueError(f"Model {model!r} needs development scores or five frozen knots")
        knots = (
            np.asarray(specified_knots, float)
            if specified_knots is not None
            else np.quantile(dev_scores, [0.05, 0.275, 0.5, 0.725, 0.95], method="linear")
        )
        scores = model_scores.reindex(ext.index).to_numpy(float)
        basis = np.column_stack((outcome, score_basis(scores, knots)))
        available = test_x.notna().all(axis=1).to_numpy() & np.isfinite(scores)
        active = [k for k in components if component_map.supports(k)]
        max_k = max(active, default=0)
        coord = (
            component_map.transform(test_x.to_numpy(float), max_k)
            if max_k
            else np.empty((len(ext), 0))
        )
        output["knots"].extend(
            dict(
                **pair,
                knot=j + 1,
                value=x,
                source=("provided" if specified_knots is not None else "development"),
                n_scores=len(dev_scores),
            )
            for j, x in enumerate(knots)
        )
        for k in components:
            output["map_diagnostics"].append(
                dict(
                    **pair,
                    components=k,
                    rank=component_map.rank,
                    mode=spec["mode"],
                    n_development=len(train_x),
                    n_external=int(available.sum()),
                    n_external_missing_provenance=len(all_external) - len(ext),
                    supported=k in active,
                )
            )
        for j in range(max_k):
            for i, feature in enumerate(features):
                output["component_map"].append(
                    dict(
                        **pair,
                        component=j + 1,
                        feature=feature,
                        center=component_map.center[i],
                        scale=component_map.scale[i],
                        loading=component_map.loadings[i, j],
                        singular_value=component_map.singular_values[j],
                    )
                )
        for target in targets:
            y, classes = label_arrays[target["name"]]
            ids = np.flatnonzero(available & np.isfinite(y))
            data = ReaderData(y, target["type"], classes, groups, outcome, order, basis, coord)
            cache: dict = {}
            for k in components:
                key = dict(**pair, target=target["name"], components=k)
                _audit_prefix(
                    data,
                    ids,
                    keys,
                    key,
                    outer,
                    output,
                    cache,
                    "" if k in active else "development map lacks an identifiable prefix",
                )
    columns = {
        "risks": KEYS
        + ["design", "weighting", "status", "incremental_gain", "incremental_percent"],
        "predictions": KEYS
        + ["design", "sample_id", "cohort", "fold", "baseline_loss", "enriched_loss"],
        "deletions": KEYS
        + ["design", "weighting", "omitted_group", "incremental_gain", "incremental_percent"],
        "fixed_influence": KEYS + ["design", "weighting", "unit", "omitted"],
        "tuning": KEYS + ["design", "fold", "arm", "penalty", "omitted_group"],
        "component_map": ["model", "layer", "component", "feature", "center", "scale", "loading"],
        "knots": ["model", "layer", "knot", "value"],
        "fold_roster": ["sample_id", "patient_fold"],
        "map_diagnostics": ["model", "layer", "components", "rank", "supported"],
    }
    tables = {
        name: pd.DataFrame(output[name]) if output[name] else pd.DataFrame(columns=cols)
        for name, cols in columns.items()
    }
    tables["layer_comparisons"] = compare_layers(tables, config.get("layer_pairs", []))
    return tables
