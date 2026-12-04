"""Target coverage, within-provenance variation and standardised outcome contrasts."""

from __future__ import annotations

import json
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.stats import beta, t

from ._q1_calibration import _qualify
from .validation import scope_mask, validate_metadata


def _exact_limits(events: int, count: int, alpha: float) -> tuple[float, float]:
    """Two-sided Clopper–Pearson limits with total cell error alpha."""
    lower = 0.0 if events == 0 else beta.ppf(alpha / 2, events, count - events + 1)
    upper = 1.0 if events == count else beta.isf(alpha / 2, events + 1, count - events)
    return float(lower), float(upper)


def _positive_integer(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _descriptions(
    group: pd.DataFrame, name: str, kind: str, levels: list, outcome: int, scope: pd.Series
) -> tuple[dict, list[dict], list[dict]]:
    included = group.loc[scope.loc[group.index]]
    measured = included[name].dropna()
    cell_rows = []
    n_known = n_variable = variable_cells = measured_cells = 0
    within_ss = 0.0
    for site, members in group.groupby("cohort", sort=True, observed=True, dropna=False):
        scoped = members.loc[scope.loc[members.index]]
        values = scoped[name].dropna()
        count = len(values)
        distinct = values.nunique()
        variable = distinct >= 2
        ss = np.nan
        if kind == "continuous" and count:
            x = values.to_numpy(dtype=float)
            ss = float(np.square(x - x.mean()).sum()) if distinct > 1 else 0.0
        if pd.notna(site):
            measured_cells += int(count > 0)
            variable_cells += int(variable)
            n_variable += count * int(variable)
            n_known += count
            if count and kind == "continuous":
                within_ss += ss
        cell_rows.append(
            dict(
                target=name,
                outcome=outcome,
                cohort=site,
                n_roster=len(members),
                n_scope=len(scoped),
                n_measured=count,
                distinct=distinct,
                variable=variable,
                centred_sum_squares=ss,
            )
        )
    count = len(measured)
    summary = dict(
        target=name,
        outcome=outcome,
        n_roster=len(group),
        n_scope=len(included),
        n_measured=count,
        n_missing=len(included) - count,
        coverage=count / len(included) if len(included) else np.nan,
        n_known_provenance=n_known,
        n_unknown_provenance=count - n_known,
        n_measured_cells=measured_cells,
        n_variable_cells=variable_cells,
        n_at_variable_cells=n_variable,
        fraction_at_variable_cells=n_variable / n_known if n_known else np.nan,
        rms=np.sqrt(within_ss / n_known) if n_known and kind == "continuous" else np.nan,
    )
    distribution = []
    if kind == "continuous":
        quantiles = (
            measured.quantile([0.25, 0.50, 0.75], interpolation="linear") if count else [np.nan] * 3
        )
        for stat, value in zip(
            ("mean", "q25", "median", "q75"), (measured.mean(), *quantiles), strict=True
        ):
            distribution.append(
                dict(target=name, outcome=outcome, statistic=stat, level=None, value=value)
            )
    else:
        for level in levels:
            n_level = int((measured == level).sum())
            for stat, value in (
                ("count", n_level),
                ("fraction", n_level / count if count else np.nan),
            ):
                distribution.append(
                    dict(target=name, outcome=outcome, statistic=stat, level=level, value=value)
                )
    return summary, cell_rows, distribution


def _target_design(audit: pd.DataFrame, spec: dict) -> tuple[str, str, str, pd.Series, list, list]:
    name = spec["name"]
    kind = spec["type"]
    mode = spec.get("contrast", "none")
    allowed = {
        "continuous": {"none", "point", "welch"},
        "binary": {"none", "point", "exact"},
        "ordinal": {"none"},
        "nominal": {"none"},
    }
    if name not in audit or kind not in allowed or mode not in allowed[kind]:
        raise ValueError(f"Invalid target column, type or contrast mode for {name!r}")
    scope = scope_mask(audit, spec)
    values = audit.loc[scope, name].dropna()
    if kind == "continuous" or (kind in {"binary", "ordinal"} and spec.get("levels") is None):
        try:
            numbers = pd.to_numeric(values, errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: expected numeric values for {kind} target") from exc
        if not np.isfinite(numbers).all():
            raise ValueError(f"{name}: nonfinite target values")
        numeric = pd.Series(np.nan, index=audit.index, dtype=float)
        numeric.loc[values.index] = numbers
        audit[name] = numeric
        values = numbers
    levels = [] if kind == "continuous" else spec.get("levels")
    if levels is None:
        levels = [0, 1] if kind == "binary" else list(pd.unique(values))
        if kind == "ordinal":
            levels.sort()
    if (
        not isinstance(levels, (list, tuple))
        or len(set(levels)) != len(levels)
        or pd.isna(levels).any()
    ):
        raise ValueError(f"{name}: levels must be a list of distinct values")
    if kind == "binary" and (len(levels) != 2 or not values.isin(levels).all()):
        raise ValueError(f"{name}: binary targets require two declared levels or 0/1 values")
    if kind != "continuous" and not values.isin(levels).all():
        raise ValueError(f"{name}: observed category is outside declared levels")
    extra = spec.get("extra_strata", [])
    if (
        not isinstance(extra, list)
        or len(extra) != len(set(extra))
        or any(
            col not in audit or col in {"outcome", "cohort", "sample_id", "partition", name}
            for col in extra
        )
    ):
        raise ValueError(f"{name}: extra_strata must list distinct additional stratum columns")
    return name, kind, mode, scope, list(levels), extra


def _contrast_cells(data: pd.DataFrame, name: str, extra: list, minimum: int) -> list[dict]:
    columns = ["cohort", *extra]
    available = data.dropna(subset=[name, *columns])
    rows = []
    for key, group in available.groupby(columns, sort=True, observed=True):
        parts = key if isinstance(key, tuple) else (key,)
        label = json.dumps(dict(zip(columns, parts, strict=True)), default=str, ensure_ascii=False)
        row = {"target": name, "stratum": label}
        for y in (0, 1):
            values = group.loc[group.outcome.eq(y), name]
            row[f"n{y}"] = len(values)
            row[f"mean{y}"] = values.mean() if len(values) else np.nan
            row[f"var{y}"] = (
                (0.0 if values.nunique() == 1 else values.var(ddof=1))
                if len(values) >= 2
                else np.nan
            )
        row["retained"] = min(row["n0"], row["n1"]) >= minimum
        rows.append(row)
    total = sum(row["n1"] + row["n0"] for row in rows if row["retained"])
    for row in rows:
        row["weight"] = (row["n1"] + row["n0"]) / total if row["retained"] else 0.0
    return rows


def _contrast(
    name: str, kind: str, mode: str, cells: list[dict], alphas: tuple[float, ...], seed: int
) -> tuple[dict, list[dict], pd.DataFrame]:
    kept = [row for row in cells if row["retained"]]
    scale = 100.0 if kind == "binary" else 1.0
    point = dict(
        target=name,
        units="percentage_points" if kind == "binary" else "native",
        n_strata=len(kept),
        n1=sum(row["n1"] for row in kept),
        n0=sum(row["n0"] for row in kept),
        crude=np.nan,
        standardised=np.nan,
        status="ok" if kept else "no_overlap",
    )
    calibration = pd.DataFrame()
    intervals = []
    if not kept:
        return point, intervals, calibration
    weights = np.array([row["weight"] for row in kept])
    counts = np.array([[row["n1"], row["n0"]] for row in kept])
    means = np.array([[row["mean1"], row["mean0"]] for row in kept])
    group_means = np.sum(counts * means, axis=0) / counts.sum(axis=0)
    point["crude"] = scale * (group_means[0] - group_means[1])
    point["standardised"] = scale * (weights @ (means[:, 0] - means[:, 1]))
    if mode == "point":
        return point, intervals, calibration
    se = df = np.nan
    if mode == "welch":
        variances = np.array([[row["var1"], row["var0"]] for row in kept])
        terms = weights[:, None] ** 2 * variances / counts
        variance = terms.sum()
        denominator = np.sum(terms**2 / (counts - 1))
        if variance > 0 and denominator > 0:
            se = np.sqrt(variance)
            df = variance**2 / denominator
        if np.isfinite(se) and np.isfinite(df):
            calibration = _qualify(counts, alphas, seed)
            calibration.insert(0, "target", name)
    nominal_ok = True
    for alpha in alphas:
        result = dict(
            target=name,
            method=mode,
            alpha=alpha,
            lower=np.nan,
            upper=np.nan,
            standard_error=se,
            degrees_of_freedom=df,
            status="reported",
        )
        if mode == "exact":
            cell_alpha = alpha / (2 * len(kept))
            limits = np.array(
                [
                    [
                        _exact_limits(int(round(n * mean)), int(n), cell_alpha)
                        for n, mean in zip(ns, ms, strict=True)
                    ]
                    for ns, ms in zip(counts, means, strict=True)
                ]
            )
            result["lower"] = scale * (weights @ (limits[:, 0, 0] - limits[:, 1, 1]))
            result["upper"] = scale * (weights @ (limits[:, 0, 1] - limits[:, 1, 0]))
        elif calibration.empty:
            result["status"] = "refused_zero_or_nonfinite_variance"
        else:
            passed = calibration.loc[calibration.alpha.eq(alpha), "passed"].all()
            nominal_ok = nominal_ok and passed
            if nominal_ok:
                half_width = t.isf(alpha / 2, df) * se
                result["lower"] = point["standardised"] - half_width
                result["upper"] = point["standardised"] + half_width
            else:
                result["status"] = "withheld_calibration"
        intervals.append(result)
    return point, intervals, calibration


def run_q1(metadata: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    """Describe target coverage and variation in the external audit roster.

    Supply target specifications in `config["targets"]`. See docs/methods-q1.md
    for overlap requirements, contrast directions and interval qualification.
    """
    validate_metadata(metadata)
    if not isinstance(config, dict):
        raise ValueError("Q1 configuration must be a dictionary")
    if unknown := set(config) - {"targets", "family_size", "seed"}:
        raise ValueError(f"Unknown Q1 configuration keys: {sorted(unknown)}")
    required = {"sample_id", "cohort", "partition", "outcome"}
    roster = metadata.loc[metadata.partition.eq("external")].reset_index(drop=True)
    if roster.empty:
        raise ValueError("Q1 requires an external audit roster")
    targets = config.get("targets")
    if (
        not isinstance(targets, list)
        or not targets
        or not all(isinstance(s, dict) and {"name", "type"} <= s.keys() for s in targets)
    ):
        raise ValueError("targets must be a nonempty list with name and type per entry")
    names = [s["name"] for s in targets]
    if len(names) != len(set(names)) or required.intersection(names):
        raise ValueError("Target names must be unique and distinct from roster columns")
    requested = sum(s.get("contrast") in {"exact", "welch"} for s in targets)
    family_size = _positive_integer(
        config.get("family_size", max(1, requested)), "family_size", max(1, requested)
    )
    seed = _positive_integer(config.get("seed", 0), "seed", 0)
    alphas = (0.05, 0.05 / family_size) if family_size > 1 else (0.05,)
    outputs: dict[str, list[dict]] = {
        k: []
        for k in (
            "coverage",
            "distributions",
            "cells",
            "contrast_cells",
            "contrasts",
            "intervals",
            "calibration",
        )
    }
    for spec in targets:
        audit = roster.copy()
        name, kind, mode, scope, levels, extra = _target_design(audit, spec)
        for y in (0, 1):
            group = audit.loc[audit.outcome.eq(y)]
            summary, cell_rows, distribution = _descriptions(group, name, kind, levels, y, scope)
            outputs["coverage"].append(summary)
            outputs["cells"].extend(cell_rows)
            outputs["distributions"].extend(distribution)
        if mode != "none":
            data = audit.loc[scope].copy()
            if kind == "binary":
                data[name] = data[name].map({levels[0]: 0, levels[1]: 1}).astype(float)
            for column in extra:
                data[column] = data[column].replace(r"^\s*$", np.nan, regex=True)
            cells = _contrast_cells(data, name, extra, 1 if kind == "binary" else 2)
            point, intervals, calibration = _contrast(name, kind, mode, cells, alphas, seed)
            point["event_level"] = levels[1] if kind == "binary" else None
            outputs["contrast_cells"].extend(cells)
            outputs["contrasts"].append(point)
            outputs["intervals"].extend(intervals)
            outputs["calibration"].extend(calibration.to_dict("records"))
    # Keep optional CSV tables readable even when no contrast was requested.
    empty_columns = {
        "contrast_cells": [
            "target",
            "stratum",
            "n0",
            "mean0",
            "var0",
            "n1",
            "mean1",
            "var1",
            "retained",
            "weight",
        ],
        "contrasts": [
            "target",
            "units",
            "n_strata",
            "n1",
            "n0",
            "crude",
            "standardised",
            "status",
            "event_level",
        ],
        "intervals": [
            "target",
            "method",
            "alpha",
            "lower",
            "upper",
            "standard_error",
            "degrees_of_freedom",
            "status",
        ],
        "calibration": [
            "target",
            "scenario",
            "alpha",
            "attempts",
            "misses",
            "refusals",
            "mc_lower",
            "mc_upper",
            "passed",
        ],
        "distributions": ["target", "outcome", "statistic", "level", "value"],
    }
    return {
        name: pd.DataFrame(rows) if rows else pd.DataFrame(columns=empty_columns[name])
        for name, rows in outputs.items()
    }
