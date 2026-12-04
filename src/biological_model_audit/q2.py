"""Stratified score–target association using a synchronized permutation reference."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from math import comb, fsum, sqrt
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from .validation import scope_mask, validate_metadata, validate_predictions

_EXACT_LIMIT = 10_000
_ACTION_BATCH = 500
_COMPONENTS = ("M", "L", "V", "K", "Q")
_EPS = np.finfo(float).eps


def _normal_scores(score: pd.Series) -> np.ndarray:
    rank = score.rank(method="average").to_numpy(dtype=float)
    normal = NormalDist()
    return np.array([normal.inv_cdf(v) for v in (rank - 0.5) / len(rank)])


def _centred(v: np.ndarray) -> np.ndarray:
    # Repeated floating-point values have exactly zero empirical variation.
    if len(v) == 0 or np.all(v == v[0]):
        return np.zeros_like(v)
    return v - fsum(v) / len(v)


def _ss(v: np.ndarray) -> float:
    return fsum(float(x) ** 2 for x in v)


def _spline(x: np.ndarray) -> np.ndarray:
    normal = NormalDist()
    left, inner, right, end = (normal.inv_cdf(p) for p in (0.05, 0.35, 0.65, 0.95))
    columns = [x]
    for knot in (left, inner):
        first = np.maximum(x - knot, 0.0) ** 3 / (end - knot)
        second = np.maximum(x - right, 0.0) ** 3 / (end - right)
        # Linear continuation avoids cancellation of cubics beyond the final knot.
        tail = (right - knot) * (3 * x - knot - right - end)
        columns.append(np.where(x < end, first - second, tail))
    return np.column_stack(columns)


def _gram(values: np.ndarray) -> np.ndarray | None:
    distance = np.abs(values[:, None] - values[None, :])
    upper = distance[np.triu_indices(len(values), k=1)]
    positive = upper[upper > 0]
    if not len(positive):
        return None
    bandwidth = np.median(positive)
    kernel = np.exp(-0.5 * np.square(distance / bandwidth))
    centre = np.eye(len(values)) - 1 / len(values)
    result = centre @ kernel @ centre
    return result if np.trace(result) > 0 else None


@dataclass
class _Cell:
    rows: np.ndarray
    x_linear: np.ndarray
    x_squared: np.ndarray
    z: np.ndarray
    linear: bool
    quadratic: bool
    kernel: tuple[np.ndarray, np.ndarray, float] | None


class _Components:
    """Quantities invariant under within-cell score reallocation."""

    def __init__(self, x: np.ndarray, z: np.ndarray, groups: list[np.ndarray], kind: str) -> None:
        self.cells: list[_Cell] = []
        centred_z = np.zeros_like(z)
        centred_abs = np.zeros_like(z)
        basis = _spline(x)
        self.kernel_shift = 0.0
        for rows in groups:
            m = len(rows)
            cell_z = _centred(z[rows])
            centred_z[rows] = cell_z
            for column in range(3):
                basis[rows, column] = _centred(basis[rows, column])
            target_ss = _ss(cell_z)
            if target_ss > 0 and kind != "binary":
                centred_abs[rows] = _centred(np.abs(cell_z) / sqrt(target_ss / m))
            cell_x = _centred(x[rows])
            cell_q = _centred(x[rows] ** 2)
            linear = m >= 3 and _ss(cell_x) > 0 and target_ss > 0
            quadratic = (
                m >= 5 and len(np.unique(x[rows])) >= 3 and _ss(cell_q) > 0 and target_ss > 0
            )
            kernel = None
            if m >= 6 and target_ss > 0:
                gx, gz = _gram(x[rows]), _gram(z[rows])
                if gx is not None and gz is not None:
                    weight = (m - 1) / (np.trace(gx) * np.trace(gz))
                    self.kernel_shift += weight * np.linalg.norm(gx) * np.linalg.norm(gz)
                    kernel = (gx, gz, weight)
            self.cells.append(_Cell(rows, cell_x, cell_q, cell_z, linear, quadratic, kernel))

        for col in range(3):
            norm = sqrt(_ss(basis[:, col]))
            if norm:
                basis[:, col] /= norm
        self.u, singular, _ = np.linalg.svd(basis, full_matrices=False)
        tolerance = 100 * _EPS * max(len(z), 3) * (singular[0] if len(singular) else 0)
        self.rank = int(np.count_nonzero(singular > tolerance))
        self.df = len(z) - len(groups) - 3
        self.residuals = {"M": centred_z, "V": centred_abs}
        self.active = {
            "M": self.rank == 3 and self.df >= 1 and _ss(centred_z) > 0,
            "L": any(c.linear for c in self.cells),
            "K": any(c.kernel is not None for c in self.cells),
            "Q": any(c.quadratic for c in self.cells),
        }
        self.active["V"] = self.active["M"] and kind != "binary" and _ss(centred_abs) > 0
        self.scales = {
            "M": max(1.0, _ss(centred_z)),
            "V": max(1.0, _ss(centred_abs)),
            "L": max(1, sum(len(c.rows) - 1 for c in self.cells if c.linear)),
            "Q": max(1, sum(len(c.rows) - 1 for c in self.cells if c.quadratic)),
            "K": max(1.0, 2 * self.kernel_shift),
        }

    def evaluate(self, actions: np.ndarray) -> dict[str, np.ndarray]:
        raw = {c: np.zeros(len(actions)) for c in _COMPONENTS if self.active[c]}
        for c in ("M", "V"):
            if c in raw:
                projection = np.einsum("ijk,j->ik", self.u[actions], self.residuals[c])
                raw[c] = np.einsum("ij,ij->i", projection, projection)
        if "K" in raw:
            raw["K"] += self.kernel_shift
        for cell in self.cells:
            if not (cell.linear or cell.quadratic or cell.kernel is not None):
                continue
            rows = cell.rows
            # Cell rows are ordered, so searchsorted maps global indices to local indices.
            local = np.searchsorted(rows, actions[:, rows])
            for c, eligible, variable in (
                ("L", cell.linear, cell.x_linear),
                ("Q", cell.quadratic, cell.x_squared),
            ):
                if eligible:
                    dots = np.sum(variable[local] * cell.z, axis=1)
                    raw[c] += (len(rows) - 1) * dots**2 / (_ss(variable) * _ss(cell.z))
            if cell.kernel is not None:
                gx, gz, weight = cell.kernel
                # Limit the B x m x m advanced-indexing temporary for larger cells.
                step = max(1, 4_000_000 // len(rows) ** 2)
                for start in range(0, len(actions), step):
                    which = local[start : start + step]
                    permuted = gx[which[:, :, None], which[:, None, :]]
                    raw["K"][start : start + step] += weight * np.einsum("ijk,jk->i", permuted, gz)
        return raw

    def quantize(self, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        result = {}
        for c, values in raw.items():
            scale = self.scales[c]
            if not np.isfinite(values).all() or not np.isfinite(scale):
                raise FloatingPointError(f"nonfinite {c} statistic or scale")
            if c != "K" and np.any(values < -100 * _EPS * scale):
                raise FloatingPointError(f"negative {c} statistic outside rounding tolerance")
            bits = 40 if c in ("K", "Q") else 32
            result[c] = np.rint(np.maximum(values, 0) / np.ldexp(float(scale), -bits)).astype(
                "int64"
            )
        return result


def _orbit_size(x: np.ndarray, groups: list[np.ndarray]) -> int:
    """Stop counting once exact enumeration becomes inapplicable."""
    total = 1
    for rows in groups:
        used = 0
        for count in np.unique(x[rows], return_counts=True)[1]:
            used += int(count)
            total *= comb(used, int(count))
            if total > _EXACT_LIMIT:
                return _EXACT_LIMIT + 1
    return total


def _cell_actions(x: np.ndarray, rows: np.ndarray) -> Iterator[np.ndarray]:
    """Traverse distinct multiset permutations in lexical order, including ties."""
    indices = np.argsort(x[rows], kind="stable")
    values = x[rows]
    while True:
        yield rows[indices]
        ordered = values[indices]
        ascents = np.flatnonzero(ordered[:-1] < ordered[1:])
        if len(ascents) == 0:
            return
        pivot = ascents[-1]
        successor = np.flatnonzero(ordered > ordered[pivot])[-1]
        indices[pivot], indices[successor] = indices[successor], indices[pivot]
        indices[pivot + 1 :] = indices[pivot + 1 :][::-1]


def _exact_actions(x: np.ndarray, groups: list[np.ndarray]) -> Iterator[np.ndarray]:
    # The observed assignment always comes first, irrespective of its lexical index.
    action = np.arange(len(x))
    yield action.copy()
    variable_groups = [rows for rows in groups if len(np.unique(x[rows])) > 1]

    def visit(index: int) -> Iterator[np.ndarray]:
        if index == len(variable_groups):
            if not np.array_equal(x[action], x):
                yield action.copy()
            return
        rows = variable_groups[index]
        for assignment in _cell_actions(x, rows):
            action[rows] = assignment
            yield from visit(index + 1)

    yield from visit(0)


def _batches(
    x: np.ndarray, groups: list[np.ndarray], exact: bool, draws: int, seed: int
) -> Iterator[np.ndarray]:
    if exact:
        actions = _exact_actions(x, groups)
        while batch := list(islice(actions, _ACTION_BATCH)):
            yield np.stack(batch)
        return
    identity = np.arange(len(x))
    yield identity[None, :]
    rng = np.random.default_rng(np.random.SeedSequence([seed % 2**64, seed // 2**64]))
    for start in range(0, draws, _ACTION_BATCH):
        count = min(_ACTION_BATCH, draws - start)
        batch = np.tile(identity, (count, 1))
        for rows in groups:
            if len(rows) > 1:
                order = np.argsort(rng.random((count, len(rows))), axis=1)
                batch[:, rows] = rows[order]
        yield batch


def _combine(quantized: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, int]]:
    """Inclusive component upper-tail counts and their per-allocation minimum."""
    tails = {
        c: len(values) - np.searchsorted(np.sort(values), values, side="left")
        for c, values in quantized.items()
    }
    return np.minimum.reduce(list(tails.values())), {c: int(r[0]) for c, r in tails.items()}


def _holm(values: dict[str, Fraction]) -> dict[str, Fraction]:
    adjusted = {}
    running = Fraction(0)
    for i, name in enumerate(sorted(values, key=lambda key: (values[key], key))):
        running = min(Fraction(1), max(running, (len(values) - i) * values[name]))
        adjusted[name] = running
    return adjusted


def _target_values(data: pd.DataFrame, spec: dict[str, Any]) -> tuple[pd.Series, np.ndarray]:
    name, kind = spec["name"], spec["type"]
    if kind not in {"binary", "continuous", "ordinal"}:
        raise ValueError(
            f"{name}: Q2 supports binary, continuous and numerically coded ordinal targets"
        )
    if name not in data:
        raise ValueError(f"target column {name!r} is missing")
    scope = scope_mask(data, spec).to_numpy()
    value = data[name].where(scope)
    levels = spec.get("levels")
    if levels is not None:
        if len(levels) != len(set(levels)) or value.dropna().isin(levels).eq(False).any():
            raise ValueError(f"{name}: invalid or undeclared category levels")
    if kind == "binary":
        labels = levels if levels is not None else [0, 1]
        if len(labels) != 2 or not value.dropna().isin(labels).all():
            raise ValueError(f"{name}: binary targets require two declared levels or 0/1 values")
        value = value.map({lab: code for code, lab in enumerate(labels)})
    elif kind == "ordinal":
        if levels is None or len(levels) < 2:
            raise ValueError(f"{name}: declare the ordered levels of an ordinal target")
        codes = spec.get("codes", levels)
        if len(codes) != len(levels) or any(
            isinstance(c, (bool, str)) or not isinstance(c, (float, int, np.number)) for c in codes
        ):
            raise ValueError(f"{name}: ordinal text levels require explicit numeric codes")
        codes = np.asarray(codes, dtype=float)
        if not np.isfinite(codes).all() or not np.all(np.diff(codes) > 0):
            raise ValueError(f"{name}: ordinal codes must be finite and strictly increasing")
        value = value.map(dict(zip(levels, codes)))
    value = pd.to_numeric(value, errors="raise").astype(float)
    if np.isinf(value.to_numpy()).any():
        raise ValueError(f"{name}: infinite target value")
    return value, scope


def _test_target(
    x: np.ndarray,
    z: np.ndarray,
    groups: list[np.ndarray],
    kind: str,
    draws: int,
    seed: int,
    keep_reference: bool,
) -> tuple[dict, list[dict], pd.DataFrame | None]:
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        plan = _Components(x, z, groups, kind)
        diagnostics = []
        for c in _COMPONENTS:
            diagnostics.append(
                {
                    "component": c,
                    "active": plan.active[c],
                    "scale": plan.scales[c],
                    "quantization_bits": 40 if c in ("K", "Q") else 32,
                }
            )
        info = {
            "status": "no_test",
            "spline_rank": plan.rank,
            "spline_residual_df": plan.df,
            "active_components": "".join(c for c in _COMPONENTS if plan.active[c]),
            "kernel_shift": plan.kernel_shift,
        }
        if not any(plan.active.values()):
            return info, diagnostics, None
        exact = _orbit_size(x, groups) <= _EXACT_LIMIT
        chunks: dict[str, list[np.ndarray]] = {c: [] for c in _COMPONENTS if plan.active[c]}
        observed_raw = {}
        for actions in _batches(x, groups, exact, draws, seed):
            raw = plan.evaluate(actions)
            if not observed_raw:
                observed_raw = {c: float(v[0]) for c, v in raw.items()}
            for c, values in plan.quantize(raw).items():
                chunks[c].append(values)
    quantized = {c: np.concatenate(parts) for c, parts in chunks.items()}
    minimum, observed_tails = _combine(quantized)
    numerator = int(np.count_nonzero(minimum <= minimum[0]))
    size = len(minimum)
    info.update(
        status="tested",
        reference_mode="exact" if exact else "monte_carlo",
        reference_size=size,
        numerator=numerator,
        p_raw=numerator / size,
        reference_floor=float(np.count_nonzero(minimum == minimum.min()) / size),
    )
    for row in diagnostics:
        c = row["component"]
        if row["active"]:
            row.update(
                observed_statistic=observed_raw[c],
                observed_quantized=int(quantized[c][0]),
                observed_tail_count=observed_tails[c],
                component_p=observed_tails[c] / size,
            )
    reference = None
    if keep_reference:
        reference = pd.DataFrame(quantized)
        reference.insert(0, "allocation", np.arange(size))
        reference["minimum_tail_count"] = minimum
    return info, diagnostics, reference


def run_q2(
    metadata: pd.DataFrame, predictions: pd.DataFrame, config: dict
) -> dict[str, pd.DataFrame]:
    """Test conditional association separately for each fixed score and target.

    Rank the full external score roster before restricting to measured rows.
    Configure `targets`, an optional `seed`, `n_permutations` (default 9,999)
    and `return_reference`. Within each model the configured targets constitute
    one prespecified Holm family. See docs/methods-q2.md for result definitions.
    """
    validate_metadata(metadata)
    if unknown := set(config) - {
        "targets",
        "seed",
        "per_test_seeds",
        "n_permutations",
        "return_reference",
        "score_orientation",
    }:
        raise ValueError(f"Unknown Q2 configuration keys: {sorted(unknown)}")
    validate_predictions(predictions, metadata)
    roster = metadata.loc[metadata.partition.eq("external")].copy()
    if not len(roster) or not len(predictions):
        raise ValueError("Q2 requires external samples and predictions")
    roster = roster.sort_values("sample_id", key=lambda column: column.astype(str)).reset_index(
        drop=True
    )
    if not roster.sample_id.astype(str).is_unique:
        raise ValueError("external sample_id labels must remain distinct as strings")
    targets = config.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ValueError("Q2 requires a nonempty list of target specifications")
    if not all(
        isinstance(s, dict) and isinstance(s.get("name"), str) and "type" in s for s in targets
    ):
        raise ValueError("each target must have a name and type")
    if len({s["name"] for s in targets}) != len(targets):
        raise ValueError("duplicate target name in Holm family")
    seed = config.get("seed", 0)
    draws = config.get("n_permutations", 9999)
    keep = config.get("return_reference", False)
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("seed must be an integer in [0, 2**128)")
    if type(draws) is not int or draws < 1:
        raise ValueError("n_permutations must be a positive integer")
    if type(keep) is not bool:
        raise ValueError("return_reference must be Boolean")
    seeds = config.get("per_test_seeds", {})
    target_names = {spec["name"] for spec in targets}
    if not isinstance(seeds, dict) or set(seeds).difference(predictions.model.unique()):
        raise ValueError("per_test_seeds must map declared models to target seed mappings")
    for overrides in seeds.values():
        if (
            not isinstance(overrides, dict)
            or set(overrides).difference(target_names)
            or any(type(v) is not int or not 0 <= v < 2**128 for v in overrides.values())
        ):
            raise ValueError(
                "per_test_seeds requires known targets and unsigned 128-bit integer seeds"
            )
    orientation = config.get("score_orientation", {})
    if (
        not isinstance(orientation, dict)
        or set(orientation).difference(predictions.model.unique())
        or any(type(v) is not int or v not in (-1, 1) for v in orientation.values())
    ):
        raise ValueError("score_orientation must map declared model names to +1 or -1")

    test_rows, component_rows, ranked, cell_rows, references = [], [], [], [], []
    prepared = [_target_values(roster, spec) for spec in targets]
    for model, source in predictions.groupby("model", sort=True):
        scores = source.set_index("sample_id").score.reindex(roster.sample_id)
        if not np.isfinite(pd.to_numeric(scores, errors="raise").to_numpy(dtype=float)).all():
            raise ValueError(f"{model}: one finite score is required for every external sample")
        sign = orientation.get(model, 1)
        x = _normal_scores(sign * scores.astype(float))
        ranked.append(
            pd.DataFrame(
                {
                    "model": model,
                    "sample_id": roster.sample_id,
                    "orientation": sign,
                    "normal_score": x,
                }
            )
        )
        family: list[dict] = []
        for spec, (target, scope) in zip(targets, prepared):
            key = {"model": model, "target": spec["name"]}
            test_seed = seeds.get(model, {}).get(spec["name"], seed)
            valid = target.notna() & roster.cohort.notna()
            selected = roster.loc[valid, ["cohort", "outcome"]].reset_index(drop=True)
            groups = sorted(
                selected.groupby(["outcome", "cohort"], sort=False, observed=True).indices.items(),
                key=lambda item: int(item[1][0]),
            )
            for (outcome, cohort), rows in groups:
                cell_rows.append(dict(**key, outcome=outcome, cohort=cohort, n=len(rows)))
            row = dict(
                **key,
                n_roster=len(roster),
                n_in_scope=int(scope.sum()),
                n_measured=int(target.notna().sum()),
                n_selected=int(valid.sum()),
                n_cells=len(groups),
                seed=str(test_seed),
                reference_mode=None,
                reference_size=0,
                numerator=None,
                reference_floor=np.nan,
                spline_rank=None,
                spline_residual_df=None,
                active_components="",
                kernel_shift=np.nan,
                p_raw=np.nan,
                p_adjusted=np.nan,
                reject=None,
                error="",
            )
            try:
                info, components, reference = _test_target(
                    x[valid],
                    target[valid].to_numpy(dtype=float),
                    [r for _, r in groups],
                    spec["type"],
                    draws,
                    test_seed,
                    keep,
                )
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                row.update(status="numerical_failure", error=str(exc))
            else:
                row.update(info)
                component_rows.extend(dict(**key, **entry) for entry in components)
                if reference is not None:
                    references.append(reference.assign(**key))
            family.append(row)
        failed = any(row["status"] == "numerical_failure" for row in family)
        if not failed:
            pairs = {
                row["target"]: Fraction(row["numerator"], row["reference_size"])
                if row["status"] == "tested"
                else Fraction(1)
                for row in family
            }
            adjusted = _holm(pairs)
            for row in family:
                p = adjusted[row["target"]]
                row.update(
                    p_adjusted=float(p), reject=row["status"] == "tested" and p <= Fraction(1, 20)
                )
        for row in family:
            row["family_status"] = "undecided" if failed else "complete"
        test_rows.extend(family)

    tables = {
        "tests": pd.DataFrame(test_rows),
        "components": pd.DataFrame.from_records(
            component_rows,
            columns=[
                "model",
                "target",
                "component",
                "active",
                "scale",
                "quantization_bits",
                "observed_statistic",
                "observed_quantized",
                "observed_tail_count",
                "component_p",
            ],
        ),
        "ranked_scores": pd.concat(ranked, ignore_index=True),
        "cells": pd.DataFrame.from_records(
            cell_rows, columns=["model", "target", "outcome", "cohort", "n"]
        ),
    }
    if keep:
        tables["reference"] = (
            pd.concat(references, ignore_index=True) if references else pd.DataFrame()
        ).reindex(columns=["model", "target", "allocation", *_COMPONENTS, "minimum_tail_count"])
    return tables


def simulate_q2_null(
    cell_sizes: list[int],
    *,
    inclusion_probability: float = 1.0,
    replicates: int = 6000,
    n_permutations: int = 9999,
    seed: int = 0,
) -> pd.DataFrame:
    """Simulate the Gaussian conditional null of Supplementary Table S4B.

    Supply the fixed occupancies of the outcome-by-provenance cells, largest
    first. Every replicate has independent Gaussian scores and target errors,
    a fixed cell-specific target mean, and an independent availability mask.
    Each row reports the marginal single-target test for a new cohort.
    """
    if not cell_sizes or any(type(v) is not int or v < 1 for v in cell_sizes):
        raise ValueError("provide a positive integer size for each cell")
    if sorted(cell_sizes, reverse=True) != list(cell_sizes):
        raise ValueError("supply cell sizes in descending order")
    if not np.isfinite(inclusion_probability) or not 0 < inclusion_probability <= 1:
        raise ValueError("inclusion_probability must be in (0, 1]")
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if type(n_permutations) is not int or n_permutations < 1:
        raise ValueError("n_permutations must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    master = np.random.SeedSequence(seed)
    cells = np.repeat(np.arange(len(cell_sizes)), cell_sizes)
    means = 0.25 * (cells - (len(cell_sizes) - 1) / 2)
    rows = []
    for i in range(replicates):
        data_stream, perm_stream = master.spawn(2)
        rng = np.random.default_rng(data_stream)
        x = _normal_scores(pd.Series(rng.standard_normal(len(cells))))
        z = means + rng.standard_normal(len(cells))
        measured = rng.random(len(cells)) < inclusion_probability
        selected = cells[measured]
        groups = [np.flatnonzero(selected == c) for c in np.unique(selected)]
        perm_seed = int(perm_stream.generate_state(1, dtype=np.uint64)[0])
        result, _, _ = _test_target(
            x[measured], z[measured], groups, "continuous", n_permutations, perm_seed, False
        )
        p = result.get("p_raw", np.nan)
        rows.append(
            {
                "replicate": i,
                "status": result["status"],
                "n_selected": int(measured.sum()),
                "p_raw": p,
                "reject": bool(p <= 0.05),
                "reference_size": result.get("reference_size", 0),
            }
        )
    return pd.DataFrame(rows)
