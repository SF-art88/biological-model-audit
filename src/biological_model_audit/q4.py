"""Donor Replacement Response Audit for a frozen binary-outcome predictor."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .q4_edit import ComponentMap, _roster, component_map_from_table, generate_edits
from .validation import (
    require_columns,
    scope_mask,
    validate_keys,
    validate_metadata,
    validate_predictions,
)

__all__ = ["ComponentMap", "component_map_from_table", "generate_edits", "run_q4", "validate_pairs"]

SETTING = ["model", "layer", "components"]
BINARY_METRICS = ["contrast", "absolute_contrast", "absolute_change", "brier_bank0", "brier_bank1"]
CONTINUOUS_METRICS = ["slope", "absolute_change", "brier_change"]


def validate_pairs(
    metadata: pd.DataFrame, predictions: pd.DataFrame, edits: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify the complete nonself outcome-by-provenance graph separately for each setting."""
    validate_metadata(metadata)
    validate_predictions(predictions, metadata, required=())
    require_columns(predictions, ["probability"], "Q4 predictions")
    key = [*SETTING, "sample_id", "donor_id"]
    require_columns(edits, [*key, "edited_score"], "edits")
    validate_keys(edits, key, "edits")
    ext = metadata.loc[metadata.partition == "external"].set_index("sample_id")
    if ext.empty:
        raise ValueError("Q4 needs an external audit roster.")
    ext = ext.loc[ext.cohort.notna()]
    pairs = edits.copy()
    if not pairs.model.isin(predictions.model).all():
        raise ValueError("Edited pairs refer to a model absent from predictions.")
    if not pairs.sample_id.isin(ext.index).all() or not pairs.donor_id.isin(ext.index).all():
        raise ValueError(
            "Both members of every pair must be external samples with recorded provenance."
        )
    if pairs.sample_id.eq(pairs.donor_id).any():
        raise ValueError("A self-match is not a donor replacement.")
    k = pd.to_numeric(pairs.components, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(k).all() or np.any((k < 1) | (k != np.floor(k))):
        raise ValueError("components must contain positive integer counts.")
    pairs["components"] = k.astype(int)
    if pairs.duplicated(key).any():
        raise ValueError("Duplicate directed edit for this component count.")
    h = pd.to_numeric(pairs.edited_score, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(h).all() or np.any((h < 0) | (h > 1)):
        raise ValueError("edited_score must be a finite positive-class probability in [0, 1].")
    pairs["edited_score"] = h
    for col in ("cohort", "outcome"):
        value = pairs.sample_id.map(ext[col])
        if not value.eq(pairs.donor_id.map(ext[col])).all():
            raise ValueError(f"Donor and recipient must match on {col}.")
        pairs[col] = value
    sizes = ext.groupby(["cohort", "outcome"], observed=True).size()
    expected = int((sizes * (sizes - 1)).sum())
    if (pairs.groupby(SETTING, observed=True).size() != expected).any():
        raise ValueError(
            "A setting lacks the complete within-outcome, within-cohort directed pair graph."
        )
    for model in pairs.model.unique():
        _roster(metadata, predictions, model)
    p = predictions.set_index(["model", "sample_id"]).probability
    pairs["probability"] = p.reindex(
        pd.MultiIndex.from_frame(pairs[["model", "sample_id"]])
    ).to_numpy()
    if "original_probability" in pairs:
        # The paired loss uses two native returns. A saved benchmark can differ from
        # the unedited return at the last bit, even when the replay check passes.
        original = pd.to_numeric(pairs.original_probability, errors="raise")
        if not np.isfinite(original).all() or not original.between(0, 1).all():
            raise ValueError("original_probability must be a finite probability.")
        if (pairs.groupby([*SETTING, "sample_id"]).original_probability.nunique() > 1).any():
            raise ValueError(
                "The unedited native probability cannot vary across a recipient's donors."
            )
        tolerances = {}
        for key, default in [("replay_atol", 1e-7), ("replay_rtol", 1e-6)]:
            tolerance = pd.to_numeric(pairs[key], errors="raise") if key in pairs else default
            if not np.isfinite(tolerance).all() or np.any(tolerance < 0):
                raise ValueError("Invalid recorded original-probability replay tolerances.")
            if key in pairs and (pairs.groupby(SETTING)[key].nunique() != 1).any():
                raise ValueError("Replay tolerances must be fixed within each setting.")
            tolerances[key] = tolerance
        benchmark = pairs.probability.astype(float)
        if np.any(
            abs(original - benchmark)
            > tolerances["replay_atol"] + tolerances["replay_rtol"] * abs(benchmark)
        ):
            raise ValueError(
                "The native unedited probability disagrees with the independent benchmark."
            )
        pairs["probability"] = original.to_numpy(dtype=float)
    return ext, pairs


def _estimate(
    edges: pd.DataFrame,
    eligible: pd.DataFrame,
    target_values: pd.Series,
    target_type: str,
    levels: Sequence,
    slope_unit: float,
) -> tuple[dict, pd.DataFrame]:
    """Rebuild donor support and equal-recipient endpoints on one outcome-specific graph."""
    i = eligible.index.get_indexer(edges.sample_id)
    j = eligible.index.get_indexer(edges.donor_id)
    keep = (i >= 0) & (j >= 0)
    i, j = i[keep], j[keep]
    n = len(eligible)
    h = edges.edited_score.to_numpy(dtype=float)[keep]
    p = edges.probability.to_numpy(dtype=float)[keep]
    y = edges.outcome.to_numpy(dtype=float)[keep]
    delta = h - p
    loss = delta * (h + p - 2 * y)
    values = target_values.reindex(eligible.index).to_numpy()
    z = values[j]

    def total(v: np.ndarray | None = None) -> np.ndarray:
        return np.bincount(i, weights=v, minlength=n)

    count = total()
    row = {}
    extra = {}
    if target_type == "continuous":
        z = np.asarray(z, dtype=float)
        low, high = np.full(n, np.inf), np.full(n, -np.inf)
        np.minimum.at(low, i, z)
        np.maximum.at(high, i, z)
        mean = total(z) / np.maximum(count, 1)
        residual = z - mean[i]
        ss = total(residual**2)
        threshold = 64 * np.finfo(float).eps * np.maximum(1, np.maximum(np.abs(low), np.abs(high)))
        span = high - low
        ok = (count >= 2) & (span > threshold) & (ss > 0)
        variance_share = np.zeros(n)
        np.maximum.at(variance_share, i, residual**2 / np.where(ss[i] > 0, ss[i], 1))
        iqr = np.ptp(np.quantile(values.astype(float), [0.25, 0.75])) if n else np.nan
        row["slope"] = slope_unit * total(residual * delta)[ok] / ss[ok]
        row["absolute_change"] = total(np.abs(delta))[ok] / count[ok]
        row["brier_change"] = total(loss)[ok] / count[ok]
        row["donor_span"] = span[ok]
        row["largest_donor_variance_share"] = variance_share[ok]
        row["narrow_donor_span"] = span[ok] < 0.1 * iqr
        extra["slope_unit"] = slope_unit
        metrics = CONTINUOUS_METRICS
    else:
        banks = [z == level for level in levels]
        counts = [total(bank.astype(float)) for bank in banks]
        ok = np.logical_and.reduce([x > 0 for x in counts])
        active = ok[i]
        metrics = BINARY_METRICS if target_type == "binary" else []
        for b, (bank, size) in enumerate(zip(banks, counts, strict=True)):
            row[f"donors_bank{b}"] = size[ok].astype(int)
            extra[f"donors_bank{b}"] = len(np.unique(j[active & bank]))
            extra[f"pairs_bank{b}"] = int(np.sum(active & bank))
        if target_type == "binary":
            shift = [total(b * delta)[ok] / c[ok] for b, c in zip(banks, counts, strict=True)]
            abs_shift = [
                total(b * abs(delta))[ok] / c[ok] for b, c in zip(banks, counts, strict=True)
            ]
            row["contrast"] = shift[0] - shift[1]
            row["absolute_contrast"] = abs(row["contrast"])
            row["absolute_change"] = (abs_shift[0] + abs_shift[1]) / 2
            for b in (0, 1):
                row[f"brier_bank{b}"] = total(banks[b] * loss)[ok] / counts[b][ok]
    active = ok[i]
    supported = eligible.loc[ok]
    rows = pd.DataFrame(
        dict(sample_id=supported.index, cohort=supported.cohort.to_numpy(), pairs=count[ok], **row)
    )
    status = "ok" if ok.any() else "insufficient_donors"
    if not n:
        status = "no_measured_in_scope"
    elif target_type == "ordinal" and ok.any():
        status = "support_only"
    summary = dict(
        eligible=n,
        recipients=int(np.sum(ok)),
        donors=len(np.unique(j[active])),
        pairs=int(np.sum(active)),
        sites=int(supported.cohort.nunique()),
        status=status,
        **extra,
    )
    for metric in metrics:
        summary[metric] = float(rows[metric].mean()) if len(rows) else np.nan
    return summary, rows


def _trial_edges(edges: pd.DataFrame, eligible: pd.DataFrame, omission: str):
    if omission == "site":
        for site in eligible.cohort.unique():
            yield site, edges.loc[edges.cohort != site], eligible.loc[eligible.cohort != site]
    else:
        for person in eligible.index:
            if omission == "person":
                yield person, edges, eligible.drop(index=person)
            else:
                yield person, edges.loc[edges.donor_id != person], eligible


def _omission_ranges(deletions: pd.DataFrame, estimates: pd.DataFrame) -> pd.DataFrame:
    """Report defined trials and the greatest absolute shift from the full estimate."""
    keys = [*SETTING, "target", "outcome"]
    rows = []
    full = estimates.set_index(keys)
    for label, group in deletions.groupby([*keys, "omission"], observed=True):
        base = full.loc[label[:-1]]
        metrics = set(BINARY_METRICS + CONTINUOUS_METRICS).intersection(group.columns)
        for metric in sorted(metrics):
            if pd.isna(base.get(metric, np.nan)):
                continue
            v = group[metric].dropna()
            rows.append(
                {
                    **dict(zip([*keys, "omission"], label, strict=True)),
                    "metric": metric,
                    "full": base[metric],
                    "trials": len(group),
                    "defined": len(v),
                    "minimum": v.min(),
                    "maximum": v.max(),
                    "max_abs_influence": (v - base[metric]).abs().max(),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            *keys,
            "omission",
            "metric",
            "full",
            "trials",
            "defined",
            "minimum",
            "maximum",
            "max_abs_influence",
        ],
    )


def run_q4(
    metadata: pd.DataFrame,
    predictions: pd.DataFrame,
    config: dict,
    *,
    edits: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Summarize verified native donor edits, conditional on outcome and provenance.

    Supply the complete pair table for each model/layer/component setting. Omission
    trials rebuild target support after removing each site, person or donor. Binary
    endpoints are in probability units and continuous slopes in probability units per
    configured target increment. Ordered targets receive an all-bank support check.
    """
    if edits is None:
        raise ValueError("Q4 needs edited probabilities from the original frozen predictor.")
    if extra := config.keys() - {"targets", "omissions", "settings", "seed"}:
        raise ValueError(f"Unknown Q4 configuration options: {sorted(extra)}")
    ext, pairs = validate_pairs(metadata, predictions, edits)
    external = metadata.loc[metadata.partition.eq("external")].set_index("sample_id")
    targets = config.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ValueError("Q4 needs a nonempty targets list.")
    names = [target["name"] for target in targets]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate targets in Q4 configuration.")
    omissions = config.get("omissions", ["person", "site", "donor"])
    if (
        not isinstance(omissions, list)
        or len(set(omissions)) != len(omissions)
        or not set(omissions).issubset({"person", "site", "donor"})
    ):
        raise ValueError("omissions must list unique choices from person, site and donor.")
    settings = list(pairs.groupby(SETTING, sort=True, observed=True))
    requested = config.get("settings", [])
    if requested:
        planned = pd.DataFrame(requested)
        validate_keys(planned, SETTING, "settings")
        if not planned.components.map(
            lambda n: isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n >= 1
        ).all():
            raise ValueError("settings requires positive integer component counts.")
        if settings and set(planned[SETTING].itertuples(index=False, name=None)) != {
            label for label, _ in settings
        }:
            raise ValueError("The declared settings and supplied edit table do not agree.")
    if not settings:
        # With isolated cells no pair records can identify a model, layer or prefix.
        if not requested:
            raise ValueError(
                "No edits identify a setting. Declare settings for a roster of isolated cells."
            )
        sizes = ext.groupby(["cohort", "outcome"], observed=True).size()
        if sizes.max() > 1:
            raise ValueError("Empty edits do not cover this roster's supported pairs.")
        for setting in requested:
            _roster(metadata, predictions, setting["model"])
            settings.append((tuple(setting[key] for key in SETTING), pairs))
    summaries, recipient_rows, trials = [], [], []
    for spec in targets:
        name, kind = spec["name"], spec["type"]
        if name not in ext or kind not in {"continuous", "binary", "ordinal"}:
            raise ValueError(f"Unsupported Q4 target or type: {name!r}, {kind!r}.")
        levels = spec.get("levels", [0, 1] if kind == "binary" else [])
        if kind != "continuous" and (
            len(set(levels)) != len(levels)
            or pd.isna(levels).any()
            or (kind == "binary" and len(levels) != 2)
            or (kind == "ordinal" and len(levels) < 3)
        ):
            raise ValueError(
                "Binary targets require two ordered banks; ordinal targets require all declared levels."
            )
        full_scope = scope_mask(external, spec)
        scope = full_scope.reindex(ext.index)
        unknown = full_scope & external[name].notna() & external.cohort.isna()
        present = scope & ext[name].notna()
        values = ext.loc[present, name]
        unit = float(spec.get("slope_unit", 1))
        if not np.isfinite(unit) or unit <= 0:
            raise ValueError("slope_unit must be finite and positive.")
        if kind == "continuous":
            values = pd.to_numeric(values, errors="raise")
            if not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError(f"Continuous target {name} contains nonfinite measured values.")
        elif not values.isin(levels).all():
            raise ValueError(f"Observed {name} values fall outside its declared bank levels.")
        for setting, all_edges in settings:
            for outcome in [0, 1]:
                eligible = ext.loc[present & (ext.outcome == outcome)]
                edges = all_edges.loc[all_edges.outcome.eq(outcome)]
                label = dict(zip(SETTING, setting, strict=True), target=name, outcome=outcome)
                summary, rows = _estimate(edges, eligible, values, kind, levels, unit)
                summary["excluded_unknown_provenance"] = int(
                    (unknown & external.outcome.eq(outcome)).sum()
                )
                if not (full_scope & external.outcome.eq(outcome)).any():
                    summary["status"] = "outside_scope_or_absent_outcome"
                elif not len(eligible) and summary["excluded_unknown_provenance"]:
                    summary["status"] = "no_measured_with_known_provenance"
                summaries.append({**label, **summary})
                if len(rows):
                    recipient_rows.append(rows.assign(**label))
                    for omission in omissions:
                        for omitted, trial, remaining in _trial_edges(edges, eligible, omission):
                            result, _ = _estimate(trial, remaining, values, kind, levels, unit)
                            trials.append(
                                dict(**label, omission=omission, omitted=omitted, **result)
                            )
    result = pd.DataFrame(summaries)
    participants = (
        pd.concat(recipient_rows, ignore_index=True)
        if recipient_rows
        else pd.DataFrame(columns=[*SETTING, "target", "outcome", "sample_id"])
    )
    deletion = (
        pd.DataFrame(trials)
        if trials
        else pd.DataFrame(columns=[*SETTING, "target", "outcome", "omission", "omitted", "status"])
    )
    return {
        "summary": result,
        "recipients": participants,
        "omissions": deletion,
        "omission_ranges": _omission_ranges(deletion, result),
    }
