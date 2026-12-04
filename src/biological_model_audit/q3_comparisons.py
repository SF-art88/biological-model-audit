"""Paired, site-weighted comparisons of two representation layers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import t

_KEYS = ["model", "layer", "target", "components"]
_COLUMNS = [
    "model",
    "reference_layer",
    "comparison_layer",
    "target",
    "components",
    "n",
    "groups",
    "reference_percent",
    "comparison_percent",
    "difference_pp",
    "jackknife_se_pp",
    "lower_pp",
    "upper_pp",
    "status",
]


def compare_layers(
    tables: Mapping[str, pd.DataFrame],
    layer_pairs: Sequence[Mapping[str, str]],
) -> pd.DataFrame:
    """Compare percentage gains on identical group holdouts with equal group weights.

    Each pair has `model`, `reference` and `comparison`. Differences are
    comparison minus reference, in percentage points. The t interval uses
    paired delete-one-group retuning and refit estimates from both layers.
    """
    if not layer_pairs:
        return pd.DataFrame(columns=_COLUMNS)
    risks = tables["risks"]
    pred = tables["predictions"]
    deleted = tables["deletions"]
    risks = risks.loc[risks.design.eq("group") & risks.weighting.eq("group")]
    if risks.duplicated(_KEYS).any():
        raise ValueError("Duplicate site-weighted risk for a layer setting")
    by_layer = {
        key: g.set_index("sample_id").sort_index()
        for key, g in pred.loc[pred.design.eq("group")].groupby(_KEYS)
    }
    by_omission = {}
    if not deleted.empty:
        deletions = deleted.loc[deleted.design.eq("group") & deleted.weighting.eq("group")]
        by_omission = {
            key: g.set_index("omitted_group").incremental_percent
            for key, g in deletions.groupby(_KEYS)
        }
    records = []
    for pair in layer_pairs:
        if set(pair) != {"model", "reference", "comparison"}:
            raise ValueError("Each layer pair requires model, reference and comparison")
        model, first, second = pair["model"], pair["reference"], pair["comparison"]
        if first == second:
            raise ValueError("Specify two different layers for comparison")
        chosen = risks.loc[risks.model.eq(model) & risks.layer.isin([first, second])]
        if chosen.empty:
            raise ValueError(f"No group-holdout, group-weighted risks for requested pair {pair}")
        for (target, components), subset in chosen.groupby(["target", "components"]):
            row = dict(
                model=model,
                reference_layer=first,
                comparison_layer=second,
                target=target,
                components=components,
            )
            records.append(row)
            a_key, b_key = (model, first, target, components), (model, second, target, components)
            a, b = by_layer.get(a_key), by_layer.get(b_key)
            gains = subset.set_index("layer").incremental_percent.reindex([first, second])
            if a is None or b is None or not np.isfinite(gains.to_numpy(dtype=float)).all():
                row["status"] = "unavailable_layer_gain"
                continue
            if a.index.has_duplicates or b.index.has_duplicates:
                raise ValueError("Duplicate sample in layer predictions")
            paired = (
                a.index.equals(b.index)
                and a[["cohort", "fold"]].equals(b[["cohort", "fold"]])
                and np.allclose(a.baseline_loss, b.baseline_loss, rtol=1e-9, atol=1e-12)
            )
            if not paired:
                row["status"] = "unmatched_evaluation"
                continue
            groups = pd.Index(a.cohort.unique())
            difference = gains[second] - gains[first]
            row.update(
                n=len(a),
                groups=len(groups),
                reference_percent=gains[first],
                comparison_percent=gains[second],
                difference_pp=difference,
            )
            da, db = by_omission.get(a_key), by_omission.get(b_key)
            if da is None or db is None or len(groups) < 2:
                row["status"] = "incomplete_paired_refits"
                continue
            if da.index.has_duplicates or db.index.has_duplicates:
                raise ValueError("Duplicate delete-one-group refit for a layer")
            if set(da.index) != set(groups) or set(db.index) != set(groups):
                row["status"] = "incomplete_paired_refits"
                continue
            paired_gains = (db.reindex(groups) - da.reindex(groups)).to_numpy(dtype=float)
            if not np.isfinite(paired_gains).all():
                row["status"] = "incomplete_paired_refits"
                continue
            g = len(groups)
            se = np.sqrt((g - 1) / g * np.sum((paired_gains - paired_gains.mean()) ** 2))
            radius = t.ppf(0.975, g - 1) * se
            row.update(
                status="ok",
                jackknife_se_pp=se,
                lower_pp=difference - radius,
                upper_pp=difference + radius,
            )
    return pd.DataFrame(records, columns=_COLUMNS)
