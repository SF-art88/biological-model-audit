"""Donor-bank sensitivity analyses on matched recipients and directed pairs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .q4 import _estimate, validate_pairs


def bank_sensitivity(
    metadata: pd.DataFrame,
    predictions: pd.DataFrame,
    edits: pd.DataFrame,
    *,
    target: str,
    levels: Sequence = (0, 1),
    match: str | None = None,
    require_in_range: bool = False,
    alternate_target: str | None = None,
    alternate_levels: Sequence = (0, 1),
    scope_column: str | None = None,
) -> pd.DataFrame:
    """Compare native-probability contrasts on a common recipient set.

    For a pair restriction, the original graph is evaluated on the recipients
    retaining both banks. For alternative bank labels, both definitions use
    precisely the same edges and recipients. These are separate comparisons.
    Levels are ordered bank 0, bank 1. All probabilities are on the unit scale.
    """
    meta, pairs = validate_pairs(metadata, predictions, edits)
    if alternate_target is None and not require_in_range and match is None:
        raise ValueError("Provide a pair restriction or alternate bank column")
    if alternate_target is not None and (require_in_range or match is not None):
        raise ValueError("Use separate calls for restriction and alternate banking")
    if alternate_target == target:
        raise ValueError("Alternate banking requires a second target")
    fields = [target, match, alternate_target, scope_column]
    if any(column not in meta for column in fields if column is not None):
        raise ValueError("A requested sensitivity column is missing from metadata")
    if require_in_range and (
        "in_range" not in pairs or not pairs.in_range.isin([True, False]).all()
    ):
        raise ValueError("Range restriction requires a complete Boolean in_range column")
    if scope_column is not None:
        if not meta[scope_column].isin([True, False]).all():
            raise ValueError("scope_column requires a complete Boolean indicator")
        meta = meta.loc[meta[scope_column].astype(bool)]
    for column, ordered in [(target, levels), (alternate_target, alternate_levels)]:
        if column is None:
            continue
        if len(ordered) != 2 or len(set(ordered)) != 2 or pd.isna(list(ordered)).any():
            raise ValueError("Binary contrasts require two distinct nonmissing levels")
        if not meta[column].dropna().isin(ordered).all():
            raise ValueError(f"Unrecognised bank level for {column}")
    measures = [
        "recipients",
        "sites",
        "donors",
        "pairs",
        "contrast",
        "absolute_change",
        "absolute_contrast",
        "brier_bank0",
        "brier_bank1",
    ]
    rows = []
    for (model, layer, components), setting in pairs.groupby(["model", "layer", "components"]):
        for outcome in sorted(meta.outcome.unique()):
            eligible = meta.loc[meta.outcome.eq(outcome) & meta[target].notna()]
            if alternate_target is not None:
                eligible = eligible.loc[eligible[alternate_target].notna()]
            original = setting.loc[
                setting.sample_id.isin(eligible.index) & setting.donor_id.isin(eligible.index)
            ]
            restricted = original
            if require_in_range:
                restricted = restricted.loc[restricted.in_range.astype(bool)]
            if match is not None:
                rec = restricted.sample_id.map(meta[match])
                donor = restricted.donor_id.map(meta[match])
                restricted = restricted.loc[rec.notna() & donor.notna() & rec.eq(donor)]
            second = alternate_target or target
            second_levels = alternate_levels if alternate_target is not None else levels
            first_ids = _supported(original, eligible[target])
            second_ids = _supported(restricted, eligible[second])
            common = first_ids.intersection(second_ids)
            # Only restrict recipients here: eligible nonrecipient donors still contribute.
            for label, graph, col, bank_levels in (
                ("original", original, target, levels),
                (
                    "alternate_banks" if alternate_target else "restricted",
                    restricted,
                    second,
                    second_levels,
                ),
            ):
                row = dict(
                    model=model,
                    layer=layer,
                    components=components,
                    outcome=outcome,
                    comparison=label,
                    target=col,
                    matched_column=match,
                    require_in_range=require_in_range,
                    bank0=bank_levels[0],
                    bank1=bank_levels[1],
                )
                rows.append(row)
                if not len(common):
                    row.update(
                        status="no_common_recipients",
                        recipients=0,
                        sites=0,
                        donors=0,
                        pairs=0,
                        contrast_magnitude=np.nan,
                    )
                    continue
                graph = graph.loc[graph.sample_id.isin(common)]
                summary, _ = _estimate(graph, eligible, eligible[col], "binary", bank_levels, 1)
                row.update({key: summary[key] for key in measures})
                row.update(status=summary["status"], contrast_magnitude=abs(summary["contrast"]))
    return pd.DataFrame(
        rows,
        columns=[
            "model",
            "layer",
            "components",
            "outcome",
            "comparison",
            "target",
            "matched_column",
            "require_in_range",
            "bank0",
            "bank1",
            "status",
            *measures,
            "contrast_magnitude",
        ],
    )


def _supported(edges: pd.DataFrame, values: pd.Series) -> pd.Index:
    """Recipient IDs with a non-empty donor bank at each measured level."""
    counts = edges.donor_id.map(values).groupby(edges.sample_id).nunique()
    return counts.index[counts.eq(2)]
