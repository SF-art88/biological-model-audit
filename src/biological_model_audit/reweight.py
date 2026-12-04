"""Restriction of saved, paired Q3 losses to supported Q4 recipients."""

from __future__ import annotations

import numpy as np
import pandas as pd

_SETTING = ["model", "layer", "components", "target"]
_METRICS = ["baseline_loss", "enriched_loss", "reference_loss", "summary_loss"]
_COLUMNS = [
    *_SETTING,
    "recipient_layer",
    "outcome",
    "design",
    "n",
    "groups",
    "status",
    *_METRICS,
    "incremental_gain",
    "incremental_percent",
    "standalone_percent",
]


def reweight_q3(
    predictions: pd.DataFrame,
    recipients: pd.DataFrame,
    *,
    recipient_layer: str | None = None,
    design: str = "group",
) -> pd.DataFrame:
    """Average saved Q3 test losses over Q4-supported recipients within each outcome.

    Pass the Q3 `predictions` and Q4 `recipients` tables. By default, layer names
    match. To evaluate multiple Q3 layers on one recipient set, explicitly name
    its Q4 layer. Each supported patient receives one vote, regardless of the
    numbers of matched donors and eligible patients at their site.
    """
    if design not in {"group", "patient"}:
        raise ValueError("design must be 'group' or 'patient'")
    for frame, fields, label in (
        (predictions, [*_SETTING, "sample_id", "cohort", "design", *_METRICS], "Q3 predictions"),
        (recipients, [*_SETTING, "sample_id", "outcome"], "Q4 recipients"),
    ):
        missing = set(fields).difference(frame)
        if missing:
            raise ValueError(f"{label} missing columns: {sorted(missing)}")
        if frame[[*_SETTING, "sample_id"]].isna().any().any():
            raise ValueError(f"{label} contains missing keys")

    saved = predictions.loc[predictions.design.eq(design)]
    if saved.duplicated([*_SETTING, "sample_id"]).any():
        raise ValueError("Q3 predictions require one held-out loss per setting and sample")
    if recipients.duplicated([*_SETTING, "sample_id"]).any():
        raise ValueError("Q4 recipients require one row per setting and sample")
    if not recipients.outcome.isin([0, 1]).all():
        raise ValueError("Q4 recipient outcomes must be binary")
    for name in ("outcome", "cohort"):
        if name in saved and name in recipients:
            labels = pd.concat([saved[["sample_id", name]], recipients[["sample_id", name]]])
            if labels[name].isna().any() or labels.groupby("sample_id")[name].nunique().gt(1).any():
                raise ValueError(f"Inconsistent {name} for a matched sample")
    if recipient_layer is not None:
        recipients = recipients.loc[recipients.layer.eq(recipient_layer)]
        if recipients.empty:
            raise ValueError(f"No supported Q4 recipients at layer {recipient_layer!r}")
    eligible = {key: group for key, group in recipients.groupby(_SETTING, sort=False)}
    losses_by_setting = {
        key: group.set_index("sample_id") for key, group in saved.groupby(_SETTING, sort=True)
    }
    settings = list(losses_by_setting)
    if recipient_layer is None:
        settings.extend(key for key in eligible if key not in losses_by_setting)
    rows = []
    for model, layer, components, target in settings:
        source = layer if recipient_layer is None else recipient_layer
        support = eligible.get((model, source, components, target))
        losses = losses_by_setting.get((model, layer, components, target))
        for outcome in (0, 1):
            ids = [] if support is None else support.loc[support.outcome.eq(outcome), "sample_id"]
            row = dict(
                model=model,
                layer=layer,
                components=components,
                target=target,
                recipient_layer=source,
                outcome=outcome,
                design=design,
                n=len(ids),
            )
            rows.append(row)
            if len(ids) == 0:
                row["status"] = "no_supported_recipients"
                continue
            if losses is None or not pd.Index(ids).isin(losses.index).all():
                row["status"] = "missing_recipient_predictions"
                continue
            paired = losses.loc[ids]
            if not np.isfinite(paired[_METRICS].to_numpy(dtype=float)).all():
                row["status"] = "incomplete_paired_losses"
                continue
            means = paired[_METRICS].mean()
            gain = means.baseline_loss - means.enriched_loss
            row.update(means.to_dict())
            row.update(
                status="ok",
                groups=paired.cohort.nunique(),
                incremental_gain=gain,
                incremental_percent=100 * gain / means.baseline_loss
                if means.baseline_loss
                else np.nan,
                standalone_percent=(
                    100 * (means.reference_loss - means.summary_loss) / means.reference_loss
                    if means.reference_loss
                    else np.nan
                ),
            )
    return pd.DataFrame(rows, columns=_COLUMNS)
