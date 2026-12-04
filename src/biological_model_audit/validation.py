"""Validation of the shared input tables. All checks preserve incoming row order."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def require_columns(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    """Require a table with unique column labels and the named columns."""
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError(f"{label} must be a DataFrame with unique column names")
    if missing := set(columns).difference(frame.columns):
        raise ValueError(f"{label} is missing columns {sorted(missing)}")


def validate_keys(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    """Reject null, blank, or duplicated keys before matching samples."""
    require_columns(frame, columns, label)
    for column in columns:
        values = frame[column]
        if values.isna().any() or values.astype(str).str.strip().eq("").any():
            raise ValueError(f"{label}: missing or blank {column}")
    if frame.duplicated(list(columns)).any():
        raise ValueError(f"{label}: duplicate key ({', '.join(columns)})")


def validate_metadata(metadata: pd.DataFrame) -> None:
    """Check subject identity, disjoint partitions and binary reference outcomes."""
    validate_keys(metadata, ["sample_id"], "metadata")
    require_columns(metadata, ["partition", "outcome", "cohort"], "metadata")
    if metadata.empty or not metadata.partition.isin(["development", "external"]).all():
        raise ValueError("metadata requires development or external partition labels")
    if not metadata.outcome.isin([0, 1]).all():
        raise ValueError("outcome must be observed and coded 0 or 1")
    provenance = metadata.cohort.dropna()
    if provenance.astype(str).str.strip().eq("").any():
        raise ValueError("use a missing value for unrecorded cohort")


def validate_predictions(
    predictions: pd.DataFrame, metadata: pd.DataFrame, *, required: Sequence[str] = ("score",)
) -> None:
    """Check frozen outputs, including the probability scale when requested."""
    validate_keys(predictions, ["sample_id", "model"], "predictions")
    require_columns(predictions, required, "predictions")
    if not predictions.sample_id.isin(metadata.sample_id).all():
        raise ValueError("predictions contain sample identifiers absent from metadata")
    for column in required:
        values = pd.to_numeric(predictions[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"predictions contain nonfinite {column}")
        if column == "probability" and ((values < 0) | (values > 1)).any():
            raise ValueError("probability must be between zero and one")


def validate_representations(representations: pd.DataFrame, metadata: pd.DataFrame) -> None:
    """Check the sample/model/layer index of a wide representation table."""
    validate_keys(representations, ["sample_id", "model", "layer"], "representations")
    if not representations.sample_id.isin(metadata.sample_id).all():
        raise ValueError("representations contain sample identifiers absent from metadata")


def scope_mask(metadata: pd.DataFrame, target: Mapping) -> pd.Series:
    """Return the prespecified analytic scope before applying measurement availability."""
    if unknown := set(target) - {
        "name",
        "type",
        "scope",
        "levels",
        "contrast",
        "extra_strata",
        "slope_unit",
        "codes",
    }:
        raise ValueError(f"Unknown target configuration keys: {sorted(unknown)}")
    column = target.get("scope")
    if column is None:
        return pd.Series(True, index=metadata.index)
    require_columns(metadata, [column], "target scope")
    if not metadata[column].isin([False, True]).all():
        raise ValueError(f"target scope {column!r} must contain observed bool or 0/1 values")
    return metadata[column].astype(bool)
