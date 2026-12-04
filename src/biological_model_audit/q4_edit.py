"""Frozen component replacement and native prediction replay (equations 10–11)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .validation import require_columns, validate_keys, validate_metadata, validate_predictions


@dataclass(frozen=True)
class ComponentMap:
    """Fixed affine summary of standardized features, with its chosen right inverse."""

    feature_names: Sequence[str]
    center: ArrayLike
    scale: ArrayLike
    loading: ArrayLike
    offset: ArrayLike | None = None
    right_inverse: ArrayLike | None = None

    def __post_init__(self) -> None:
        names = tuple(self.feature_names)
        p = len(names)
        if not names or len(set(names)) != p:
            raise ValueError("ComponentMap requires distinct, ordered feature names.")
        object.__setattr__(self, "feature_names", names)
        matrix = np.asarray(self.loading, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] != p or matrix.shape[0] == 0:
            raise ValueError("loading must have one row per component and one column per feature.")
        k = matrix.shape[0]
        if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != k:
            raise ValueError("loading must be finite and have full row rank.")
        lift = np.linalg.pinv(matrix) if self.right_inverse is None else self.right_inverse
        arrays = {
            "loading": (matrix, (k, p)),
            "center": (self.center, (p,)),
            "scale": (self.scale, (p,)),
            "offset": (np.zeros(k) if self.offset is None else self.offset, (k,)),
            "right_inverse": (lift, (p, k)),
        }
        for name, (value, shape) in arrays.items():
            arr = np.array(value, dtype=float, copy=True)
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"{name} must be finite with shape {shape}.")
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        if (self.scale <= 0).any():
            raise ValueError("Component scales must be strictly positive.")
        if not np.allclose(self.loading @ self.right_inverse, np.eye(k), atol=1e-10, rtol=0):
            raise ValueError("The supplied lift does not satisfy M @ L = I to absolute 1e-10.")

    def summary(self, features: ArrayLike) -> NDArray:
        """Compute the frozen summary U = c + M a, with observations in rows."""
        return self.offset + ((np.asarray(features) - self.center) / self.scale) @ self.loading.T

    def complement(self, features: ArrayLike) -> NDArray:
        """Compute the standardized complement retained by the edit."""
        a = (np.asarray(features) - self.center) / self.scale
        return a - (a @ self.loading.T) @ self.right_inverse.T

    def replace(
        self, recipient_features: ArrayLike, recipient_summary: ArrayLike, donor_summary: ArrayLike
    ) -> NDArray:
        """Apply the joint donor displacement in the original feature space."""
        displacement = np.asarray(donor_summary) - np.asarray(recipient_summary)
        return np.asarray(recipient_features) + (displacement @ self.right_inverse.T) * self.scale

    def affine_margin_diagnostics(self, direction: ArrayLike) -> pd.DataFrame:
        """Check w' S L for a known affine margin in original feature coordinates.

        The exact check treats the stored floating-point coefficients as rational numbers.
        Its interpretation requires a genuine affine suffix, optionally followed by a
        fixed scalar calibration. It does not certify any external predictor's structure.
        """
        w = np.asarray(direction, dtype=float)
        if w.shape != self.scale.shape or not np.isfinite(w).all():
            raise ValueError("The affine direction must be finite, with one value per feature.")
        weights = [Fraction.from_float(v) * Fraction.from_float(s) for v, s in zip(w, self.scale)]
        rows = []
        for i, column in enumerate(self.right_inverse.T, start=1):
            coupling = sum(a * Fraction.from_float(b) for a, b in zip(weights, column))
            rows.append(
                dict(component=i, margin_coupling=float(coupling), exact_zero=coupling == 0)
            )
        return pd.DataFrame(rows)


def component_map_from_table(frame: pd.DataFrame) -> ComponentMap:
    """Import one frozen model/layer map from the Q3 loadings table (or its prefix)."""
    fields = {"feature", "component", "loading", "center", "scale"}
    if not fields.issubset(frame) or frame.empty:
        raise ValueError(f"Map needs one nonempty set of {sorted(fields)} records.")
    if any(frame[key].nunique(dropna=False) > 1 for key in ("model", "layer") if key in frame):
        raise ValueError("Select a single model and layer before importing a component map.")
    if frame[list(fields)].isna().any().any() or frame.duplicated(["component", "feature"]).any():
        raise ValueError("Map entries must be complete and unique by component and feature.")
    features = frame.feature.unique().tolist()
    levels = sorted(frame.component.unique())
    matrix = frame.pivot(index="component", columns="feature", values="loading").loc[
        levels, features
    ]
    if (frame.groupby("feature")[["center", "scale"]].nunique() != 1).any().any():
        raise ValueError("The feature center and scale must agree across components.")
    stats = frame.drop_duplicates("feature").set_index("feature").loc[features]
    offset = None
    if "offset" in frame:
        if (frame.groupby("component")["offset"].nunique(dropna=False) != 1).any():
            raise ValueError("Offsets must be constant within each component.")
        offset = frame.drop_duplicates("component").set_index("component").loc[levels, "offset"]
    return ComponentMap(features, stats.center, stats.scale, matrix, offset)


def _probability(values: ArrayLike, n: int) -> NDArray:
    x = np.asarray(values, dtype=float)
    if x.shape != (n,) or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("The predictor must return one finite positive-class probability per row.")
    return x


def _roster(metadata: pd.DataFrame, predictions: pd.DataFrame, model: str) -> pd.DataFrame:
    external = metadata.partition == "external"
    if not external.any():
        raise ValueError("Q4 needs an external audit roster.")
    ext = metadata.loc[external & metadata.cohort.notna()].set_index("sample_id")
    selected = predictions.loc[predictions.model == model]
    if not ext.index.isin(selected.sample_id).all():
        raise ValueError(
            f"Model {model!r} requires a frozen probability for each external sample "
            "with recorded provenance."
        )
    p = selected.set_index("sample_id").loc[ext.index, "probability"]
    return ext.assign(probability=_probability(p, len(ext)))


def generate_edits(
    metadata: pd.DataFrame,
    predictions: pd.DataFrame,
    features: pd.DataFrame,
    component_map: ComponentMap,
    predictor: Callable[[NDArray, NDArray], ArrayLike],
    *,
    model: str,
    layer: str,
    input_dtype: str | np.dtype,
    batch_size: int = 128,
    atol: float = 1e-7,
    rtol: float = 1e-6,
    nonnegative: bool = False,
) -> dict[str, pd.DataFrame]:
    """Replay a frozen suffix on each directed, nonself within-outcome/site replacement.

    The callable receives the cast feature matrix and the recipient IDs for its rows.
    It must retain the frozen preprocessing, other recipient inputs and calibration.
    Development rows, if supplied, define coordinate-wise plausibility ranges.
    """
    dtype = np.dtype(input_dtype)
    if dtype.kind != "f" or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Declare a floating native input dtype and a positive integer batch_size.")
    if min(atol, rtol) < 0 or not np.isfinite([atol, rtol]).all():
        raise ValueError("Replay tolerances must be finite and nonnegative.")
    validate_metadata(metadata)
    validate_predictions(predictions, metadata, required=())
    require_columns(predictions, ["probability"], "Q4 predictions")
    roster = _roster(metadata, predictions, model)
    for name, value in [("model", model), ("layer", layer)]:
        if name in features:
            features = features.loc[features[name] == value]
    names = list(component_map.feature_names)
    require_columns(features, ["sample_id", *names], "features")
    validate_keys(features, ["sample_id"], "features")
    if not features.sample_id.isin(metadata.sample_id).all():
        raise ValueError("The feature table contains unknown samples.")
    matrix = features.set_index("sample_id")[names]
    if not roster.index.isin(matrix.index).all():
        raise ValueError(
            "The layer must supply features for each external sample with recorded provenance."
        )
    x = matrix.loc[roster.index].to_numpy(dtype=float)
    ids = roster.index.to_numpy()
    development = metadata.loc[metadata.partition == "development", "sample_id"]
    reference = matrix.loc[matrix.index.isin(development)].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(reference).all():
        raise ValueError(
            "External matching features and development reference features must be finite."
        )
    if len(reference) and len(reference) != len(development):
        raise ValueError("Development ranges require the complete development feature roster.")
    bounds = (reference.min(axis=0), reference.max(axis=0)) if len(reference) else None
    u = component_map.summary(x)
    native = x.astype(dtype)
    if not np.isfinite(native).all() or not np.isfinite(u).all():
        raise ValueError("Unedited features must yield finite native inputs and component values.")
    replay = np.empty(len(x))
    zero = np.empty(len(x))
    for start in range(0, len(x), batch_size):
        sl = slice(start, min(start + batch_size, len(x)))
        replay[sl] = _probability(predictor(native[sl], ids[sl]), len(ids[sl]))
        same = component_map.replace(x[sl], u[sl], u[sl]).astype(dtype)
        zero[sl] = _probability(predictor(same, ids[sl]), len(ids[sl]))
    baseline = roster.probability.to_numpy()
    if not np.allclose(replay, baseline, rtol=rtol, atol=atol):
        raise ValueError(
            "Frozen unedited predictions disagree with the independent probability column."
        )
    if not np.allclose(zero, replay, rtol=rtol, atol=atol):
        raise ValueError("The zero-displacement replay failed.")
    setting = dict(model=model, layer=layer, components=len(component_map.loading))
    checks = pd.DataFrame(
        dict(**setting, sample_id=ids, probability=baseline, replay=replay, zero_edit=zero)
    )
    if bounds is not None:
        checks["in_range"] = ((native >= bounds[0]) & (native <= bounds[1])).all(axis=1)
    if nonnegative:
        checks["nonnegative"] = (native >= 0).all(axis=1)
    chunks = []
    for members in roster.groupby(["outcome", "cohort"], sort=False).indices.values():
        for i in members:
            donors = members[members != i]
            for start in range(0, len(donors), batch_size):
                j = donors[start : start + batch_size]
                edit = component_map.replace(x[i], u[i], u[j])
                cast = edit.astype(dtype)
                if not np.isfinite(cast).all():
                    raise ValueError("A feature edit is nonfinite in native precision.")
                target_residual = component_map.summary(edit) - u[j]
                complement = component_map.complement(x[i])
                complement_residual = component_map.complement(edit) - complement
                if not np.allclose(target_residual, 0, atol=atol + rtol * np.abs(u[j])):
                    raise ValueError(
                        "Summary replacement failed at the declared tolerance before cast."
                    )
                if not np.allclose(complement_residual, 0, atol=atol + rtol * np.abs(complement)):
                    raise ValueError(
                        "Complement preservation failed at the declared tolerance before cast."
                    )
                recipient_ids = np.repeat(ids[i], len(j))
                probability = _probability(predictor(cast, recipient_ids), len(j))
                batch = pd.DataFrame(
                    dict(
                        **setting,
                        sample_id=recipient_ids,
                        donor_id=ids[j],
                        original_probability=replay[i],
                        replay_atol=atol,
                        replay_rtol=rtol,
                        edited_score=probability,
                        summary_residual=np.max(np.abs(target_residual), axis=1),
                        complement_residual=np.max(np.abs(complement_residual), axis=1),
                        native_summary_residual=np.max(
                            np.abs(component_map.summary(cast) - u[j]), axis=1
                        ),
                        native_complement_residual=np.max(
                            np.abs(component_map.complement(cast) - complement), axis=1
                        ),
                    )
                )
                if bounds is not None:
                    batch["in_range"] = ((cast >= bounds[0]) & (cast <= bounds[1])).all(axis=1)
                if nonnegative:
                    batch["nonnegative"] = (cast >= 0).all(axis=1)
                chunks.append(batch)
    fields = [*setting, "sample_id", "donor_id", "edited_score"]
    pairs = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=fields)
    diagnostics = dict(
        **setting,
        input_dtype=dtype.name,
        pairs=len(pairs),
        replay_atol=atol,
        replay_rtol=rtol,
        max_baseline_error=np.max(np.abs(replay - baseline)) if len(replay) else np.nan,
        max_zero_edit_error=np.max(np.abs(replay - zero)) if len(replay) else np.nan,
        external_rows=int(metadata.partition.eq("external").sum()),
        excluded_unknown_provenance=int(
            (metadata.partition.eq("external") & metadata.cohort.isna()).sum()
        ),
        development_rows=len(reference),
    )
    return {"pairs": pairs, "replay": checks, "diagnostics": pd.DataFrame([diagnostics])}
