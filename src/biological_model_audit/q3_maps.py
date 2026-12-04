"""Development-fitted principal component and native-score transformations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ComponentMap:
    """Native-space centre, positive scales and orthonormal loading columns."""

    center: np.ndarray
    scale: np.ndarray
    loadings: np.ndarray
    singular_values: np.ndarray
    rank: int
    mode: str

    def supports(self, k: int) -> bool:
        """Determine whether the prefix is identifiable in development."""
        if k < 1 or k > self.rank:
            return False
        s = self.singular_values
        return self.mode == "pooled_scaled" or k == len(s) or (s[k - 1] - s[k]) > 1e-6 * s[0]

    def transform(self, x: np.ndarray, k: int) -> np.ndarray:
        """Project native rows using the pooled development centre."""
        if not self.supports(k):
            raise ValueError(f"Development map does not support {k} identifiable components")
        return ((x - self.center) / self.scale) @ self.loadings[:, :k]


def fit_component_map(
    features: pd.DataFrame, collections: np.ndarray, mode: str, direction: dict | None = None
) -> ComponentMap:
    """Fit a within-collection or pooled-standardised development map."""
    x = features.to_numpy(dtype=float)
    if x.ndim != 2 or len(x) < 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("PCA needs at least two complete development rows and finite features")
    center = x.mean(axis=0)
    if mode == "within_collection":
        if len(collections) != len(x) or pd.isna(collections).any():
            raise ValueError("Each development row needs a collection")
        if direction is not None:
            if not isinstance(direction, dict) or set(direction) != set(features):
                raise ValueError("margin_direction must map every feature name to its slope")
            unit = np.asarray([direction[c] for c in features], dtype=float)
            norm = np.linalg.norm(unit)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError("margin_direction must have finite positive norm")
            unit /= norm
            x = x - np.outer(x @ unit, unit)
        z = x.copy()
        for group in np.unique(collections):
            subset = collections == group
            z[subset] -= x[subset].mean(axis=0)
        scale = np.ones(x.shape[1])
        rank_floor = 1000 * np.finfo(float).eps * np.linalg.norm(x)
    elif mode == "pooled_scaled":
        if direction is not None:
            raise ValueError("margin_direction requires a within_collection map")
        scale = x.std(axis=0, ddof=1)
        if np.any(scale <= 0) or not np.isfinite(scale).all():
            raise ValueError("Pooled-scaled PCA needs positive finite development feature SDs")
        z = (x - center) / scale
        rank_floor = None
    else:
        raise ValueError("Map mode must be within_collection or pooled_scaled")
    _, singular, vt = np.linalg.svd(z, full_matrices=False)
    if rank_floor is None:
        rank_floor = singular[0] * max(z.shape) * np.finfo(float).eps
    rank = int(np.sum(singular > rank_floor))
    loadings = vt[:rank].T.copy()
    # Fix the arbitrary sign to make saved maps comparable across runs.
    if rank:
        loadings *= np.sign(loadings[np.abs(loadings).argmax(axis=0), np.arange(rank)])
    return ComponentMap(center, scale, loadings, singular, rank, mode)


def score_basis(scores: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Four-column restricted cubic spline with frozen five-knot scaling."""
    k = np.asarray(knots, dtype=float)
    if k.shape != (5,) or not np.isfinite(k).all() or np.any(np.diff(k) <= 0):
        raise ValueError("Q3 requires five distinct, strictly increasing finite development knots")
    width = k[-1] - k[0]
    center = k[0] + width / 2
    t = (np.asarray(scores, dtype=float) - center) / width
    k = (k - center) / width
    columns = [t]
    # Evaluate the linear right tail analytically to avoid cubic cancellation.
    u = np.minimum(t, k[-1])
    for knot in k[:-2]:
        a = (k[-1] - knot) / (k[-1] - k[-2])
        cubic = np.maximum(u - knot, 0) ** 3 - a * np.maximum(u - k[-2], 0) ** 3
        slope = 3 * ((k[-1] - knot) ** 2 - a * (k[-1] - k[-2]) ** 2)
        columns.append(cubic + slope * np.maximum(t - k[-1], 0))
    return np.column_stack(columns)
