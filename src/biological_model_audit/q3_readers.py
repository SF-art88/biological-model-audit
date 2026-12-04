"""Fold construction, training-fold transformations and paired target readers."""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

PENALTIES = np.array([10.0, 1.0, 0.1, 0.01])


class UnsupportedFit(ValueError):
    """Training support is insufficient for a specified reader or fold."""


def roster_order(keys: np.ndarray, salt: str) -> np.ndarray:
    """Order a fixed external roster independently of input row order and targets."""
    digests = [hashlib.sha256(f"{salt}|{key}".encode()).digest() for key in keys]
    return np.array(sorted(range(len(keys)), key=lambda i: (digests[i], str(keys[i]))))


def patient_folds(
    rows: np.ndarray, order: np.ndarray, groups: np.ndarray, outcome: np.ndarray, count: int
) -> list[np.ndarray]:
    """Weave a keyed patient order across outcome-by-provenance strata."""
    cells: dict[tuple, list[int]] = {}
    for i in order[np.isin(order, rows)]:
        cells.setdefault((groups[i], outcome[i]), []).append(i)
    records = np.array([i for cell in cells.values() for i in cell], dtype=int)
    return [records[j::count] for j in range(count)]


def proper_loss(pred: np.ndarray, observed: np.ndarray, kind: str) -> np.ndarray:
    """Per-patient squared, binary Brier, or mean cumulative probability loss."""
    if kind == "continuous":
        return np.square(pred[:, 0] - observed)
    if kind == "binary":
        return np.square(pred[:, 1] - observed)
    thresholds = np.arange(pred.shape[1] - 1)
    return np.square(pred.cumsum(axis=1)[:, :-1] - (observed[:, None] <= thresholds)).mean(axis=1)


def fold_inputs(
    x: np.ndarray, groups: np.ndarray, train: np.ndarray, test: np.ndarray, include_group: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Scale numeric features on training rows and append full unscaled group indicators."""
    train_x = x[train]
    mu, sd = train_x.mean(axis=0), train_x.std(axis=0)
    sd[sd < 1e-12] = 1.0
    a, b = (train_x - mu) / sd, (x[test] - mu) / sd
    if include_group:
        levels = np.unique(groups[train])
        a = np.column_stack((a, groups[train, None] == levels))
        b = np.column_stack((b, groups[test, None] == levels))
    return a, b


def predict_penalties(
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    kind: str,
    classes: int,
    penalties: np.ndarray,
) -> list[np.ndarray]:
    """Fit each penalty with an unpenalised intercept and return predictions in class order."""
    if kind == "continuous":
        # One SVD supplies the entire ridge path, including rank-deficient designs.
        mean_x = x.mean(axis=0)
        u, s, vt = np.linalg.svd(x - mean_x, full_matrices=False)
        rhs = u.T @ (y - y.mean())
        test_axes = (z - mean_x) @ vt.T
        return [
            (y.mean() + test_axes @ ((s / (s * s + len(y) * lam)) * rhs))[:, None]
            for lam in penalties
        ]
    if len(np.unique(y)) != classes:
        raise UnsupportedFit("training fold lacks a declared target class")
    forecasts = []
    for lam in penalties:
        model = LogisticRegression(C=1 / (len(y) * lam), tol=1e-8, max_iter=2000)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                model.fit(x, y)
            except ConvergenceWarning:
                model.set_params(solver="newton-cg")
                try:
                    model.fit(x, y)
                except ConvergenceWarning as exc:
                    raise UnsupportedFit("logistic reader failed to converge") from exc
        forecasts.append(model.predict_proba(z))
    return forecasts


@dataclass
class ReaderData:
    y: np.ndarray
    kind: str
    classes: int
    groups: np.ndarray
    outcome: np.ndarray
    order: np.ndarray
    basis: np.ndarray
    coordinates: np.ndarray

    def evaluate(
        self, arm: str, k: int, train: np.ndarray, test: np.ndarray, inner: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return predictions and pooled inner validation losses over the four penalties."""
        y = self.y
        if not len(train) or not len(test):
            raise UnsupportedFit("empty training or held-out fold")
        if self.kind != "continuous" and len(np.unique(y[train])) != self.classes:
            raise UnsupportedFit("training fold lacks a declared target class")
        if arm == "reference":
            mean = (
                [y[train].mean()]
                if self.kind == "continuous"
                else np.bincount(y[train].astype(int), minlength=self.classes) / len(train)
            )
            return np.tile(mean, (len(test), 1)), None
        features = self.basis
        if arm == "summary":
            features = self.coordinates[:, :k]
        if arm == "enriched":
            features = np.column_stack((self.basis, self.coordinates[:, :k]))
        validation = np.zeros(len(PENALTIES))
        for held in inner:
            sub = np.setdiff1d(train, held)
            if not len(sub) or not len(held):
                raise UnsupportedFit("three nonempty inner folds required")
            x, z = fold_inputs(features, self.groups, sub, held, arm != "summary")
            fitted = predict_penalties(x, z, y[sub], self.kind, self.classes, PENALTIES)
            for j, p in enumerate(fitted):
                validation[j] += proper_loss(p, y[held], self.kind).sum()
        validation /= len(train)
        best = int(np.argmin(validation))
        x, z = fold_inputs(features, self.groups, train, test, arm != "summary")
        pred = predict_penalties(x, z, y[train], self.kind, self.classes, PENALTIES[[best]])[0]
        if not np.isfinite(pred).all() or not np.isfinite(validation).all():
            raise UnsupportedFit("non-finite prediction or validation loss")
        return pred, validation
