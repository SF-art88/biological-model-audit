"""Design-conditional Monte Carlo qualification of the continuous Q1 interval."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta, t

# Scenario identifiers and distributions correspond to Supplementary Table S3B.
_SCENARIOS = (
    (1, "normal", "equal", 0.0),
    (2, "normal", "smaller", 0.0),
    (3, "lognormal", "smaller", 0.0),
    (4, "mixture", "smaller", 0.0),
    (5, "t5", "smaller", 0.0),
    (6, "contaminated", "smaller", 0.0),
    (7, "lognormal", "equal", 0.0),
    (8, "normal", "smaller", 0.5),
    (9, "normal", "smaller", -0.5),
    (10, "lognormal", "smaller", 1.0),
    (11, "mixture", "smaller", 0.4),
    (12, "t5", "equal", -1.0),
    (14, "lognormal", "larger", 0.0),
)


def _errors(rng: np.random.Generator, law: str, shape: int | tuple) -> np.ndarray:
    if law == "normal":
        return rng.standard_normal(shape)
    if law == "t5":
        return rng.standard_t(5, shape) * np.sqrt(0.6)
    if law == "lognormal":
        return (rng.lognormal(size=shape) - np.exp(0.5)) / np.sqrt(np.e * (np.e - 1))
    if law == "contaminated":
        noise = rng.standard_normal(shape) + 4 * (rng.random(shape) < 0.05)
        return (noise - 0.2) / np.sqrt(1.76)
    if law == "mixture":
        component = rng.random(shape) < 0.7
        noise = rng.lognormal(0.5, 1, shape)
        noise[component] = rng.lognormal(0, 0.5, np.count_nonzero(component))
        mean = 0.7 * np.exp(0.125) + 0.3 * np.e
        second = 0.7 * np.exp(0.5) + 0.3 * np.exp(3)
        return (noise - mean) / np.sqrt(second - mean**2)
    raise ValueError(f"Unknown simulation law {law!r}")


def _draw_batch(rng: np.random.Generator, law: str, counts: np.ndarray, batch: int) -> np.ndarray:
    sizes = counts.ravel()
    if law not in {"mixture", "contaminated"}:
        return _errors(rng, law, (batch, int(sizes.sum())))
    # Multiple RNG calls per cell require replicate-major ordering for replay.
    return np.stack(
        [np.concatenate([_errors(rng, law, int(n)) for n in sizes]) for _ in range(batch)]
    )


def _mean_errors(
    counts: np.ndarray, scenario: int, variance: str, effect: float
) -> tuple[np.ndarray, np.ndarray]:
    weights = counts.sum(axis=1) / counts.sum()
    n = len(weights)
    baseline = np.resize([0, 1, -1, 2, -0.5, 0.5, -2, 1.5, -1.5, 0.25], n)
    shifts = np.full(n, effect)
    if scenario in {7, 11}:
        pattern = np.resize([1, -1, 2, -2, 0.5, -0.5, 1.5, -1.5, 0.75, -0.75], n)
        shifts += (1.0 if scenario == 7 else 0.6) * (pattern - weights @ pattern)
    means = np.column_stack((baseline + shifts, baseline))
    scales = np.ones_like(means)
    if variance != "equal":
        first = (
            counts[:, 0] < counts[:, 1] if variance == "smaller" else counts[:, 0] > counts[:, 1]
        )
        scales[np.arange(n), (~first).astype(int)] = 2.5
    return means, scales


def _qualify(
    counts: np.ndarray, alphas: tuple[float, ...], seed: int, replicates: int = 20_000
) -> pd.DataFrame:
    """Screen fixed (group 1, group 0) counts. Fewer draws support testing only."""
    weights = counts.sum(axis=1) / counts.sum()
    sizes = counts.ravel()
    boundaries = np.cumsum(sizes)[:-1]
    tail = 0.05 / (2 * len(_SCENARIOS) * len(alphas))
    results = []
    for scenario, law, variance, effect in _SCENARIOS:
        means, scales = _mean_errors(counts, scenario, variance, effect)
        misses = np.zeros(len(alphas), dtype=int)
        refused = np.zeros(len(alphas), dtype=int)
        for start in range(0, replicates, 500):
            rng = np.random.default_rng(
                np.random.SeedSequence(seed, spawn_key=(scenario - 1, start // 500))
            )
            # Bound allocations when a user supplies a large fixed design.
            remaining = min(500, replicates - start)
            while remaining:
                batch = min(remaining, max(1, 1_000_000 // int(sizes.sum())))
                remaining -= batch
                draws = _draw_batch(rng, law, counts, batch)
                samples = np.split(draws, boundaries, axis=1)
                estimate = np.zeros(batch)
                var = np.zeros(batch)
                df_denom = np.zeros(batch)
                for cell, error in enumerate(samples):
                    stratum, group = divmod(cell, 2)
                    values = means[stratum, group] + scales[stratum, group] * error
                    sign = 1 if group == 0 else -1
                    estimate += sign * weights[stratum] * values.mean(axis=1)
                    term = weights[stratum] ** 2 * values.var(axis=1, ddof=1) / sizes[cell]
                    var += term
                    df_denom += term**2 / (sizes[cell] - 1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    df = var**2 / df_denom
                for j, alpha in enumerate(alphas):
                    half = t.isf(alpha / 2, df) * np.sqrt(var)
                    valid = np.isfinite(estimate) & np.isfinite(half) & (var > 0)
                    refused[j] += (~valid).sum()
                    misses[j] += np.count_nonzero(valid & (np.abs(estimate - effect) > half))
        for j, alpha in enumerate(alphas):
            miss = int(misses[j])
            upper = 1.0 if miss == replicates else beta.isf(tail, miss + 1, replicates - miss)
            lower = 0.0 if miss == 0 else beta.ppf(tail, miss, replicates - miss + 1)
            results.append(
                dict(
                    scenario=f"C{scenario:02d}",
                    alpha=alpha,
                    attempts=replicates,
                    misses=miss,
                    refusals=int(refused[j]),
                    mc_lower=lower,
                    mc_upper=upper,
                    passed=bool(upper <= 1.3 * alpha and refused[j] <= 0.01 * replicates),
                )
            )
    return pd.DataFrame(results)
