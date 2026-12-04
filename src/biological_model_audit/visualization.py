"""Plots of audit output tables."""

import pandas as pd


def plot_coverage(coverage: pd.DataFrame):
    """Plot measured fractions by reference outcome, with the full 0–100% scale."""
    from matplotlib import pyplot as plt

    wide = coverage.pivot(index="target", columns="outcome", values="coverage")
    fig, ax = plt.subplots(figsize=(6, max(2.4, 0.45 * len(wide) + 1.2)), layout="constrained")
    for outcome, marker in zip((0, 1), ("o", "x"), strict=True):
        if outcome in wide:
            ax.scatter(
                100 * wide[outcome],
                range(len(wide)),
                marker=marker,
                label=f"Outcome {outcome}",
                s=45,
            )
    ax.set(
        yticks=range(len(wide)),
        yticklabels=wide.index,
        xlim=(-2, 102),
        xlabel="Measured patients within scope (%)",
    )
    ax.legend()
    return fig
