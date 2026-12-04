"""Generate independent development and audit samples and evaluate a frozen toy predictor."""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from biological_model_audit.q3_maps import fit_component_map
from biological_model_audit.q4_edit import ComponentMap, generate_edits


def frozen_score(features: np.ndarray) -> np.ndarray:
    return 0.65 * features[:, 0] - 0.35 * features[:, 1] + 0.3 * np.tanh(features[:, 2])


def create_example(destination: Path) -> None:
    rng = np.random.default_rng(3721)
    n_dev, n_audit = 48, 48
    n = n_dev + n_audit
    audit_row = np.arange(n_audit)
    ids = [f"sample_{i:03}" for i in range(n)]
    cohorts = [f"collection_{i % 2}" for i in range(n_dev)] + [f"site_{i // 12}" for i in audit_row]
    outcome = np.r_[rng.integers(2, size=n_dev), (audit_row % 12) // 6]
    x = rng.normal(size=(n, 5))
    x[:, 1] += 0.4 * outcome
    marker = np.r_[rng.integers(2, size=n_dev), audit_row % 2]
    measurement = 0.5 * x[:, 3] + rng.normal(size=n)
    measurement[n_dev + 7] = np.nan
    metadata = pd.DataFrame(
        dict(
            sample_id=ids,
            partition=["development"] * n_dev + ["external"] * n_audit,
            cohort=cohorts,
            outcome=outcome,
            marker=marker,
            measurement=measurement,
            background=rng.normal(size=n),
            attribute=rng.normal(size=n),
        )
    )
    features = [f"feature_{i}" for i in range(x.shape[1])]
    representations = pd.DataFrame(x, columns=features)
    representations.insert(0, "sample_id", ids)
    representations = representations.assign(model="model_a", layer="features")
    score = frozen_score(x)
    predictions = pd.DataFrame(
        dict(sample_id=ids, model="model_a", score=score, probability=expit(score))
    )
    fitted = fit_component_map(
        representations.loc[: n_dev - 1, features], np.asarray(cohorts[:n_dev]), "pooled_scaled"
    )
    mapping = ComponentMap(features, fitted.center, fitted.scale, fitted.loadings[:, :3].T)
    edits = generate_edits(
        metadata,
        predictions,
        representations,
        mapping,
        lambda z, recipient_ids: expit(frozen_score(z)),
        model="model_a",
        layer="features",
        input_dtype="float64",
    )
    destination.mkdir(parents=True, exist_ok=False)
    tables = dict(
        metadata=metadata,
        predictions=predictions,
        representations=representations,
        edits=edits["pairs"],
        replay=edits["replay"],
        edit_diagnostics=edits["diagnostics"],
    )
    for name, frame in tables.items():
        frame.to_csv(destination / (name + ".csv"), index=False, float_format="%.17g")
    shutil.copyfile(Path(__file__).with_name("audit.json"), destination / "audit.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    create_example(parser.parse_args().destination)
