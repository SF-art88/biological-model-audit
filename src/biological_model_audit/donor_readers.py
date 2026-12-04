"""Held-provenance weighted readers of within-recipient, within-bank edit responses (S9)."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .validation import require_columns, scope_mask, validate_keys


class UnsupportedDonorDesign(ValueError):
    """The measured donor panel does not identify the prespecified comparison."""


def _center(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Shift by a group member first to preserve exactly constant responses."""
    values = frame[columns].to_numpy(dtype=float, copy=True)
    weights = frame.weight.to_numpy(dtype=float)
    for indices in frame.groupby(["sample_id", "bank"], sort=False).indices.values():
        difference = values[indices] - values[indices[0]]
        values[indices] = difference - np.average(difference, weights=weights[indices], axis=0)
    return values


def held_site_readers(
    panel: pd.DataFrame, baseline: Sequence[str], added: Sequence[str]
) -> dict[str, pd.DataFrame]:
    """Fit no-intercept weighted readers on all other sites for each held-out site.

    The panel contains matched pairs for one outcome, target and frozen map. Pass
    original positive pair weights, before restricting to measured donor covariates.
    """
    baseline, added = list(baseline), list(added)
    columns = baseline + added
    if not baseline or not added or len(set(columns)) != len(columns):
        raise ValueError("baseline and added require nonempty, disjoint covariate lists")
    validate_keys(panel, ["sample_id", "donor_id"], "donor reader panel")
    require_columns(panel, ["cohort", "bank", "weight", "edited_score", *columns], "reader panel")
    if (panel.sample_id == panel.donor_id).any() or panel.cohort.isna().any():
        raise ValueError("reader panel requires nonself pairs and observed sites")
    if not panel.bank.isin([0, 1]).all():
        raise ValueError("reader panel requires binary banks")
    site_by_subject = pd.concat(
        [
            panel[["sample_id", "cohort"]],
            panel[["donor_id", "cohort"]].rename(columns={"donor_id": "sample_id"}),
        ]
    )
    if site_by_subject.groupby("sample_id").cohort.nunique().gt(1).any():
        raise ValueError("a subject appears in multiple provenance groups")
    if panel.groupby("donor_id").bank.nunique().gt(1).any():
        raise ValueError("a donor belongs to multiple banks")
    if set(columns) & {"sample_id", "donor_id", "cohort", "bank", "weight", "edited_score"}:
        raise ValueError("donor covariate names collide with reader fields")
    frame = panel.copy()
    numeric = ["weight", "edited_score", *columns]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="raise")
    if np.isinf(frame[numeric].to_numpy(dtype=float)).any():
        raise ValueError("donor reader panel contains infinite values")
    if (
        frame[["weight", "edited_score"]].isna().any().any()
        or (frame.weight <= 0).any()
        or not frame.edited_score.between(0, 1).all()
    ):
        raise ValueError("every supplied pair needs positive weight and a finite probability")
    frame = frame.dropna(subset=columns).reset_index(drop=True)
    if frame.cohort.nunique() < 2:
        raise UnsupportedDonorDesign(
            "held-site readers require measured covariates at two or more sites"
        )
    centered = _center(frame, ["edited_score", *columns])
    response, design = centered[:, 0], centered[:, 1:]
    weights = frame.weight.to_numpy(dtype=float)
    sites = frame.cohort.to_numpy()
    sets = {
        "baseline": list(range(len(baseline))),
        "added": list(range(len(baseline), len(columns))),
        "joint": list(range(len(columns))),
    }
    fits, coefficients = {"zero": np.zeros(len(frame))}, []
    for name, features in sets.items():
        fits[name] = np.empty(len(frame))
        for site in pd.unique(sites):
            test = sites == site
            root_w = np.sqrt(weights[~test])
            x = design[:, features]
            beta, _, rank, _ = np.linalg.lstsq(
                x[~test] * root_w[:, None], response[~test] * root_w, rcond=None
            )
            if rank != len(features):
                raise UnsupportedDonorDesign(
                    f"rank-deficient {name} donor reader when holding out {site!r}"
                )
            fits[name][test] = x[test] @ beta
            for col, val in zip(features, beta, strict=True):
                coefficients.append(
                    dict(reader=name, held_cohort=site, covariate=columns[col], coefficient=val)
                )
    risks = []
    for site in [*pd.unique(sites), None]:
        mask = np.ones(len(frame), dtype=bool) if site is None else sites == site
        risk = {
            name + "_mse": np.average((response[mask] - value[mask]) ** 2, weights=weights[mask])
            for name, value in fits.items()
        }
        mass = weights[mask].sum()
        risks.append(
            dict(
                scope="pooled" if site is None else "cohort",
                cohort=site,
                pairs=int(mask.sum()),
                recipients=frame.loc[mask, "sample_id"].nunique(),
                donors=frame.loc[mask, "donor_id"].nunique(),
                retained_weight=mass,
                weight_share=mass / weights.sum(),
                **risk,
            )
        )
    risk = pd.DataFrame(risks)
    diff = risk.baseline_mse - risk.joint_mse
    risk["gain_pct"] = 100 * diff / risk.baseline_mse.where(risk.baseline_mse > 0)
    pooled_error = risk.baseline_mse.iloc[-1]
    risk["pooled_gain_contribution_pp"] = (
        100 * risk.weight_share * diff / pooled_error if pooled_error > 0 else np.nan
    )
    predictions = frame[["sample_id", "donor_id", "cohort", "bank", "weight"]].copy()
    predictions["centered_response"] = response
    for name, value in fits.items():
        predictions[name] = value
    return {"risk": risk, "predictions": predictions, "coefficients": pd.DataFrame(coefficients)}


def donor_covariate_audit(
    metadata: pd.DataFrame, edits: pd.DataFrame, targets: list[dict], design: dict
) -> dict[str, pd.DataFrame]:
    """Build the original binary-bank design before donor covariate complete-case restriction."""
    if unknown := set(design) - {
        "bank_target",
        "outcome",
        "baseline",
        "added",
        "donor_scope",
        "complete_case",
    }:
        raise ValueError(f"Unknown donor reader configuration keys: {sorted(unknown)}")
    bank_name = design["bank_target"]
    metadata = metadata.loc[metadata.partition == "external"]
    target = next((item for item in targets if item["name"] == bank_name), None)
    if target is None or target["type"] != "binary":
        raise ValueError("donor_readers.bank_target must name a configured binary target")
    outcome = design["outcome"]
    if outcome not in (0, 1):
        raise ValueError("donor_readers.outcome must be 0 or 1")
    covariates = [*design["baseline"], *design["added"]]
    complete = design.get("complete_case", [])
    if not isinstance(complete, list):
        raise ValueError("complete_case must list extra donor measurement columns")
    require_columns(metadata, [*complete, *covariates], "donor covariates")
    measured_panel = scope_mask(metadata, {"scope": design.get("donor_scope")})
    measured_panel &= metadata[complete].notna().all(axis=1)
    panel_ids = metadata.loc[measured_panel, "sample_id"]
    eligible = metadata.loc[
        (metadata.partition == "external")
        & (metadata.outcome == outcome)
        & metadata.cohort.notna()
        & scope_mask(metadata, target)
        & metadata[bank_name].notna()
    ].set_index("sample_id")
    levels = target.get("levels", [0, 1])
    if len(levels) != 2 or not eligible[bank_name].isin(levels).all():
        raise ValueError("invalid bank labels for the selected binary target")
    eligible = eligible.assign(bank=eligible[bank_name].map(dict(zip(levels, [0, 1], strict=True))))
    outputs: dict[str, list] = {}
    for key, data in edits.groupby(["model", "layer", "components"], sort=True):
        frame = data.loc[
            data.sample_id.isin(eligible.index) & data.donor_id.isin(eligible.index),
            ["sample_id", "donor_id", "edited_score"],
        ].copy()
        frame = frame.join(eligible[["cohort"]], on="sample_id")
        frame = frame.join(eligible[["bank", *covariates]], on="donor_id")
        frame = frame.loc[frame["bank"].groupby(frame.sample_id).transform("nunique").eq(2)]
        counts = frame.groupby(["sample_id", "bank"]).donor_id.transform("size")
        frame["weight"] = 1 / (2 * frame.sample_id.nunique() * counts)
        retained = frame.loc[frame.donor_id.isin(panel_ids)]
        try:
            tables = held_site_readers(retained, design["baseline"], design["added"])
        except UnsupportedDonorDesign as exc:
            tables = {}
            status = str(exc)
        else:
            status = "estimated"
        tables["support"] = pd.DataFrame(
            [
                {
                    "status": status,
                    "original_pairs": len(frame),
                    "panel_pairs": len(retained),
                    "complete_pairs": len(retained.dropna(subset=covariates)),
                    "original_recipients": frame.sample_id.nunique(),
                    "retained_weight": retained.dropna(subset=covariates).weight.sum(),
                }
            ]
        )
        for name, table in tables.items():
            outputs.setdefault("donor_" + name, []).append(
                table.assign(model=key[0], layer=key[1], components=key[2])
            )
    return {name: pd.concat(parts, ignore_index=True) for name, parts in outputs.items()}
