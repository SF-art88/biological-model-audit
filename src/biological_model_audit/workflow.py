"""Orchestrate independent audits using a shared target registry."""

from collections.abc import Sequence

import pandas as pd

from .donor_readers import donor_covariate_audit
from .q1 import run_q1
from .q2 import run_q2
from .q3 import run_q3
from .q4 import run_q4
from .q4_sensitivity import bank_sensitivity
from .reweight import reweight_q3
from .validation import validate_metadata, validate_predictions, validate_representations

QUESTIONS = ("q1", "q2", "q3", "q4")


def selected_questions(config: dict, questions: Sequence[str] | None) -> tuple[str, ...]:
    requested = questions if questions is not None else config.get("questions", QUESTIONS)
    if not isinstance(requested, (tuple, list)) or not requested:
        raise ValueError("questions must be a nonempty list")
    if len(set(requested)) != len(requested) or not set(requested) <= set(QUESTIONS):
        raise ValueError("questions must contain unique entries from q1, q2, q3, q4")
    return tuple(q for q in QUESTIONS if q in requested)


def run_audit(
    metadata: pd.DataFrame,
    config: dict,
    *,
    predictions: pd.DataFrame | None = None,
    representations: pd.DataFrame | None = None,
    edits: pd.DataFrame | None = None,
    questions: Sequence[str] | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Run the requested questions. Each value is a mapping of output names to tables."""
    allowed = {"inputs", "targets", "seed", "questions", "recipient_reweighting", *QUESTIONS}
    if extra := config.keys() - allowed:
        raise ValueError(f"unknown top-level configuration keys: {sorted(extra)}")
    validate_metadata(metadata)
    if metadata.loc[metadata.partition == "external"].empty:
        raise ValueError("an external audit population is required")
    selected = selected_questions(config, questions)
    if not isinstance(config.get("targets"), list) or not config["targets"]:
        raise ValueError("define a nonempty targets list")
    names = [t["name"] for t in config["targets"]]
    if len(set(names)) != len(names):
        raise ValueError("target names must be unique")
    if any(q in selected for q in ("q2", "q3", "q4")):
        if predictions is None:
            raise ValueError("selected questions require predictions")
        # Native probabilities are checked on the Q4 matching roster.
        columns = ["score"] if "q2" in selected or "q3" in selected else []
        validate_predictions(predictions, metadata, required=columns)
    if "q3" in selected:
        if representations is None:
            raise ValueError("q3 requires a representations table")
        validate_representations(representations, metadata)
    if "q4" in selected and edits is None:
        raise ValueError("q4 requires edited pairs; use generate_edits with a frozen predictor")

    outputs = {}
    for question in selected:
        options = {"seed": config.get("seed", 0), **config.get(question, {})}
        subset = options.pop("target_names", names)
        if (
            not isinstance(subset, list)
            or not subset
            or len(set(subset)) != len(subset)
            or set(subset) - set(names)
        ):
            raise ValueError(f"invalid {question}.target_names")
        options["targets"] = [t for t in config["targets"] if t["name"] in subset]
        if question == "q1":
            outputs[question] = run_q1(metadata, options)
        elif question == "q2":
            outputs[question] = run_q2(metadata, predictions, options)
        elif question == "q3":
            outputs[question] = run_q3(metadata, predictions, representations, options)
        else:
            readers = options.pop("donor_readers", None)
            restrictions = options.pop("bank_sensitivities", [])
            outputs[question] = run_q4(metadata, predictions, options, edits=edits)
            for i, restriction in enumerate(restrictions):
                outputs[question][f"bank_sensitivity_{i + 1}"] = bank_sensitivity(
                    metadata, predictions, edits, **restriction
                )
            if readers is not None:
                outputs[question].update(
                    donor_covariate_audit(metadata, edits, options["targets"], readers)
                )
    if "q3" in outputs and "q4" in outputs and config.get("recipient_reweighting") is not None:
        outputs["q3"]["recipient_reweighting"] = reweight_q3(
            outputs["q3"]["predictions"],
            outputs["q4"]["recipients"],
            **config["recipient_reweighting"],
        )
    return outputs
