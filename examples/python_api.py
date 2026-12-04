"""Run each scientific entry point on the small public example."""

import argparse
from pathlib import Path

from biological_model_audit import run_q1, run_q2, run_q3, run_q4
from biological_model_audit.config import load_config
from biological_model_audit.io import read_table
from biological_model_audit.q4_sensitivity import bank_sensitivity
from biological_model_audit.reweight import reweight_q3


def main(directory: Path) -> None:
    config, paths = load_config(directory / "audit.json")
    data = {key: read_table(path) for key, path in paths.items()}
    metadata, scores = data["metadata"], data["predictions"]
    shared = {"targets": config["targets"], "seed": config["seed"]}
    q1 = run_q1(metadata, {**shared, **config["q1"]})
    q2 = run_q2(metadata, scores, {**shared, **config["q2"]})
    q3 = run_q3(metadata, scores, data["representations"], {**shared, **config["q3"]})
    q4 = run_q4(metadata, scores, shared, edits=data["edits"])
    matched = reweight_q3(q3["predictions"], q4["recipients"])
    restricted = bank_sensitivity(
        metadata, scores, data["edits"], target="marker", require_in_range=True
    )
    for name, frame in [
        ("Coverage", q1["coverage"]),
        ("Conditional tests", q2["tests"]),
        ("Q3 gain in eligible Q4 recipients", matched),
        ("Restricted banks", restricted),
    ]:
        print(name)
        print(frame.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
