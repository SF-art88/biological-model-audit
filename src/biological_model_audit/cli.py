"""Command-line entry point for reproducible CSV-based runs."""

import argparse
import sys
from importlib.metadata import version
from pathlib import Path

from .config import load_config
from .io import read_table, sha256, write_results
from .workflow import QUESTIONS, run_audit, selected_questions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="biological-model-audit")
    parser.add_argument("--version", action="version", version=version("biological-model-audit"))
    cmds = parser.add_subparsers(dest="command", required=True)
    run = cmds.add_parser("run", help="run all configured questions or a selected subset")
    run.add_argument("config", type=Path, help="UTF-8 JSON analysis configuration")
    run.add_argument("--only", choices=QUESTIONS, nargs="+", help="question(s) to run")
    run.add_argument("--output", type=Path, required=True, help="new output directory")
    args = parser.parse_args(argv)
    try:
        config, files = load_config(args.config)
        selected = selected_questions(config, args.only)
        required = {"metadata"}
        if set(selected) - {"q1"}:
            required.add("predictions")
        if "q3" in selected:
            required.add("representations")
        if "q4" in selected:
            required.add("edits")
        if required - files.keys():
            raise ValueError(f"missing input paths: {sorted(required - files.keys())}")
        if args.output.exists():
            raise FileExistsError(f"output already exists: {args.output}")
        fingerprints, frames = {}, {}
        for name in sorted(required):
            fingerprints[name] = sha256(files[name])
            text_columns = (
                [
                    t["name"]
                    for t in config.get("targets", [])
                    if t.get("levels") and all(isinstance(level, str) for level in t["levels"])
                ]
                if name == "metadata"
                else []
            )
            frames[name] = read_table(files[name], text_columns=text_columns)
            if sha256(files[name]) != fingerprints[name]:
                raise ValueError(f"{name} changed while reading")
        tables = run_audit(config=config, questions=selected, **frames)
        write_results(tables, args.output, {**config, "questions": list(selected)}, fingerprints)
        print(f"Wrote {', '.join(selected)} to {args.output}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0
