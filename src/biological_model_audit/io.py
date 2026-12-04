"""Tabular interchange and transactional output for an audit."""

import csv
import hashlib
import json
import platform
import shutil
import tempfile
from collections.abc import Iterable
from importlib.metadata import version
from pathlib import Path

import pandas as pd


def read_table(path: Path, *, text_columns: Iterable[str] = ()) -> pd.DataFrame:
    """Read UTF-8 CSV; preserve identifiers, literal NA labels and leading zeroes."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
        raise ValueError(f"{path.name} has empty or repeated column headers")
    keys = {"sample_id", "donor_id", "model", "layer", "cohort", *text_columns} & set(header)
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        keep_default_na=False,
        na_values=[""],
        dtype={key: str for key in keys},
        float_precision="round_trip",
    )


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_results(results: dict, directory: Path, config: dict, fingerprints: dict) -> None:
    """Publish a complete run only after every table and its manifest have been written."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"output already exists: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".audit-", dir=directory.parent))
    try:
        manifest = {
            "python": platform.python_version(),
            "packages": {
                name: version(name)
                for name in ("biological-model-audit", "numpy", "scipy", "pandas", "scikit-learn")
            },
            "input_sha256": fingerprints,
            "configuration": {key: val for key, val in config.items() if key != "inputs"},
            "outputs": {},
        }
        for question, tables in results.items():
            folder = stage / question
            folder.mkdir()
            for name, table in tables.items():
                if not question.isidentifier() or not name.isidentifier():
                    raise ValueError("result keys must be identifiers")
                file = folder / (name + ".csv")
                table.to_csv(file, index=False, lineterminator="\n", float_format="%.17g")
                manifest["outputs"][f"{question}/{file.name}"] = {
                    "rows": len(table),
                    "columns": list(table.columns),
                    "sha256": sha256(file),
                }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        stage.rename(directory)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
