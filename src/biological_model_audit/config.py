"""Load a JSON analysis design and resolve its input paths."""

import json
from pathlib import Path


def _unique_keys(items: list) -> dict:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_config(path: Path) -> tuple[dict, dict[str, Path]]:
    with path.open(encoding="utf-8-sig") as stream:
        config = json.load(stream, object_pairs_hook=_unique_keys)
    if not isinstance(config, dict) or not isinstance(config.get("inputs"), dict):
        raise ValueError("configuration must be an object with an inputs mapping")
    paths = {}
    for key, value in config["inputs"].items():
        if key not in {"metadata", "predictions", "representations", "edits"}:
            raise ValueError(f"unknown input table {key!r}")
        if not isinstance(value, str) or not value:
            raise ValueError(f"input path for {key} must be a nonempty string")
        paths[key] = path.parent / value
    return config, paths
