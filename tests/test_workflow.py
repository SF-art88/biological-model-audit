import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biological_model_audit.cli import main
from biological_model_audit.config import load_config
from biological_model_audit.io import read_table, sha256
from biological_model_audit.workflow import run_audit

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_public_workflow_and_manifest(tmp_path):
    source = tmp_path / "inputs"
    runpy.run_path(str(EXAMPLES / "make_example.py"))["create_example"](source)
    out = tmp_path / "results"
    assert main(["run", str(source / "audit.json"), "--output", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["configuration"]["questions"]) == {"q1", "q2", "q3", "q4"}
    for path, record in manifest["outputs"].items():
        assert sha256(out / path) == record["sha256"]
    coverage = pd.read_csv(out / "q1" / "coverage.csv").query("target == 'measurement'")
    assert coverage.n_scope.sum() == 48 and coverage.n_measured.sum() == 47
    assert pd.read_csv(out / "q2" / "tests.csv").p_adjusted.between(0, 1).all()
    risks = pd.read_csv(out / "q3" / "risks.csv")
    np.testing.assert_allclose(risks.baseline_risk - risks.enriched_risk, risks.incremental_gain)
    assert risks.status.eq("ok").all()
    estimates = pd.read_csv(out / "q4" / "summary.csv").query("target == 'marker'")
    assert (abs(estimates.contrast) <= estimates.absolute_contrast + 1e-14).all()
    assert (estimates.absolute_contrast <= 2 * estimates.absolute_change + 1e-14).all()
    assert (out / "q4" / "donor_risk.csv").is_file()
    assert (out / "q3" / "recipient_reweighting.csv").is_file()
    assert main(["run", str(source / "audit.json"), "--only", "q1", "--output", str(out)]) == 2


def test_q1_alone_preserves_ids_and_missingness(tmp_path):
    csv = tmp_path / "subjects.csv"
    csv.write_text("sample_id,cohort,outcome,partition,x\n001,NA,0,external,1\n002,,1,external,\n")
    settings = {
        "inputs": {"metadata": "subjects.csv"},
        "targets": [{"name": "x", "type": "continuous"}],
    }
    config_path = tmp_path / "audit.json"
    config_path.write_text(json.dumps(settings))
    frame = read_table(csv)
    assert frame.sample_id.tolist() == ["001", "002"]
    assert frame.cohort.iloc[0] == "NA" and pd.isna(frame.cohort.iloc[1])
    assert main(["run", str(config_path), "--only", "q1", "--output", str(tmp_path / "out")]) == 0
    with pytest.raises(ValueError, match="predictions"):
        run_audit(frame, settings, questions=["q2"])
    with pytest.raises(ValueError, match="duplicate key"):
        run_audit(pd.concat([frame, frame]), settings, questions=["q1"])
    with pytest.raises(ValueError, match="Unknown target configuration"):
        run_audit(
            frame,
            {**settings, "targets": [{"name": "x", "type": "continuous", "scoep": "selected"}]},
            questions=["q1"],
        )


def test_bad_headers_and_ambiguous_config(tmp_path):
    csv = tmp_path / "ambiguous.csv"
    csv.write_text("sample_id,cohort,cohort\na,0,1\n")
    with pytest.raises(ValueError, match="repeated"):
        read_table(csv)
    config = tmp_path / "audit.json"
    config.write_text('{"inputs": {}, "inputs": {}}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_config(config)


def test_cli_preserves_explicit_numeric_looking_category_labels(tmp_path):
    (tmp_path / "metadata.csv").write_text(
        "sample_id,partition,outcome,cohort,label\n01,external,1,x,009\n02,external,0,x,007\n"
    )
    config = {
        "inputs": {"metadata": "metadata.csv"},
        "targets": [
            {"name": "label", "type": "binary", "levels": ["007", "009"], "contrast": "point"}
        ],
    }
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(config))
    assert main(["run", str(path), "--only", "q1", "--output", str(tmp_path / "out")]) == 0
    contrasts = pd.read_csv(tmp_path / "out" / "q1" / "contrasts.csv", dtype={"event_level": str})
    assert contrasts.event_level.iat[0] == "009"
