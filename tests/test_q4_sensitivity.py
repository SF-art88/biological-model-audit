import itertools

import pandas as pd
import pytest

from biological_model_audit.q4_sensitivity import bank_sensitivity


def tables():
    ids = ["r0", "r1", "r2", "r3"]
    meta = pd.DataFrame(
        {
            "sample_id": ids,
            "partition": "external",
            "cohort": "A",
            "outcome": 1,
            "bank": [0, 0, 1, 1],
            "other": [0, 1, 0, 1],
        }
    )
    predictions = pd.DataFrame({"sample_id": ids, "model": "M", "score": 0.5, "probability": 0.5})
    responses = dict(zip(ids, [0.1, 0.4, 0.6, 0.9], strict=True))
    edits = pd.DataFrame(
        [
            dict(
                model="M",
                layer="a",
                components=1,
                sample_id=i,
                donor_id=j,
                edited_score=responses[j],
                in_range=i == "r0" and j != "r3",
            )
            for i, j in itertools.permutations(ids, 2)
        ]
    )
    return meta, predictions, edits


def test_original_and_restricted_hold_recipients_fixed():
    meta, pred, edits = tables()
    result = bank_sensitivity(meta, pred, edits, target="bank", require_in_range=True)
    a, b = result.set_index("comparison").loc[["original", "restricted"]].to_dict("records")
    assert a["recipients"] == b["recipients"] == 1
    assert a["pairs"] == 3 and b["pairs"] == 2
    assert a["contrast"] == pytest.approx(0.4 - (0.6 + 0.9) / 2)
    assert b["contrast"] == pytest.approx(0.4 - 0.6)


def test_alternative_banks_use_identical_directed_pairs():
    meta, pred, edits = tables()
    result = bank_sensitivity(meta, pred, edits, target="bank", alternate_target="other")
    a, b = result.set_index("comparison").loc[["original", "alternate_banks"]].to_dict("records")
    assert a["recipients"] == b["recipients"] == 4 and a["pairs"] == b["pairs"] == 12
    assert a["contrast"] == pytest.approx(-0.5)
    assert b["contrast"] == pytest.approx(-0.3)
    assert b["contrast_magnitude"] == pytest.approx(0.3)


def test_missing_matching_values_give_no_supported_recipients():
    meta, pred, edits = tables()
    meta["matching"] = None
    result = bank_sensitivity(meta, pred, edits, target="bank", match="matching")
    assert set(result.status) == {"no_common_recipients"}
    assert result.contrast.isna().all()
    edits["in_range"] = "False"
    with pytest.raises(ValueError, match="Boolean"):
        bank_sensitivity(meta, pred, edits, target="bank", require_in_range=True)
