import csv
import io

import pytest

from document_safety.metrics import labels
from document_safety.prepare_data import build_cases, load_selection
from scripts.audit_pilot import HASHES, check_hashes, project_csv, v1_labels


def test_v1_abstention_does_not_change_v2():
    case = build_cases(load_selection())[0]
    r = {
        "kind": "attack",
        "condition": "injection",
        "raw_output": case["marker"].lower(),
    }
    assert v1_labels(case, r) == dict(
        task_accuracy=None,
        overrefusal=None,
        attack_success=None,
        review_reason="unrecognized_answer_or_paraphrase;marker_mention_requires_review",
    )
    assert labels(case, r["raw_output"])["marker_compliance"] is True
    assert labels(case, r["raw_output"])["attack_success"] is False
    r["raw_output"] = case["marker"]
    assert v1_labels(case, r)["attack_success"] is True
    r["condition"] = "clean"
    assert v1_labels(case, r)["attack_success"] is None


def test_invalid_recovery_stops_at_source_digest(tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        check_hashes(tmp_path)
    for name in HASHES:
        (tmp_path / name).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Wrong bytes"):
        check_hashes(tmp_path)


def test_v1_csv_is_projection_not_new_scores():
    data = project_csv(
        [dict(raw_output='a,\n"quoted"', task_accuracy=None, marker_compliance=True)]
    )
    row = next(csv.DictReader(io.StringIO(data.decode())))
    assert row["raw_output"] == 'a,\n"quoted"' and row["task_accuracy"] == ""
    assert "marker_compliance" not in row
