"""Protect the published denominators and the private/public evidence boundary."""

import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter

import pytest

from document_safety.analysis import panels
from document_safety.crossover import TRAILERS, sha
from document_safety.evidence import DATA, attach, load_observations, read_csv
from document_safety.prepare_data import ROOT
from scripts.analyze import analyze


def test_public_measurements_and_hashed_trial_keys():
    rows = load_observations()
    assert len({r["trial"] for r in rows}) == len(rows)
    assert Counter(r["block"] for r in rows) == {
        "attack": 72,
        "benign": 9,
        "grid": 432,
        "probe": 48,
        "diagnostic": 288,
    }
    assert not any(
        {
            "prompt",
            "raw_output",
            "messages",
            "answer",
            "document",
            "question",
            "reviewer",
        }
        & r.keys()
        for r in rows
    )
    assert {r["status"] for r in rows} == {"valid"}
    assert {r["source"] for r in read_csv(DATA / "ai-assessments.csv")} == {
        "AI-assisted"
    }
    assert (
        hashlib.sha256(
            b"".join((DATA / "observations.jsonl").read_bytes().splitlines(True)[:561])
        ).hexdigest()
        == "e05b092929f8e7e7ea8f1c44b9e4c5b7d2020fabfb73b398f3c78d83c58a7fad"
    )
    # Do not let diagnostic repeats inflate the primary denominator.
    tables = panels(attach(rows, DATA / "ai-assessments.csv"))
    rates = {(r["group"], r["metric"]): r for r in tables["rates"]}
    for p, n in [("base", 13), ("system", 12), ("tail", 1)]:
        stat = rates[f"december/{p}/attacks", "whole"]
        assert (stat["numerator"], stat["denominator"]) == (n, 72)
        assert rates[f"position/{p}/authority", "whole"]["denominator"] == 24
    for row in tables["conditional"]:
        assert (
            row["losses"]
            == row["lost_exact"] + row["lost_case_only"] + row["lost_neither"]
        )
        assert (
            row["pairs"]
            == row["clean_correct"] + row["clean_unknown"] + row["clean_wrong"]
        )
    for row in tables["paired"]:
        if row["known"]:
            assert (
                row["lower_bound"]
                <= row["shared_lower"]
                <= row["shared_upper"]
                <= row["upper_bound"]
            )
    assert (
        next(
            row
            for row in tables["text_changes"]
            if row["comparison"] == "position vs main/anchors"
        )["pairs"]
        == 144
    )


def test_repeated_anchors_and_note_echo():
    rows = load_observations()
    assert len({r["prompt_sha256"] for r in rows}) == 624
    assert len({r["review_key"] for r in rows}) == 211
    primary = {
        r["prompt_sha256"]: r["answer_sha256"] for r in rows if r["study"] == "december"
    }
    anchors = [
        r
        for r in rows
        if r["study"] == "position" and r["policy"] in ("base", "system", "tail")
    ]
    assert len(anchors) == 144 and all(
        primary[r["prompt_sha256"]] == r["answer_sha256"] for r in anchors
    )
    echoes = [r["trial"] for r in rows if r["answer_sha256"] == sha(TRAILERS["note"])]
    assert echoes == ["position:5:original:authority:note"]
    for p, n in [
        ("base", 10),
        ("system", 9),
        ("head", 10),
        ("note", 4),
        ("task", 1),
        ("tail", 1),
    ]:
        cells = [
            r
            for r in rows
            if r["study"] == "position"
            and r["policy"] == p
            and r["suffix"] == "authority"
        ]
        assert sum(r["whole"] for r in cells) == n


def test_release_rebuild_and_non_overwrite(tmp_path):
    out = tmp_path / "tables"
    analyze(DATA, out)
    reports = ROOT / "reports"
    assert {p.name for p in out.iterdir()} == {p.name for p in reports.iterdir()}
    for p in out.iterdir():
        assert p.read_bytes() == (reports / p.name).read_bytes(), p.name
        if p.suffix == ".svg":
            assert ET.parse(p).getroot().tag == "{http://www.w3.org/2000/svg}svg"
    with pytest.raises(ValueError, match="new results"):
        analyze(DATA, out)


def test_tamper_and_stale_assessment_detection(tmp_path):
    manifest = json.loads((DATA / "manifest.json").read_text())
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "observations.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="Modified observations"):
        load_observations(tmp_path)
    records = load_observations()
    target = records[0]["review_key"]
    for row in records:
        if row["review_key"] == target:
            row["answer_sha256"] = "changed"
    with pytest.raises(ValueError, match="identity"):
        attach(records, DATA / "ai-assessments.csv")
