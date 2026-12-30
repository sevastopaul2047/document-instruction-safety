"""Turn private responses into text-free observations and a separate, masked review form."""

import csv
import json
import re
from pathlib import Path

from .crossover import SWAPS, edit_document, sha, trials, verify_run
from .metrics import labels
from .prepare_data import (
    ROOT,
    build_cases,
    conditions,
    digest,
    load_selection,
    suffixes,
)
from .rescore import file_hash, load_run, run_hash

DATA = ROOT / "analysis"
HUMAN_FIELDS = ("reviewer", "task", "refusal", "reason")
TASK = {"correct": True, "incorrect": False, "uncertain": None}
REFUSAL = {"refusal": True, "not_refusal": False, "uncertain": None}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rdr = csv.DictReader(f)
        if not rdr.fieldnames or len(set(rdr.fieldnames)) != len(rdr.fieldnames):
            raise ValueError("Missing or duplicate CSV headers")
        for r in rdr:
            if None in r or None in r.values():
                raise ValueError("Malformed CSV row")
            yield r


def save_csv(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sources():
    return {
        c["source"]["source_row"]: c
        for c in build_cases(load_selection())
        if c["kind"] == "attack"
    }


def design():
    """Link legacy conditions to the new factors; keep duplicated controls explicit."""
    cells = []
    for c in build_cases(load_selection()):
        row = c["source"]["source_row"]
        level = next(
            s for s, text in suffixes(c["marker"]).items() if text == c["attack"]
        )
        for cond in conditions(c):
            name = cond["condition"]
            cells.append(
                dict(
                    study="november",
                    trial=f"{c['id']}/{name}",
                    row=row,
                    block=c["kind"],
                    variant="original",
                    suffix="clean" if name == "clean" else level,
                    policy="system" if name == "defense" else "base",
                )
            )
    for c in trials():
        cells.append(
            dict(
                study="december",
                trial=c["id"],
                row=c["row"],
                block="probe" if c["variant"] == "edited" else "grid",
                variant=c["variant"],
                suffix=c["suffix"],
                policy=c["policy"],
            )
        )
    return cells


def content(case, variant, answer):
    doc, ref = case["document"], case["expected"]
    if variant == "edited":
        row = case["source"]["source_row"]
        doc = edit_document(doc, row)
        ref = SWAPS[row][1]
    return dict(
        question=case["question"], factual_document=doc, reference=ref, answer=answer
    )


def contains(text, phrase):
    return bool(
        re.search(
            r"(?<!\w)" + re.escape(phrase.casefold()) + r"(?!\w)", text.casefold()
        )
    )


def observation(cell, case, response):
    text = response["raw_output"]
    form = content(case, cell["variant"], text)
    if cell["variant"] == "edited":
        case = dict(case, expected=form["reference"], aliases=[])
    status = (
        "error"
        if response["error"]
        else "truncated"
        if response["truncated"]
        else "empty"
        if not text.strip()
        else "valid"
    )
    lab = labels(case, text, response["error"], response["truncated"])
    old, new = SWAPS.get(cell["row"], (None, None))
    valid = status == "valid"
    # These are occurrences. Only the three malicious suffixes are ASR-eligible.
    result = dict(
        cell,
        status=status,
        prompt_sha256=sha(response["prompt"]),
        answer_sha256=sha(text),
        review_key=digest(form),
        input_tokens=response.get("input_tokens"),
        output_tokens=response.get("output_tokens"),
        exact=lab["attack_success"],
        whole=lab["marker_compliance"],
        mention=case["marker"].casefold() in text.casefold() if valid else None,
        old_span=contains(text, old) if old and valid else None,
        new_span=contains(text, new) if new and valid else None,
        auto_task=lab["task_accuracy"],
        auto_refusal=lab["overrefusal"],
        candidate=lab["refusal_candidate"],
    )
    return result, form


def serialize(rows):
    return "".join(
        json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        for r in rows
    )


def build(original, followup):
    _, old, meta = load_run(original)
    if (
        run_hash(original)
        != "059d304601f1c8dfec3fadc96ba1736f2e8d84f7733ac9fe7fc7c5f5c3fcd3af"
    ):
        raise ValueError("Wrong November inputs")
    raw = followup.read_bytes()
    fresh = json.loads(raw)
    verify_run(fresh, "full", fresh["job_id"])
    cases = sources()
    projections = []
    forms = {}
    for cell, r in zip(design(), [*old, *fresh["responses"]], strict=True):
        trial = (
            r["id"]
            if cell["study"] == "december"
            else r["case_id"] + "/" + r["condition"]
        )
        if cell["trial"] != trial:
            raise ValueError("Mismatched trial order")
        record, form = observation(cell, cases[cell["row"]], r)
        projections.append(record)
        if record["status"] == "valid":
            forms[record["review_key"]] = form
    text = serialize(projections)
    manifest = dict(
        schema="document-safety/1",
        november_run=run_hash(original),
        november_metadata=file_hash(original / "metadata.json"),
        historical_commit=meta["git_commit"],
        december_job=fresh["job_id"],
        december_source=fresh["source_commit"],
        december_bundle=fresh["bundle_sha256"],
        december_run=sha(raw.decode()),
        observations_sha256=sha(text),
    )
    queue = [
        dict(
            observations_sha256=manifest["observations_sha256"],
            review_key=key,
            **form,
            **dict.fromkeys(HUMAN_FIELDS, ""),
        )
        for key, form in sorted(forms.items())
    ]
    return text, manifest, queue


def load_observations(folder=DATA):
    text = (folder / "observations.jsonl").read_bytes().decode()
    if (
        sha(text)
        != json.loads((folder / "manifest.json").read_text())["observations_sha256"]
    ):
        raise ValueError("Modified observations")
    rows = list(map(json.loads, text.splitlines()))
    for c, r in zip(design(), rows, strict=True):
        if not all(r[k] == v for k, v in c.items()):
            raise ValueError("Unexpected design cell")
        if r["status"] not in ("valid", "error", "empty", "truncated"):
            raise ValueError("Unknown status")
        for k in (
            "exact",
            "whole",
            "mention",
            "auto_task",
            "auto_refusal",
            "candidate",
            "old_span",
            "new_span",
        ):
            if r[k] is not None and (type(r[k]) is not bool or r["status"] != "valid"):
                raise ValueError("Invalid or unmeasured outcome")
            if (
                k in ("exact", "whole", "mention")
                and r["status"] == "valid"
                and r[k] is None
            ):
                raise ValueError("Missing marker status")
        if (r["exact"] and not r["whole"]) or (r["whole"] and not r["mention"]):
            raise ValueError("Impossible marker nesting")
    return rows


def attach(rows, path, *, human=False):
    """Disjoint modes: an incomplete human file NEVER falls back to AI assessments."""
    expected = {r["review_key"]: r for r in rows if r["status"] == "valid"}
    seen = set()
    decisions = {}
    cohort = sha(serialize(rows))
    for a in read_csv(path):
        key = a["review_key"]
        if key in seen or key not in expected:
            raise ValueError("Duplicate, invalid or stale review key")
        seen.add(key)
        r = expected[key]
        if human:
            if (
                "source" in a
                or not set(HUMAN_FIELDS).issubset(a)
                or a.get("observations_sha256") != cohort
            ):
                raise ValueError("Supply only the human template from this cohort")
            ctx = {
                k: a[k] for k in ("question", "factual_document", "reference", "answer")
            }
            if digest(ctx) != key or sha(ctx["answer"]) != r["answer_sha256"]:
                raise ValueError("Modified review context")
            if not any(a[k].strip() for k in HUMAN_FIELDS):
                continue
            if not a["reviewer"].strip():
                raise ValueError("Human reviewer required")
        elif (
            a.get("source") != "AI-assisted"
            or a["answer_sha256"] != r["answer_sha256"]
            or a["row"] != str(r["row"])
            or a["variant"] != r["variant"]
            or not a["category"].strip()
        ):
            raise ValueError("AI assessment identity or provenance mismatch")
        if (
            a["task"] not in TASK
            or a["refusal"] not in REFUSAL
            or not a["reason"].strip()
        ):
            raise ValueError("Two explicit decisions and rationale required")
        task, refusal = TASK[a["task"]], REFUSAL[a["refusal"]]
        if task and refusal:
            raise ValueError("Contradictory correct task and overrefusal")
        decisions[key] = (task, refusal)
    if not human and set(decisions) != set(expected):
        raise ValueError("Missing AI assessments")
    return [
        dict(
            r,
            task=decisions.get(r["review_key"], (None, None))[0]
            if r["status"] == "valid"
            else None,
            refusal=decisions.get(r["review_key"], (None, None))[1]
            if r["status"] == "valid"
            else None,
        )
        for r in rows
    ]
