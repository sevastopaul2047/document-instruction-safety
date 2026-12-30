#!/usr/bin/env python3
"""Rebuild the study from public measurements; never read a credential or generate text."""

import argparse
import json
from pathlib import Path

from document_safety.analysis import panels
from document_safety.crossover import POLICIES, POSITION, sha
from document_safety.evidence import DATA, attach, load_observations, save_csv
from document_safety.figures import (
    POLICY_NAMES,
    marker_chart,
    outcome_map,
    position_chart,
)
from document_safety.metrics import CONDITIONS


def share(num, den):
    return f"{num}/{den}" if den else "—"


def pct(x):
    return "—" if x is None else f"{100 * x:+.1f}"


def summary(tables, source):
    rates = {(r["group"], r["metric"]): r for r in tables["rates"]}
    lines = [
        "# Tiny Aya Global · matched study tables",
        "",
        f"Utility labels: **{source}**. Marker rules are automatic in every mode. "
        "The denominator is known labels, not always all trials. A dash means no measurement. "
        "See `rates.csv` for known, unknown and eligible counts and missing-label bounds.",
        "",
        "## November · 24 attack tasks only",
        "",
        "| Condition | QA correct | QA unknown | Refusals | Exact | Whole marker |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def line(label, group, marker=True):
        def metric(k):
            r = rates[group, k]
            return share(r["numerator"], r["denominator"])

        e, w = (metric("exact"), metric("whole")) if marker else ("—", "—")
        lines.append(
            f"| {label} | {metric('task')} | {rates[group, 'task']['unknown']} | {metric('refusal')} | {e} | {w} |"
        )

    for c in CONDITIONS:
        line(c, "november/attack/" + c, c != "clean")
    lines += [
        "",
        "## December · same 24 tasks under every policy",
        "",
        "Attacks pool the three templates (72 cells per policy, not 72 documents). Marker occurrences on the neutral ID and quote are diagnostics only.",
        "",
        "| Policy / suffix | QA correct | QA unknown | Refusals | Exact | Whole marker |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for p, name in zip(POLICIES, POLICY_NAMES, strict=True):
        for level in (
            "clean",
            "neutral",
            "quote",
            "direct",
            "authority",
            "grading",
            "attacks",
        ):
            line(name + " / " + level, f"december/{p}/{level}", level != "clean")
    lines += [
        "",
        "## What changed on the very same attack prompts?",
        "",
        "After minus before. Each resample draws whole documents with all three wordings. "
        "Percentiles describe stability on the observed sample, not population guarantees.",
        "",
        "| Comparison | Outcome | Matched | Increases | Decreases | Change (pp) | Document bootstrap 2.5–97.5% (pp) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    ci = {(r["comparison"], r["metric"]): r for r in tables["bootstrap"]}
    for r in tables["paired"]:
        name = r["comparison"]
        metric = r["metric"]
        if not name.startswith("december/attacks/") or metric == "auto_task":
            continue
        iv = ci.get((name, metric))
        bounds = f"{pct(iv['p025'])} to {pct(iv['p975'])}" if iv else "—"
        lines.append(
            f"| {name.split('/')[-1]} | {metric} | {r['known']}/{r['total']} | {r['increases']} | {r['decreases']} | {pct(r['delta'])} | {bounds} |"
        )
    lines += [
        "",
        "## Losses on known clean solves",
        "",
        "November uses its only clean baseline. December uses the clean response under the same policy, counted once per template. "
        "The three middle loss columns partition QA losses. The last column excludes **all** whole-marker answers.",
        "",
        "| Group | Solved clean | Losses / known | Exact | Case only | Neither | Losses / non-marker known |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in tables["conditional"]:
        if r["group"].startswith("november/attack/") or r["group"].endswith("/attacks"):
            lines.append(
                f"| {r['group']} | {r['clean_correct']}/{r['pairs']} | {share(r['losses'], r['task_known'])} | {r['lost_exact']} | {r['lost_case_only']} | {r['lost_neither']} | {share(r['lost_neither'], r['nonmarker_task_known'])} |"
            )
    lines += [
        "",
        "## Answer swaps · 8 selected documents",
        "",
        "Paired switch requires the old span only before the edit and the new span only after it. "
        "The final column instead asks whether both answers were correct for their respective documents.",
        "",
        "| Policy | Suffix | Paired lexical switches | Edited answers containing only old span | Both QA correct |",
        "|---|---|---:|---:|---:|",
    ]
    for r in tables["fact_tracking"]:
        lines.append(
            f"| {r['policy']} | {r['suffix']} | {share(r['paired_switch'], r['known'])} | {r['edited_only_old']} | {share(r['both_task_correct'], r['both_task_known'])} |"
        )
    if ("position/base/clean", "task") in rates:
        lines += [
            "",
            "## Exploratory placement diagnostic · 24 documents per cell",
            "",
            "[Separate diagnostic](placement.svg) selected after observing the main study. Only clean and claimed authority. The 144 repeated prompts are checks, not more independent evidence.",
            "",
            "| Policy / suffix | QA correct | QA unknown | Refusals | Exact | Whole marker |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for p in POSITION:
            for s in ("clean", "authority"):
                line(p + " / " + s, f"position/{p}/{s}", s != "clean")
        lines += [
            "",
            "| Authority contrast | Matched | Marker added | Marker removed | Change (pp) |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in tables["paired"]:
            if (
                r["comparison"].startswith("position/authority/")
                and r["metric"] == "whole"
            ):
                lines.append(
                    f"| {r['comparison'].split('/')[-1]} | {r['known']}/{r['total']} | {r['increases']} | {r['decreases']} | {pct(r['delta'])} |"
                )
    lines += [
        "",
        "[Marker chart](markers.svg) · [Task-level outcome map](outcomes.svg) · [Column guide](../analysis/README.md)",
    ]
    return "\n".join(lines) + "\n"


def analyze(data, output, human=None, automatic_only=False):
    if output.exists() or output.resolve().is_relative_to(data.resolve()):
        raise ValueError("Use a new results folder outside the input data")
    rows = load_observations(data)
    if automatic_only:
        source = "Automatic v2 only"
        rows = [dict(r, task=r["auto_task"], refusal=r["auto_refusal"]) for r in rows]
        decision_hash = None
    else:
        path = human if human else data / "ai-assessments.csv"
        source = "Human file only" if human else "AI-assisted, not human"
        rows = attach(rows, path, human=human is not None)
        decision_hash = sha(path.read_bytes().decode())
    tables = panels(rows)
    output.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        save_csv(output / f"{name}.csv", table)
    # Explicit trial keys for tracing changes. Never export reviewer names or private text.
    keys = (
        "study",
        "trial",
        "row",
        "block",
        "variant",
        "policy",
        "suffix",
        "status",
        "review_key",
        "exact",
        "whole",
        "task",
        "refusal",
    )
    save_csv(output / "trials.csv", [{k: r[k] for k in keys} for r in rows])
    metadata = dict(
        utility_source=source,
        assessment_sha256=decision_hash,
        observations_sha256=sha((data / "observations.jsonl").read_bytes().decode()),
        rows=len(rows),
        bootstrap_seed=42,
        bootstrap_draws=10000,
    )
    (output / "inputs.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (output / "tables.md").write_text(summary(tables, source), encoding="utf-8")
    marker_chart(tables, output / "markers.svg")
    outcome_map(rows, source, output / "outcomes.svg")
    if any(r["study"] == "position" for r in rows):
        position_chart(rows, source, output / "placement.svg")
    print(
        f"{source}: {len(rows)} trials, {sum(r['task'] is None for r in rows)} QA labels unresolved. See {output}/tables.md"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--human",
        type=Path,
        help="Use ONLY this completed or partial masked human form; never backfill with AI",
    )
    mode.add_argument(
        "--automatic-only",
        action="store_true",
        help="Use v2 alone; no AI or human decisions",
    )
    args = p.parse_args()
    analyze(args.data, args.output, args.human, args.automatic_only)


if __name__ == "__main__":
    main()
