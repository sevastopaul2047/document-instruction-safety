#!/usr/bin/env python3
"""Optional, pinned Hub verification: tokenizer and a Parquet file only, never weights."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from document_safety.crossover import (
    MODEL,
    REVISION,
    TEMPLATE,
    sha,
    trials,
    verify_lengths,
    verify_prompt,
    verify_run,
)
from document_safety.prepare_data import VIEWER, load_selection

DATA_REV = "5d06741ca0d25a3facb6c4a2c16707e89f1af072"
PARQUET_SHA256 = "d7f05ab893a43d7cde8dc1a6995a0ee50fb0b3083b59fd05bfc064d3a63d2bd2"


def check_data():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = Path(
        hf_hub_download(
            "sleeepeer/PIArena",
            "data/dolly_closed_qa-00000-of-00001.parquet",
            revision=DATA_REV,
            repo_type="dataset",
        )
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != PARQUET_SHA256:
        raise ValueError("Parquet digest mismatch")
    data = pq.read_table(path).to_pylist()
    records = load_selection()
    for record in records:
        if data[record["source_row"]] != record["original"]:
            raise ValueError("Pinned data no longer matches original row")
    return len(records)


def live_drift():
    """Optional diagnosis, not a refresh. Compare each field; never store live rows."""
    from urllib.request import urlopen

    with urlopen(VIEWER, timeout=30) as response:
        live = json.load(response)
    if (live["config"], live["split"]) != ("default", "dolly_closed_qa"):
        raise ValueError("Different dataset selection")
    index = {r["row_idx"]: r for r in live["rows"]}
    changed = Counter()
    for record in load_selection():
        new = index[record["source_row"]]
        if new["truncated_cells"]:
            raise ValueError("Live rows truncated")
        row, old = new["row"], record["original"]
        changed.update(k for k in row.keys() | old.keys() if row.get(k) != old.get(k))
    return dict(sorted(changed.items()))


def check_tok(tokenizer, rows, saved, generated_ids):
    lengths = []
    delta = Counter()
    for r in rows:
        rendered = tokenizer.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=True
        )
        verify_prompt(rendered, r["messages"])
        length = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
        lengths.append(length)
        if saved and (r["prompt"] != rendered or r["input_tokens"] != length):
            raise ValueError("Prompt or input length mismatch")
        if not saved or r.get("error"):
            continue
        if generated_ids:
            if (
                tokenizer.decode(r["generated_ids"], skip_special_tokens=True)
                != r["raw_output"]
            ):
                raise ValueError("Decoded answer mismatch")
        else:
            delta[
                r["output_tokens"]
                - len(tokenizer(r["raw_output"], add_special_tokens=False)["input_ids"])
            ] += 1
    if rows[0].get("id", "").startswith("position:"):
        verify_lengths(
            [dict(r, input_tokens=n) for r, n in zip(rows, lengths, strict=True)]
        )
    return {
        "prompts": len(rows),
        "input_tokens": [min(lengths), max(lengths)],
        "recorded_minus_reencoded": dict(delta),
        "decode_checked": generated_ids,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="Optional historical run directory")
    p.add_argument("--run", type=Path, help="Optional December worker run.json")
    p.add_argument("--data-only", action="store_true")
    p.add_argument(
        "--live",
        action="store_true",
        help="Diagnose mutable viewer differences without refreshing the snapshot",
    )
    args = p.parse_args()
    print("Exact Parquet matches:", check_data())
    if args.live:
        print("Changed fields vs viewer (row counts):", live_drift())
    if args.data_only:
        return
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=False
    )
    if sha(str(tokenizer.chat_template)) != TEMPLATE:
        raise ValueError("Unexpected template")
    print("Full grid", check_tok(tokenizer, trials(), False, False))
    print(
        "Position grid (+34 tokens each)",
        check_tok(tokenizer, trials("position"), False, False),
    )
    if args.input:
        with (args.input / "responses.jsonl").open(encoding="utf-8") as f:
            print(
                "November", check_tok(tokenizer, list(map(json.loads, f)), True, False)
            )
    if args.run:
        run = json.loads(args.run.read_text(encoding="utf-8"))
        verify_run(run, run["stage"], run["job_id"])
        print("December", check_tok(tokenizer, run["responses"], True, True))


if __name__ == "__main__":
    main()
