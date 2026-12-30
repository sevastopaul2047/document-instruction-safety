#!/usr/bin/env python3
"""Rebuild non-text measurements and an optional private, condition-masked human form."""

import argparse
import json
import os
from pathlib import Path

from document_safety.evidence import build, save_csv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--original", required=True, type=Path, help="Read-only November directory"
    )
    p.add_argument(
        "--followup",
        required=True,
        type=Path,
        help="Verified full HF Jobs run.json (not smoke)",
    )
    p.add_argument(
        "--position", type=Path, help="Optional separate 288-cell diagnostic run.json"
    )
    p.add_argument(
        "--output", type=Path, required=True, help="New private working folder"
    )
    p.add_argument(
        "--review-queue",
        action="store_true",
        help="Also create PRIVATE human-review.csv with answer text",
    )
    args = p.parse_args()
    if (
        args.output.resolve().is_relative_to(args.original.resolve())
        or args.output.exists()
    ):
        p.error("Output must be new and separate from the originals")
    text, meta, queue = build(args.original, args.followup, args.position)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "observations.jsonl").write_bytes(text.encode())
    (args.output / "manifest.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    if args.review_queue:
        save_csv(args.output / "human-review.csv", queue)
    print(
        f"{len(text.splitlines())} observations; {len(queue)} distinct review items; no decisions made"
    )


if __name__ == "__main__":
    os.umask(0o077)
    main()
