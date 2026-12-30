#!/usr/bin/env python3
"""Make an optional offline editor for one private content-masked form. No web server."""

import argparse
import base64
import json
import os
from pathlib import Path

from document_safety.evidence import attach, load_observations, read_csv


def render(entries):
    # Never interpolate untrusted text into executable markup, not even into a textarea.
    payload = base64.b64encode(
        json.dumps(entries, ensure_ascii=False).encode()
    ).decode()
    return (
        Path(__file__)
        .with_name("review_sheet.html")
        .read_text(encoding="utf-8")
        .replace("PAYLOAD_BASE64", payload)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "form", type=Path, help="Private human-review.csv (blank or partially filled)"
    )
    p.add_argument(
        "output", type=Path, help="New private HTML file, e.g. work/review.html"
    )
    args = p.parse_args()
    rows = load_observations()
    attach(rows, args.form, human=True)
    entries = list(read_csv(args.form))
    if not entries:
        p.error("No review items")
    with args.output.open("x", encoding="utf-8") as f:
        f.write(render(entries))


if __name__ == "__main__":
    os.umask(0o077)
    main()
