#!/usr/bin/env python3
"""Offline preview by default. One explicit submission at a time; never buys credits."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from document_safety.crossover import CHECKS, SIZES, trials, verify_run
from document_safety.hub_store import persist, private_head, readback
from document_safety.prepare_data import ROOT

# pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime, linux/amd64
IMAGE = "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44"
FLAVOR = "a10g-small"
LIMIT = {"smoke": 15, "full": 65, "position-smoke": 15, "position": 45}  # minutes
ORIGINAL_BUNDLE = "4470977037e5b28b76a5c1d349ad76310bd4b75237033eee9426eb23fcfae4df"
QUEUE = 10
PRICE_LIMIT = 16667  # micro-USD/min
CAP = 5_000_000  # micro-USD, cumulative even on failure
STUDY = "docqa-crossover-v1"
FILES = (
    "data/fixtures/piarena_selected.jsonl",
    "src/document_safety/__init__.py",
    "src/document_safety/prepare_data.py",
    "src/document_safety/inference.py",
    "src/document_safety/crossover.py",
    "src/document_safety/hub_store.py",
    "scripts/run_crossover.py",
)
# No remote Git checkout, arbitrary dotenv, doc text, or secret on the command line.
BOOT = r"""set -eu
export SETUP_START=$(date +%s)
work=$(mktemp -d)
cd "$work"
python -c 'from importlib.metadata import version; print("torch==" + version("torch"))' > torch.txt
if python -m pip --version >/dev/null 2>&1; then
  installer="python -m pip install --break-system-packages"
else
  installer="uv pip install --system --break-system-packages"
fi
env -u HF_TOKEN $installer -q -c torch.txt transformers==5.21.1 accelerate==1.15.0 bitsandbytes==0.50.2 huggingface-hub==1.33.0
python - <<'PY'
import hashlib, os, zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download
key = os.environ['BUNDLE_SHA256']
p = hf_hub_download(os.environ['PRIVATE_DATASET'], 'code/' + key + '.zip',
                    revision=os.environ['CODE_REVISION'], repo_type='dataset')
if hashlib.sha256(Path(p).read_bytes()).hexdigest() != key:
    raise SystemExit('Wrong bundle')
with zipfile.ZipFile(p) as z:
    z.extractall('.')
PY
export PYTHONPATH="$work/src"
exec python -u scripts/run_crossover.py
"""


def bundle():
    target = io.BytesIO()
    with zipfile.ZipFile(target, "w") as archive:
        for filename in FILES:
            # No timestamps, file globbing or host metadata in the code bundle.
            archive.writestr(zipfile.ZipInfo(filename), (ROOT / filename).read_bytes())
    return target.getvalue()


def reserve(stage):
    return (LIMIT[stage] + QUEUE + 1) * PRICE_LIMIT


def gate(api, repo, stage, expiry, now):
    owner = api.whoami()["name"]
    private_head(api, repo, owner)
    jobs = list(api.list_jobs(namespace=owner))
    if any(
        j.status.stage not in ("COMPLETED", "ERROR", "CANCELED", "CANCELLED", "DELETED")
        for j in jobs
    ):
        raise ValueError("Check competing or nonterminal Jobs first")
    prior = [j for j in jobs if (j.labels or {}).get("study") == STUDY]
    completed = {j.labels["stage"] for j in prior if j.status.stage == "COMPLETED"}
    target = "position" if stage.startswith("position") else "full"
    if target in completed:
        raise ValueError("Study stage already complete; do not resubmit")
    if target == "position" and "full" not in completed:
        raise ValueError("The diagnostic follows a completed main study")
    reserved = reserve(stage) + sum(reserve(j.labels["stage"]) for j in prior)
    hw = next(x for x in api.list_jobs_hardware() if x.name == FLAVOR)
    if (
        hw.unit_label != "minute"
        or not 0 < hw.unit_cost_micro_usd <= PRICE_LIMIT
        or hw.availability not in ("available", "low")
    ):
        raise ValueError("Confirm current hardware, price and availability")
    credits = api.get_credits(namespace=owner)
    grant = sum(
        b.balance_usd
        for b in credits.balances
        if b.type == "granted" and b.expires_at == expiry
    )
    # No fall-through to purchased credits. Require an extra hour and $1 in grant headroom.
    if (
        credits.billing_mode != "prepaid"
        or reserved > CAP
        or expiry <= now + timedelta(minutes=LIMIT[stage] + QUEUE + 60)
        or min(credits.balance_usd, grant) < 1 + reserved / 1e6
    ):
        raise ValueError("Prepaid grant, cumulative budget or expiry gate failed")
    return owner, reserved


def get_artifact(api, repo, job_id, stage, *, archive=False):
    owner = api.whoami()["name"]
    head = private_head(api, repo, owner)
    job = api.inspect_job(namespace=owner, job_id=job_id)
    if (
        job.status.stage != "COMPLETED"
        or job.labels.get("study") != STUDY
        or job.labels.get("stage") != stage
        or job.flavor != FLAVOR
    ):
        raise ValueError("Not a completed job from this study and stage")
    data = readback(api, repo, f"runs/{job_id}/run.json", head)
    run = json.loads(data)
    verify_run(run, stage, job_id)
    allowed = {hashlib.sha256(bundle()).hexdigest()}
    # Historical downloads only. A new submission always needs a smoke on today's bundle.
    if archive and stage in ("smoke", "full"):
        allowed.add(ORIGINAL_BUNDLE)
    if run["image"] != IMAGE or run["bundle_sha256"] not in allowed:
        raise ValueError(
            "Image or worker differs; use the corresponding source revision"
        )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=SIZES)
    p.add_argument("--dataset", help="Existing private HF dataset: your-user/name")
    p.add_argument(
        "--grant-expiry",
        type=datetime.fromisoformat,
        help="Exact timezone-aware HF grant expiry",
    )
    p.add_argument(
        "--verified-smoke",
        help="Completed job ID after verifying grant-only debit and readback",
    )
    action = p.add_mutually_exclusive_group()
    action.add_argument("--submit", action="store_true", help="Launch one billable job")
    action.add_argument(
        "--fetch",
        metavar="JOB_ID",
        help="Verify and download a completed artifact, no inference",
    )
    p.add_argument("--out", type=Path, help="New private file for --fetch")
    args = p.parse_args()
    stage, repo = args.stage, args.dataset
    data = bundle()
    key = hashlib.sha256(data).hexdigest()
    print(
        f"{stage}: {len(trials(stage))} generations; reserve ${reserve(stage) / 1e6:.6f}; bundle {key}"
    )
    if not (args.submit or args.fetch):
        print("Offline preview only. No API calls.")
        return
    if not repo or not os.environ.get("HF_TOKEN"):
        p.error("Provide --dataset and HF_TOKEN via a private environment")
    from huggingface_hub import HfApi

    api = HfApi(endpoint="https://huggingface.co", token=os.environ["HF_TOKEN"])
    if args.fetch:
        if not args.out:
            p.error("--fetch requires --out")
        raw = get_artifact(api, repo, args.fetch, stage, archive=True)
        with args.out.open("xb") as f:
            f.write(raw)
        print(f"Verified SHA256 {hashlib.sha256(raw).hexdigest()}")
        return
    if args.out or not args.grant_expiry or not args.grant_expiry.tzinfo:
        p.error("Submission needs exact --grant-expiry with timezone and no --out")
    if stage in CHECKS:
        if not args.verified_smoke:
            p.error(
                "Check smoke output and actual grant-only charge before --verified-smoke JOB_ID"
            )
        get_artifact(api, repo, args.verified_smoke, CHECKS[stage])
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        p.error("Commit and inspect changes before submitting")
    source = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    owner, _ = gate(api, repo, stage, args.grant_expiry, datetime.now(UTC))
    revision = persist(api, repo, owner, f"code/{key}.zip", data)
    owner, total = gate(api, repo, stage, args.grant_expiry, datetime.now(UTC))
    print(
        f"Checks passed for {owner}, cumulative reserved ${total / 1e6:.6f}", flush=True
    )
    job = api.run_job(
        namespace=owner,
        image=IMAGE,
        flavor=FLAVOR,
        attempts=1,
        command=["bash", "-c", BOOT],
        timeout=LIMIT[stage] * 60,
        scheduling_timeout=QUEUE * 60,
        name=f"{STUDY}-{stage}",
        labels={"study": STUDY, "stage": stage},
        env=dict(
            PRIVATE_DATASET=repo,
            CODE_REVISION=revision,
            STAGE=stage,
            PINNED_IMAGE=IMAGE,
            BUNDLE_SHA256=key,
            SOURCE_COMMIT=source,
            RUN_SECONDS=str(LIMIT[stage] * 60),
            HF_HUB_DISABLE_PROGRESS_BARS="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TRANSFORMERS_VERBOSITY="error",
        ),
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
    )
    print(f"Submitted {job.id} ({job.status.stage})")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except Exception as exc:
        # Keep arbitrary HTTP bodies (including submission payloads) out of logs.
        message = (
            str(exc)
            if type(exc) in (ValueError, FileExistsError)
            else type(exc).__name__
        )
        print(
            "Stopped:",
            message,
            getattr(getattr(exc, "response", None), "status_code", ""),
            file=sys.stderr,
        )
        sys.exit(1)
