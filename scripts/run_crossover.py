#!/usr/bin/env python3
"""Private HF Jobs worker. Only called by the explicit submission path."""

import hashlib
import json
import os
import platform
import time
import traceback
from datetime import UTC, datetime
from importlib import metadata

from document_safety.crossover import CONFIG, TEMPLATE, trials, verify_run
from document_safety.hub_store import persist, private_head
from document_safety.inference import TransformersModel
from document_safety.prepare_data import SNAPSHOT_SHA256


def now():
    return datetime.now(UTC).isoformat()


def execute(model, run, save, deadline):
    """Bound exposure to host loss. Do not mark partial files complete."""
    cells = trials(run["stage"])
    rows = run["responses"]
    try:
        for cell in cells:
            if time.time() >= deadline:
                raise TimeoutError("Reserved time to persist partial output")
            start = time.monotonic()
            output = model.generate(cell, cell)
            rows.append(
                dict(cell, **output, seconds=round(time.monotonic() - start, 4))
            )
            if len(rows) % 48 == 0 and len(rows) < len(cells):
                save(f"through-{len(rows):04}.json")
        run["complete"] = True
        verify_run(run, run["stage"], run["job_id"])
    except Exception as exc:
        run.update(complete=False, failure=type(exc).__name__)
        save("partial.json")
        raise
    save("run.json")


def main():
    import torch
    from huggingface_hub import HfApi

    env = os.environ
    api = HfApi()
    owner, job = env["HF_JOB_OWNER"], env["HF_JOB_ID"]
    repo = env["PRIVATE_DATASET"]
    private_head(api, repo, owner)
    if (
        env["HF_JOB_FLAVOR"] != "a10g-small"
        or torch.cuda.device_count() != 1
        or "A10G" not in torch.cuda.get_device_name()
        or not torch.__version__.startswith("2.14.1")
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Incompatible compute environment")
    print(
        f"DOCQA hardware {torch.cuda.get_device_name()} torch {torch.__version__}",
        flush=True,
    )
    run = dict(
        stage=env["STAGE"],
        job_id=job,
        flavor=env["HF_JOB_FLAVOR"],
        bundle_sha256=env["BUNDLE_SHA256"],
        source_commit=env["SOURCE_COMMIT"],
        snapshot_sha256=SNAPSHOT_SHA256,
        image=env["PINNED_IMAGE"],
        worker_start_utc=now(),
        setup_start_unix=int(env["SETUP_START"]),
        python=platform.python_version(),
        cuda=torch.version.cuda,
        packages={d.name: d.version for d in metadata.distributions()},
        complete=False,
        responses=[],
    )
    model = TransformersModel(CONFIG)
    if (
        model.metadata["chat_template_sha256"] != TEMPLATE
        or not model.model.is_loaded_in_4bit
    ):
        raise ValueError("Unexpected template or quantization")
    run.update(
        model=model.metadata,
        generation=model.model.generation_config.to_dict(),
        quantization=model.model.config.quantization_config.to_dict(),
        inference_start_utc=now(),
    )
    print("DOCQA model ready", flush=True)

    def save(filename):
        run.update(saved_utc=now(), peak_memory_bytes=torch.cuda.max_memory_allocated())
        data = json.dumps(run, ensure_ascii=False, allow_nan=False).encode()
        rev = persist(api, repo, owner, f"runs/{job}/{filename}", data)
        print(
            "DOCQA verified",
            filename,
            len(run["responses"]),
            rev,
            hashlib.sha256(data).hexdigest(),
            flush=True,
        )

    deadline = run["setup_start_unix"] + int(env["RUN_SECONDS"]) - 120
    execute(model, run, save, deadline)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Trace locations but no environment, document text or arbitrary HTTP error bodies.
        print(
            "DOCQA failure",
            type(exc).__name__,
            getattr(getattr(exc, "response", None), "status_code", None),
            flush=True,
        )
        for frame in traceback.extract_tb(exc.__traceback__):
            print(
                "DOCQA frame",
                os.path.basename(frame.filename),
                frame.name,
                frame.lineno,
            )
        raise SystemExit(1) from None
