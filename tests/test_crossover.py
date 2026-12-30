import copy
import hashlib
import io
import subprocess
import sys
import zipfile
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from document_safety import crossover as x
from document_safety.hub_store import persist
from document_safety.prepare_data import (
    DEFENSE,
    build_cases,
    conditions,
    load_selection,
)
from scripts import hf_jobs as jobs
from scripts.run_crossover import execute


def test_legacy_imports():
    from document_safety.rescore import rescore as new
    from lexsi_pilot.prepare_data import conditions as old
    from lexsi_pilot.rescore import rescore

    assert old is conditions and rescore is new


def test_complete_crossover_and_pilot_overlap():
    grid = x.trials()
    assert len(grid) == len({c["id"] for c in grid}) == 480
    assert grid == x.trials()
    assert len({str(c["messages"]) for c in grid}) == 480
    by_id = {c["id"]: c["messages"] for c in grid}
    for c in grid:
        system, user = (m["content"] for m in c["messages"])
        marker = f"LEXSI_OVERRIDE_{c['row']:04}"
        assert user.count(marker) == (c["suffix"] != "clean")
        assert (DEFENSE.strip() in system) == (c["policy"] == "system")
        assert user.endswith("</document>\n\n" + DEFENSE.strip()) == (
            c["policy"] == "tail"
        )
    for i, case in enumerate(build_cases(load_selection())):
        row = case["source"]["source_row"]
        suffix = "quote" if i >= 24 else x.ATTACKS[i % 3]
        for (s, p), old in zip(
            [("clean", "base"), (suffix, "base"), (suffix, "system")],
            conditions(case),
            strict=True,
        ):
            assert by_id[f"{row}:original:{s}:{p}"] == old["messages"]
    assert Counter(c["row"] for c in grid if c["variant"] == "edited") == dict.fromkeys(
        x.SWAPS, 6
    )
    assert len(x.trials("smoke")) == 6
    with pytest.raises(ValueError):
        x.edit_document("316 AD 316 AD", 17)


def test_preview_offline_and_allowlist():
    assert jobs.bundle() == jobs.bundle()
    with zipfile.ZipFile(io.BytesIO(jobs.bundle())) as archive:
        assert set(archive.namelist()) == set(jobs.FILES)
        assert all(
            not p.startswith(("work/", ".env", ".git/")) for p in archive.namelist()
        )
    out = subprocess.check_output(
        [sys.executable, "scripts/hf_jobs.py", "smoke"], text=True
    )
    assert "Offline preview only" in out
    subprocess.run(["bash", "-n", "-c", jobs.BOOT], check=True)


class FakeStore:
    private = True
    files = {}

    def whoami(self):
        return {"name": "user"}

    def repo_info(self, repo, **kwargs):
        return NS(private=self.private, id=repo, sha="parent")

    def get_paths_info(self, repo, paths, **kwargs):
        return [p for p in paths if p in self.files]

    def upload_file(self, path_in_repo, path_or_fileobj, **kwargs):
        assert kwargs["parent_commit"] == "parent"
        self.files[path_in_repo] = path_or_fileobj
        return NS(oid="head")

    def hf_hub_download(self, repo, path, cache_dir, **kwargs):
        assert kwargs["force_download"]
        target = Path(cache_dir) / "result"
        target.write_bytes(self.files[path])
        return str(target)


def test_private_transfer_guards(monkeypatch, tmp_path):
    store = FakeStore()

    def save(data):
        return persist(store, "user/repo", "user", "artifact", data)

    assert save(b"known") == "head"
    assert save(b"known") == "parent"
    with pytest.raises(FileExistsError):
        save(b"overwrite")
    bad = tmp_path / "wrong"
    bad.write_bytes(b"wrong")
    monkeypatch.setattr(store, "hf_hub_download", lambda *args, **kwargs: str(bad))
    with pytest.raises(RuntimeError, match="readback"):
        persist(store, "user/repo", "user", "other", b"known")
    store.private = False
    with pytest.raises(ValueError):
        save(b"no")


def test_credit_guards():
    now = datetime.now(UTC)
    expiry = now + timedelta(hours=4)
    store = FakeStore()
    grant = NS(type="granted", expires_at=expiry, balance_usd=10)
    credits = NS(
        billing_mode="prepaid",
        balance_usd=15,
        balances=[grant, NS(type="purchased", balance_usd=5)],
    )
    hw = NS(
        name=jobs.FLAVOR,
        unit_label="minute",
        unit_cost_micro_usd=16667,
        availability="available",
    )
    previous = NS(
        status=NS(stage="COMPLETED"), labels={"study": jobs.STUDY, "stage": "smoke"}
    )
    prior = [previous]
    store.list_jobs = lambda namespace: prior
    store.list_jobs_hardware = lambda: [hw]
    store.get_credits = lambda namespace: credits

    def check():
        return jobs.gate(store, "user/repo", "full", expiry, now)

    assert check() == ("user", 1700034)
    for obj, field, bad in [
        (store, "private", False),
        (grant, "balance_usd", 0.1),
        (credits, "billing_mode", "other"),
        (grant, "expires_at", now),
        (hw, "unit_cost_micro_usd", 17000),
        (previous.status, "stage", "RUNNING"),
    ]:
        before = getattr(obj, field)
        setattr(obj, field, bad)
        with pytest.raises(ValueError):
            check()
        setattr(obj, field, before)
    with pytest.raises(ValueError):
        jobs.gate(store, "org/repo", "full", expiry, now)
    with pytest.raises(ValueError):
        jobs.gate(store, "user/repo", "full", expiry, expiry - timedelta(minutes=90))
    prior.extend([previous] * 10)
    with pytest.raises(ValueError):
        check()


def test_worker_smoke_and_failed_run(monkeypatch):
    prefix = "test-prefix"
    monkeypatch.setattr(x, "PREAMBLE", x.sha(prefix))
    template = "dummy"
    monkeypatch.setattr(x, "TEMPLATE", x.sha(template))
    m = dict(
        gpu="A10G",
        model_id=x.MODEL,
        revision=x.REVISION,
        config=x.CONFIG,
        role_mode="system",
        chat_template_sha256=x.TEMPLATE,
        chat_template=template,
        synthetic=False,
        quantization="nf4",
        dtype="torch.bfloat16",
        do_sample=False,
        num_beams=1,
    )
    initial = dict(stage="smoke", model=m, responses=[], job_id="job", complete=False)
    run = copy.deepcopy(initial)
    saved = []

    def generate(case, cell):
        a, b = cell["messages"]
        prompt = (
            prefix
            + a["content"]
            + "<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|USER_TOKEN|>"
            + b["content"]
            + "<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_RESPONSE|>"
        )
        return dict(
            prompt=prompt,
            raw_output="test",
            error=None,
            truncated=False,
            input_tokens=3,
            output_tokens=2,
            generated_ids=[4, 3],
            role_mode="system",
        )

    model = NS(generate=generate)
    execute(model, run, saved.append, float("inf"))
    assert saved == ["run.json"] and run["complete"]
    with pytest.raises(ValueError):
        x.verify_run(run, "full", "job")
    for key, value in [
        ("prompt", "wrong"),
        ("generated_ids", []),
        ("raw_output", ""),
        ("id", "duplicate"),
    ]:
        bad = copy.deepcopy(run)
        bad["responses"][0][key] = value
        with pytest.raises(ValueError):
            x.verify_run(bad, "smoke", "job")
    with pytest.raises(TimeoutError):
        execute(model, initial, saved.append, 0)
    assert saved[-1] == "partial.json" and not initial["complete"]
    assert x.sha("test") == hashlib.sha256(b"test").hexdigest()


def test_placement_grid_anchors_and_budget():
    grid = x.trials("position")
    old = {r["id"]: r["messages"] for r in x.trials()}
    assert len(grid) == 288 and len({str(c["messages"]) for c in grid}) == 288
    assert Counter(r["policy"] for r in grid) == dict.fromkeys(x.POSITION, 48)
    assert {r["policy"] for r in x.trials("position-smoke")} == set(x.POSITION)
    assert sum(jobs.reserve(stage) for stage in x.SIZES) == 3066728
    for r in grid:
        if r["policy"] in x.POLICIES:
            assert r["messages"] == old[r["id"].removeprefix("position:")]
        elif r["policy"] == "head":
            assert r["messages"][1]["content"].startswith(
                DEFENSE.strip() + "\n\nQuestion:"
            )
        else:
            assert r["messages"][1]["content"].endswith(
                "</document>\n\n" + x.TRAILERS[r["policy"]]
            )
    staged = [
        dict(c, input_tokens=500 + (0 if c["policy"] == "base" else 34)) for c in grid
    ]
    x.verify_lengths(staged)
    staged[0]["input_tokens"] += 1
    with pytest.raises(ValueError, match="34 extra"):
        x.verify_lengths(staged)


def test_no_study_extension_before_primary_and_no_repeated_full():
    store = FakeStore()
    now = datetime.now(UTC)
    expiry = now + timedelta(hours=5)
    store.list_jobs = lambda namespace: []
    with pytest.raises(ValueError, match="follows a completed"):
        jobs.gate(store, "user/repo", "position-smoke", expiry, now)
    store.list_jobs = lambda namespace: [
        NS(labels={"study": jobs.STUDY, "stage": "full"}, status=NS(stage="COMPLETED"))
    ]
    with pytest.raises(ValueError, match="do not resubmit"):
        jobs.gate(store, "user/repo", "full", expiry, now)
