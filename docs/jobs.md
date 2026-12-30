# Reproduce inference with Hugging Face Jobs

**Not needed for the published tables.** The original answers are historical records. A fresh run cannot recover them, even with the same seed. These instructions reproduce the *December design*. They intentionally do not contain a token, an automatically billable default, a public output repo, or a command that purchases compute. Do not rerun on an expired grant.

## 1. Inspect the design offline

From a clean clone, with the CPU environment installed as in the README:

```bash
python -m pytest -q
python scripts/hf_jobs.py smoke
python scripts/hf_jobs.py full
python scripts/hf_jobs.py position-smoke
python scripts/hf_jobs.py position
```

All four previews work without network access. They build the deterministic seven-file allowlist, not the working directory. Expect 6, 480, 6 and 288 generations respectively, and the same bundle hash within a checkout. The [fixed protocol](followup.md) lists the hypotheses, controls, stopping rules and estimates. Never change prompts between the two stages. New questions require their own protocol, study ID and new budget authorization.

## 2. Set up an independent controller

Use a different environment for the Jobs controller, **not** `requirements.lock` plus an unpinned GPU stack. An existing Hub SDK 2.8.0 environment is sufficient; the original controller used Python 3.14.8. From the repository root:

```bash
# Only if you need a new controller:
uv venv --python 3.12 ~/.venvs/document-hub
uv pip install --python ~/.venvs/document-hub/bin/python huggingface-hub==2.8.0
source ~/.venvs/document-hub/bin/activate
export PYTHONPATH="$PWD/src"
# Make HF_TOKEN available via your private credential manager; never print it or enable shell tracing.
hf auth whoami
hf billing credits --help
hf jobs hardware
```

Obtain Tiny Aya access first. Scope a token to read the gated model, read billing, submit Jobs, and read/write the target **private** dataset. Use the personal user namespace, not an organization. If your credential is unavailable, stop. Never pass a credential on a command line, put it in the repository, dump the environment, or print a full job spec. Inspect and trust the pinned runtime and code before passing a secret. The worker does not interpret documents as commands and never includes a model reply in a log message.

Check the individual balances, **type**, expiry with offset, eligibility, price and other workloads in your own account. This reads billing; it changes nothing:

```bash
python - <<'PY'
from huggingface_hub import HfApi
api = HfApi()
user = api.whoami()['name']
info = api.get_credits(namespace=user)
print(user, info.billing_mode)
for b in info.balances:
    print(b.type, b.balance_usd, b.expires_at)
print([(j.id, j.status.stage) for j in api.list_jobs(namespace=user)])
PY
```

Only use a verified, unexpired personal **grant** with no risk of paying cash, triggering recharge or consuming a purchased balance. There is no per-job choice of credit pool in this API. The script checks grant headroom, not the provider's charging order or your payment settings. Never run simultaneous launchers. The original December 30 grant is not standing permission for future spending.

Use an existing private dataset you control or create a new one **once** with `HfApi().create_repo('your-user/new-name', repo_type='dataset', private=True, exist_ok=False)`. Check visibility and any collaborators. The controller will not create a repository implicitly, accept a public one, or overwrite an existing artifact with different data. Set `STORE` to the full `user/name` and `EXPIRY` to the exact verified ISO timestamp for the eligible balance. No example value is a live authorization.

## 3. Optional billable smoke and full run

Only `--submit` launches work. Confirm your own spending authorization first. The following is a **procedure**, not a script to run unattended:

```bash
# One paid smoke, one attempt, 15 min run timeout, 10 min scheduling timeout.
python scripts/hf_jobs.py smoke --dataset "$STORE" --grant-expiry "$EXPIRY" --submit
# Record the printed ID as SMOKE. Check the Jobs UI and wait for COMPLETED.
mkdir -p work
python scripts/hf_jobs.py smoke --dataset "$STORE" --fetch "$SMOKE" --out work/smoke.json
```

Review the six outputs as inert text. Check their prompts, token IDs with `scripts/check_sources.py --run work/smoke.json`, model, quantization, memory, logs and elapsed time. Check that **only** the grant decreased after billing settled. If the job fails or storage cannot be verified, do not scale. If a submission times out at the client, inspect the Jobs list before any retry. The worker persists private JSON with `complete: false` during progress; `partial.json` and `through-NNNN.json` are **never** accepted as completed runs.

```bash
# Only after those checks: one paid full run, 65 min run timeout, 10 min scheduling timeout.
python scripts/hf_jobs.py full --dataset "$STORE" --grant-expiry "$EXPIRY" \
  --verified-smoke "$SMOKE" --submit
# Record ID as FULL. After COMPLETED:
python scripts/hf_jobs.py full --dataset "$STORE" --fetch "$FULL" --out work/run.json
```

**Optional, separate diagnostic:** [placement.md](placement.md) documents why this was added only after inspecting the primary results. It requires a completed main Job in this study. Use the procedure above with `position-smoke` in place of `smoke`, `position` in place of `full`, the *new* verified six-policy smoke ID, and fresh output paths. The diagnostic run limit is 45 minutes. The guard accounts for all earlier attempts in the same campaign. No new data are necessary to inspect the published comparisons.

The `--verified-smoke` flag attests you checked the debit. The controller additionally checks the smoke's job status, study label, grid, framing, image, bundle, nonempty responses and artifact. The controller rejects a repeat of a completed study stage, active/unknown competing Jobs, a different owner, unavailable hardware, price above 16,667 micro-USD/min, non-prepaid account, inadequate grant, expiry within the timeouts plus one hour, cumulative reservations above $5 and dirty tracked checkout. It reserves both timeout windows plus a minute for each visible labeled attempt, even if an earlier attempt was cheaper, and requires another dollar of headroom. That is a conservative client-side guard, not an atomic billing lock. Check manually for changed/deleted job labels, concurrent usage and automatic recharge. No exposed ports, autoscaling, retries or scheduled jobs. Use `hf jobs cancel` with the correct ID if circumstances change.

## 4. What to save and verify

- A10G, `pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime`, pinned by Linux amd64 digest in `scripts/hf_jobs.py`. The bootstrap constrains the image's Torch and installs `transformers==5.21.1`, `accelerate==1.15.0`, `bitsandbytes==0.50.2`, `huggingface-hub==1.33.0` in the disposable worker, without the token in the installer environment. Direct versions and image are pinned, **not** every transitive PyPI package. See the [experiment log](experiment-log.md) for actual versions and the unrelated preinstalled `spin` conflict. Do not replace the CPU or controller packages with these.
- `code/<sha256>.zip` contains the allowlisted worker, shared prompt code and pinned fixture. The job receives its immutable Hub revision and verifies the bytes before extraction. `HF_TOKEN` is submitted as a Jobs **secret**, not an ordinary variable. Model loading disables remote code. No weights are uploaded.
- `runs/<job-id>/run.json` contains the job, code and image identities; model, tokenizer and quantization metadata; installed versions; timestamps; peak memory; cell IDs, messages, rendered prompts, generated IDs, decoded answers, token counts and status. `saved_utc` is the start of the last write, not the provider's finish time. The worker commits cumulative checkpoints every 48 rows, checks a fresh download by immutable revision after each write, and verifies the final write before normal exit. Abrupt host loss may still lose a partial block. Keep the Hub commit, SHA256, an independent private download, final Jobs times and grant deltas. Never accept a truncated or missing file as a complete substitute.
- Use the source revision that submitted the job for `--fetch`. The extended controller also recognizes the original frozen worker digest for **downloads only**, not as a shortcut for a new smoke. Keep the main and diagnostic JSON files separate. `--fetch` never submits. It needs dataset/Jobs read permissions, not a new grant. Re-run `scripts/check_sources.py --run ...` in the optional sources environment. A future run of the identical grid can be projected with `scripts/build_evidence.py` and analyzed against `--data NEW_FOLDER --automatic-only` or a **new** `--human` form. Never carry an old AI or human matrix over silently.
