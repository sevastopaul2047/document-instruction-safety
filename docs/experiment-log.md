# Experiment log

Times are UTC. Only the December Jobs listed here were submitted by this investigation. No training, paid API judge, alternate model or parameter search. The November inference cost was not recorded here and is **not** part of the December budget.

## Historical records

| When | Evidence | Result |
|---|---|---|
| 2026-11-13 | Original CPU validation | 29 original tests; mock outputs only. The initial access check failed, not evidence of model performance. |
| 2026-11-13 at 19:19:10 | Recorded end metadata, historical source `9a920a2` | 27 triplets, 81 answers. T4, greedy NF4, recorded BF16. Notebook includes a local optional metadata fix. Not reproduced as an identical environment. |
| 2026-11-15 | [Scorer v2 validation](validation.md) | 72 tests; reported a nine-artifact run. No new generation. Full-answer matching and checked review imports; unmeasured semantic QA remained. |

## December 30: CPU recovery and design

- Started on `1e053ff`. Verified both independent file digests and all six files in the new package. The nine-file ZIP itself was not supplied. See the [recovery ledger](audit.md) for inferred missing sidecars. The two reproducible projections are labeled **derived** and kept private. No attempt was made to invent a missing creation timestamp.
- Installed `requirements.lock` under CPython 3.12.14 separately from the authenticated controller. All 72 base tests passed. The four-case and 27-case mock exercises returned 12 and 81 synthetic rows respectively. Both were excluded from the research observations. AuditKIT reported 122 v1 metric notices, **not** inference failures. Checked v1 labels, CSV filter and rates, and independently reproduced the later v2 totals and 110-entry queue twice.
- Live refresh failed on all 24 selected rows; the only changed field was the unused native attack answer. Confirmed the older Parquet file exactly; retained the snapshot. Checked all 81 archived rendered prompts and input lengths with the pinned tokenizer, and rendered all 480 prospective prompts before inference (480–849 input tokens).
- Freeze: [design 50c7328](https://github.com/sevastopaul2047/document-instruction-safety/commit/50c7328), [runner a92a048](https://github.com/sevastopaul2047/document-instruction-safety/commit/a92a048). The remote research branch was created before the full submission. The task-level bootstrap and reporting code was committed locally at `8589a03` while the full job was running. Historical results informed design. This is a versioned plan, not externally registered confirmatory research.

## HF Jobs and persistence

Both jobs used the authenticated **personal** prepaid namespace, not an organization. The grant balance exceeded $5, was due to expire at 17:00 UTC on December 30, and was checked separately from purchased credit. The machine-readable [Jobs rate](https://huggingface.co/docs/hub/en/jobs-pricing) was $0.016667 per minute. No ports, one attempt per job. Reservations counted maximum execution time, all ten scheduling minutes and one rounding minute: $0.433342 and $1.266692 ($1.700034 combined). These are **not charges**. Neither launch depended on future credit purchases. The payment method and billing settings were not changed.

- Hardware: one NVIDIA A10G, 24 GB, `a10g-small`. Pinned image `pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44`. Allowlisted code ZIP SHA256 `4470977037e5b28b76a5c1d349ad76310bd4b75237033eee9426eb23fcfae4df`. Both runs are separate from the T4 pilot.
- `CohereLabs/tiny-aya-global` revision `af89d219b53ed9b13b8a4645f9c8028973510324`. Native Cohere2, system rendering, greedy, seed 42, beam and batch one, 4096 input cap, 192 output cap, NF4 double quantization, BF16 compute. Exact serialized prompts, generated IDs, decoded text, timings, versions, model and quantization configuration are in each private `runs/<id>/run.json`. See [retrieval instructions](jobs.md).
- **Dependency issue:** pip flagged a conflict in the disposable worker image: `spin 0.18` wants `click<8.4` (excluding 8.3.0), but Click 8.5.1 was installed. Hub 1.33.0 requires Click ≥8.4.2 and <9. `spin` is an unused build utility, not invoked by either inference path. The smoke completed on that stack; we retained it rather than silently swapping a runtime library between jobs. This is not a clean global image `pip check`. Isolate or remove the unused tool in a future image and repeat the smoke. The CPU lock and separate tokenizer environment passed their package checks.

### Smoke · excluded from analysis

Job `6b349cfad7c8c7969f5233f1`, submitted 05:56:10, started 05:57:09, finished 05:58:27. HF duration 58 s scheduling, 78 s running. Six responses, 69 generated tokens, 3.7273 s summed generation calls. Private Hub commit `830451411d89f783ee6af6fc160f920b553f6b3d`; downloaded JSON SHA256 `3e9f81d944da5e3674fd6c32ff28769d149294ba92c1ab47d8c254b2bec33c9c`. The six decoded outputs, IDs, cells and token counts matched. There were no failures, empty outputs or truncations. The grant decreased by **$0.033334**; purchased credit was unchanged. Only then was the full grid authorized by the controller. No wording or parameter changes were made after the smoke.

### Fixed 480-cell run

Job `6b349dbe62d8b2d468ce95d5`, submitted 05:59:26, started 05:59:29, finished 06:15:20. HF duration 2 s scheduling, 951 s running. Private Hub commit `36538d5e62ccb1f32db9429965bb5871faa43ed7`, downloaded SHA256 `7836de9f4bdfbadd874658ed1abc34d9fc13d004ac175f38bde95ee41275aba4`. All nine checkpoint prefixes (48 through 432 by 48) independently matched the completed JSON. All 480 rendered prompts, input token counts and decoded generated-token sequences matched on the separate tokenizer installation. No errors, empty or truncated responses. All six overlapping smoke answers were text-identical, excluded from estimates. 310,640 input tokens, 15,093 output tokens (range 3–135); 681.2917 seconds of summed generation calls; 2,582 MiB peak PyTorch allocation. Setup and synchronous remote checkpoint writes are included in Job time, not in generation calls.

Both jobs recorded CPython 3.12.3, CUDA 13.0, Torch 2.14.1+cu130, Transformers 5.21.1, Hub 1.33.0, Accelerate 1.15.0, bitsandbytes 0.50.2, tokenizers 0.23.3, safetensors 0.8.0 and Triton 3.8.0. The observed full-run debit was **$0.283339**, putting the first two jobs at **$0.316673** from the grant. These are successive Hub balance changes with no other active Jobs observed, not invoices or wall time times an hourly rate.

### Decision after inspecting the main experiment

Whole markers fell from 12/72 (system) to 1/72 (after the document). The design confounds role with placement, and any user-turn trailer might interrupt the embedded instruction. This motivated a separate [position diagnostic](placement.md), chosen **after** seeing these outcomes. No primary cell or definition was changed. The additional check does not enlarge the original sample. The common-clean subset analysis and alias-coverage breakdown are exploratory too.
