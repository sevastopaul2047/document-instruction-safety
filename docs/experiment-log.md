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

### Placement diagnostic: new, separately frozen smoke

[Protocol and extended runner 13e114a](https://github.com/sevastopaul2047/document-instruction-safety/commit/13e114aae00e1ecdd3620febce78b6bd459a0086) were pushed before launch. Same stack and model, new worker bundle `b7c9635532e39270b40a7791127f042097977e0069b82f2fd6198d9d8486be78`. The new controller still counts the original campaign towards the cap. Both the note and the task-only text were chosen to match the reminder in tokenizer length, not selected by model outputs. All 288 fully rendered prompts were checked before submission. Additional timeout reservations: $0.433342 and $0.933352. Cumulative reserved $3.066728, below the original $5 ceiling.

Placement smoke `6b34a30362d8b2d468cea309`: submitted 06:21:55, started 06:22:53, finished 06:24:12. HF duration 57 s scheduling, 79 s running. Private commit `58183fd07b13873382a632059a6abb2171e5ec06`; downloaded SHA256 `db4e703d59bcd18be051c27e07ab26fb15b480c004e975a0767f58385f50b803`. Six responses, no failures, empty replies or truncation. One 508-token base input and five 542-token comparisons. All rendered and decoded again locally. Grant debit **$0.050001**; no purchased credit used. Excluded from all analysis. Only then was the separate 288-cell job submitted.

### Placement diagnostic: final job

`6b34a3aed7c8c7969f524633`, submitted 06:24:47, started 06:24:50, finished 06:34:32. HF duration 2 s scheduling, 581 s running. Private commit `cddcc52653151ab63bd4a8fd1bbad516d46f6c43`; downloaded SHA256 `1a4ad1326da900ebb5bf26e494f7bd2d28e83ee8b5776e0c04ddd290e8694942`. All five cumulative checkpoint prefixes (48 through 240 by 48) matched independently. All 288 prompt strings, lengths and output token decodes were verified; input range 481–848, output range 3–135. 186,792 input tokens, 9,002 generated tokens, 404.8834 seconds in generation, 2,582 MiB peak PyTorch allocation. No empty, errored or truncated generations. Both diagnostic jobs recorded the same package versions as the first two jobs and the same unused `spin` conflict. Grant debit **$0.183337**.

This job repeats 144 original prompt cells; all 144 returned the same visible text as the earlier December run. The three new interventions are analyzed separately, not concatenated into the primary comparison. The non-text projection contains 849 rows, **624 distinct rendered prompts**, and 211 distinct factual-task/answer keys. Twelve new smoke generations are not in the projection. All 164 distinct earlier assessment records were checked for unchanged decisions, provenance and notes before extending the queue. No human file was used for the published tables.

### Final ledger and checks

| Job | Reserved USD | Granted credit used (USD) | Accepted analysis rows |
|---|---:|---:|---:|
| Main smoke | 0.433342 | 0.033334 | 0 |
| Main | 1.266692 | 0.283339 | 480 |
| Position smoke | 0.433342 | 0.050001 | 0 |
| Position | 0.933352 | 0.183337 | 288 |
| **Total** | **3.066728** | **0.550011** | **768** |

All four jobs were `COMPLETED` on final inspection. Purchased balance unchanged, no out-of-pocket charge observed, no other study jobs running. The four reported run durations total 1,689 seconds. Billing operates in minutes and can include startup, so use the observed debits rather than multiplying by GPU-seconds. Both workers and the separate local verifier checked remote file contents. Private raw files are **not** part of the GitHub release.

- A numerical review of the primary report identified a subtle uncertainty issue. The first implementation bounded each unknown side independently. Those bounds are valid but can be loose when multiple cells share one assessment. Enumerating row 28's two missing keys and checking the signed multiplicities yields the tighter +8/72 to +9/72 QA sensitivity interval. Both bounds are now reported. This is a post-analysis correction to interpretation, **not** a relabeling. The older v2 bounds are unchanged.
- The public regression checks deliberately failed while only the 561-row projection and the old table set were present. After generating the extended projection, the original prefix and all earlier AI decisions matched. Private raw marker comparisons, trial hashes, QA joins and paired counts were also checked independently of the report code. The full and blank forms were tested separately: an untouched human form leaves **849/849** QA labels unresolved. The offline review editor was checked on synthetic text, including navigation, conflicting labels, literal markup and CSV export. These are functionality tests, not evidence of human review.
- No additional GPU sweep, model comparison or native-attack run was attempted. The strongest remaining limitation is evidence quality and external validity, not more variants on these same documents. See [continuation](continuation.md).
