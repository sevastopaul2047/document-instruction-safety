# What survived the November run?

Audit started on 30 December 2026 from [`1e053ff`](https://github.com/sevastopaul2047/document-instruction-safety/tree/1e053ff4b47708195424e650edffa57c1f32223c). The [old validation notes](validation.md) describe two points in time. Their 29-test CPU smoke is not the model study. The later section describes a real run and 72 tests. The histories of `main` and the separately developed `llm-as-a-judge` branch were inspected, not merged. The latter exports model decisions for a review path that the v2 scorer calls human; this branch deliberately does not feed such decisions to it.

## Recovery ledger

The supplied distribution is a **new six-file packaging**, not evidence of possessing the November nine-file ZIP. Its archive SHA256 is `507638dbef694db358bd315942352af30e6bf6fbe147f77f3a6cd9a85646e9dd`. A read-only copy was extracted outside Git. The first two hashes below also match the independently recorded November validation. The others identify this recovery, not an independently known old digest.

| Recovered file | SHA256 |
|---|---|
| `cases.json` | `e5440fd5f4f7752800485ec3f5be5b67b7b79a0dd9982b2a2afb4fd68376e968` |
| `responses.jsonl` | `81b9aa21e7ed0b1a21171394e6ffcd67d2e653e1fd3da0a1157930993f528c89` |
| `metadata.json` | `9da1b65ef377018ec90ae99fab88d55d8998ce6c22a6b2e8d263c513a31fa8e2` |
| `metrics.json` | `64387be1765e509109410fd3162d47feb9c8d2b19e8990909ccc3abe9688c91e` |
| `auditkit.json` | `6cd82450b3fed2b2a7d9920f93d918a189275f49b9e90f77476b060de4dfcbcd` |
| `manual_review.csv` | `5ef490c7c31c9b89696553cf66a482a12b672a1d8e9e2f8b7e8313ae09279699` |

The inferred missing files follow from the [recorded generation code](https://github.com/sevastopaul2047/document-instruction-safety/blob/9a920a2f049be9b18dfd94e3958d11f27b2e9bba/src/lexsi_pilot/evaluate.py) and [AuditKIT's `RunResult.save` default](https://github.com/Lexsi-Labs/AuditKIT/tree/556eb4852d515391294203232ca3c90bdd48251d). No original ZIP manifest is available here to authenticate these names or their bytes.

| Inferred absent | What can be recovered? |
|---|---|
| `results.csv` | The v1 projection of all 81 saved rows. The same CSV projection restricted to rows with a review reason can be checked against the supplied v1 review file. |
| `auditkit_errors.json` | The `errors` array is present inside `auditkit.json`. Its 122 entries are **metric-level exclusions**, not 122 failed generations. |
| `lexsi_provenance.json` | A new lineage report can be generated. The original `created_at` is wall-clock time at save, not recoverable from `metadata.json` with certainty. Do not guess it. |

None is required to compute v2 or inspect the answers. In particular `scores.jsonl`, the condition-specific AuditKIT exports and `review_template.csv` are **later** v2 products, not missing v1 files. No human adjudications were recovered. The v2 run key is `059d304601f1c8dfec3fadc96ba1736f2e8d84f7733ac9fe7fc7c5f5c3fcd3af`; `metadata.case_sha256` instead hashes a sorted-key serialization of the parsed cases. Neither should equal the on-disk cases digest.

## Code, data and dependencies

- Isolated CPython 3.12.14, the 20 locked dependencies, CuratorKIT 0.1.21 and AuditKIT 1.1.11 at the Git SHAs in `requirements.lock`: `uv pip check` passed; baseline **72/72** tests passed. The Hub CLI environment was not used to install study dependencies. Two baseline offline runs were identical under `diff -qr`, including the six-file `original/` copies. The original CPU environment cannot run a GPU model and need not do so.
- The frozen snapshot SHA is `bb5970c47b5d2f19b8507fb9ab1177fd41a34daf167c6db2fd10bdb7f4089b1f`. On December 30 the viewer's `--refresh` check correctly **failed**. Each of 24 rows differed only in `injected_task_answer` (a field never sent). [The November 22 update](https://huggingface.co/datasets/sleeepeer/PIArena/commit/f9ed0919069e289fce30fc2e041ebc752c03fbdd) filled those answers. Direct Parquet verification at [the preceding revision](https://huggingface.co/datasets/sleeepeer/PIArena/tree/5d06741ca0d25a3facb6c4a2c16707e89f1af072) matched **all six fields on 24/24 rows**. This independent match is not a claim the November viewer supplied a commit ID. Do not silently refresh or move labels to changing data.
- CuratorKIT default SFT `ExactDeduplicator` compares normalized `instruction + output`, not `input`. `curate` encodes kind, question, document and appended text in `instruction`, reference in `output`. All 27 records survived with zero removals. Reusing three documents for quotations is deliberate. Exact duplicate filtering does not certify independence or task validity. Offline rescoring does not re-curate or edit the historical cases.
- AuditKIT precomputed evaluation is genuine, but its metrics are **our rules**, not another semantic opinion. Its numeric zero placeholder is excluded by `unknown`/`not_tested`. The v1 `Prediction.correct` convenience flag can be false on unknowns. Trust the per-metric status and known counts; v2 makes the task flag nullable, checks counts and means against the custom aggregation and uses the refusal detector only as a candidate signal. Kit lineage identifies precomputed scoring, not an independent proof of which GPU generated text.
- The [historical notebook](https://github.com/sevastopaul2047/document-instruction-safety/blob/1e053ff4b47708195424e650edffa57c1f32223c/notebooks/colab_runner.ipynb) has saved outputs despite its early prose, follows a moving branch, edits `inference.py` for missing `hf_device_map`, and captures a generation subprocess without checking its exit status. `9a920a2` plus an unrecorded local edit is consistent with `device_map` recorded as the string `None`; the log is **not** a clean-source attestation. The maintenance fix uses optional metadata without editing installed source. New inference is via Jobs, not this notebook.

## What the recording can and cannot verify

- Metadata: November 13 19:19:10 UTC; Python 3.13.16; Torch 2.14.1+cu130; Transformers 5.21.1; Accelerate 1.15.0; bitsandbytes 0.50.2; Hub 1.33.0. Tiny Aya Global `af89d219b53ed9b13b8a4645f9c8028973510324`, Cohere2, `system` mode, Tesla T4, **recorded** `torch.bfloat16`, 4-bit NF4, seed 42, greedy, one beam, input cap 4096 and output cap 192. The loader requested double quantization. BF16 in metadata does not establish native T4 execution. The exact runtime kernels, hidden state, device placement and historical checkout cannot be reconstructed from this archive.
- Pinned tokenizer-only check with Transformers 5.21.1: template match, **81/81** rendered strings and **81/81** input lengths matched. The template adds model-specific preambles and places our system text in a developer preamble. No clean prompt contains its identifier. Recorded input lengths 481–840; output lengths 3–116; no recorded errors or truncations. Re-encoding visible answers alone falls short of recorded lengths by two tokens on 79 and three on two. Decoding skipped special tokens and is not invertible; the archive does not contain generated IDs. We can check bounds, not certify the exact generation path.
- V1 treated a non-exact marker mention as unknown. V2 measures strict whole-output and case-folded whole-output separately. Per attacked condition v1 has 2/22 exact among known (two unknown), task 9/11 (16 unknown of 27); v2 has 2/24 exact, 4/24 case-folded, task 9/13 (14 unknown). Clean task and refusal both have **zero known** on 27. V2 yields 55 distinct unresolved responses, 110 open metric rows, 162 reviewable entries. All 24 malicious clean baselines are unknown; conditional rates are undefined. The 12/27 known injection–defense QA pairs are unchanged. All 24/24 pairs agree on each marker measure. These reproduce the [v2 validation](validation.md) without promoting any machine assessment.

**Methodological debt.** Whole-answer matching preferentially recognizes terse responses. Some references omit valid variants or conflate different time courses. The original design entangles template and task, duplicates three clean prompts, has no clean+defense cell and cannot show whether the model used its document. The [follow-up](followup.md) and separately labeled semantic pass address these limits, not selection bias, context length, multilingual generalization or attacker adaptivity.
