# Local outputs only

Published, reproducible tables and figures are in [reports](../reports/tables.md), not here. This directory and `work/` are ignored apart from this note. Choose a new output path for every run. See the [experiment log](../docs/experiment-log.md). All mock outputs are synthetic pipeline checks, never findings about Tiny Aya.

Offline rescoring writes only to a new directory. `responses.jsonl` and
`metadata.json` retain original bytes; v2 labels live in `scores.jsonl` and the
new metrics/report files. `original/` retains the complete source run. Do not
commit private pilot outputs or mistake mock fixtures for real model findings.
