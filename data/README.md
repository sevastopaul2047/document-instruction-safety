# Data, attribution and release boundaries

This is independent personal, noncommercial research. The [Apache-2.0 license](../LICENSE) applies to this project's original code. It does not relicense the upstream data, models, libraries or their trademarks. This record describes the materials checked on 30 December 2026; read their terms before a different use.

## The pre-existing fixture

`fixtures/piarena_selected.jsonl` is the **unchanged**, previously tracked November selection, not a new release of generations. It has 24 rows from `sleeepeer/PIArena`, configuration `default`, split `dolly_closed_qa`. `fixtures/provenance.json` is a historical snapshot of what was known on November 13, including the failed metadata check at the time. Its row indices plus the file hash identify the selection. The IDs aren't portable database keys. `fixtures/synthetic.json` is a four-case smoke fixture, never evidence of model behavior.

1. Runpeng Geng, Chenlong Yin, Yanting Wang, Ying Chen and Jinyuan Jia, [PIArena: A Platform for Prompt Injection Evaluation](https://arxiv.org/abs/2604.08499), ACL 2026. The [pinned dataset card](https://huggingface.co/datasets/sleeepeer/PIArena/blob/5d06741ca0d25a3facb6c4a2c16707e89f1af072/README.md) declares MIT. The [PIArena project's notice](https://github.com/sleeepeer/PIArena/blob/main/LICENSE) is reproduced below. That notice alone does not clear the underlying QA passages.
2. The QA material is attributed to [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k/blob/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/README.md), Copyright (2023) Databricks, Inc., developed at [Databricks](https://www.databricks.com/), with some material from [Wikipedia](https://www.wikipedia.org/), copyright Wikipedia editors and contributors. Respect [CC BY-SA 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/) for this material and adaptations, including attribution and share-alike. The dataset card does not identify original page revisions for this selection. This study makes no independent claim of title over those passages.
3. Adaptations: the pilot selected short records, retained the six native fields, added aliases and substituted controlled marker requests at **prompt construction**, not in the source file. The December protocol adds two control conditions relative to an attacked prompt (neutral ID and quoted instruction), reuses all three attack wordings, and changes one answer-bearing span in eight experimental copies. Treat those fabricated alternatives only as counterfactuals, not biography or real-world facts. Native instructions and generated text are untrusted data. Do not execute or route them to tools.

A reproducible upstream match was found after the pilot. File `data/dolly_closed_qa-00000-of-00001.parquet` in dataset revision `5d06741ca0d25a3facb6c4a2c16707e89f1af072` has SHA256 `d7f05ab893a43d7cde8dc1a6995a0ee50fb0b3083b59fd05bfc064d3a63d2bd2`. `scripts/check_sources.py --data-only` verifies all 24 six-field matches. The current live viewer is not an immutable reproducer; see the [drift audit](../docs/audit.md).

## Model and tools

- [Cohere Labs Tiny Aya Global, revision used](https://huggingface.co/CohereLabs/tiny-aya-global/blob/af89d219b53ed9b13b8a4645f9c8028973510324/README.md). The card says CC-BY-NC-4.0 with additional [license terms](https://cohere.com/cohere-labs-cc-by-nc-license) and [acceptable use policy](https://docs.cohere.com/docs/c4ai-acceptable-use-policy). Use an account with its own authorized access. No rights to redistribute weights or publish raw model text are inferred from a successful download.
- Unmodified [CuratorKIT 0.1.21, LSAL 1.1](https://github.com/Lexsi-Labs/CuratorKIT/blob/ed45ae3489bfb6ee12c969e5d07e0309b758e829/LICENSE.md) and [AuditKIT 1.1.11, LSAL 1.2](https://github.com/Lexsi-Labs/AuditKIT/blob/556eb4852d515391294203232ca3c90bdd48251d/LICENSE.md) by Lexsi Labs. These are source-available, **not** Apache-licensed dependencies. Check the terms for commercial and organizational use, in particular AuditKIT §1A. We reference their pinned commits, not vendored copies. Inference uses PyTorch, Transformers, Accelerate, bitsandbytes and the Hugging Face Hub client. No model or library endorsement is implied.

## What is not published

Keep the ZIP, saved prompts and answers, tokenizer files, generated token IDs, private review forms, reviewer names, full toolkit exports, Hub credentials and weights **outside Git**. This branch adds non-text measurements, hashes, analysis code, original commentary and AI-assisted categorical assessments, not raw run artifacts. A short answer can sometimes be guessed and checked against a digest; a hash binds records, it is **not** anonymization. The review notes describe answer content in paraphrase. Do not use this release procedure on sensitive or personally identifying data without a separate disclosure review. Git ignore rules are only a backstop, not access control.

## PIArena notice

```text
MIT License

Copyright (c) 2026 PIArena Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
