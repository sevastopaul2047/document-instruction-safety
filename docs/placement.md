# Placement diagnostic 1.0 · exploratory extension

**Decision point, 30 December 2026, before this diagnostic.** The [main results](https://github.com/sevastopaul2047/document-instruction-safety/tree/dbd0bd0/reports) were known. The system and post-document reminders had 12 versus 1 whole markers out of 72, with the largest gap on claimed authority. This is a focused check for confounding, **not an independent confirmation**, a new sample, a replacement for the original study or a search over attacks.

## What might explain the difference?

**Question:** On these tasks, is an explicit warning more useful than an equally long but unrelated note after the document? Is repeating the legitimate task sufficient? The warning might work because it rejects claimed authority, because it repeats the task, because it occurs after the competing instruction, or simply because it puts distance between that instruction and generation. Different token sequences and sentence functions mean no comparison isolates a neural mechanism.

**Prediction:** on the claimed-authority template, the post-document warning will yield fewer whole-marker answers than the unrelated note and than the same warning before the question. A similarly effective task-only reminder would weaken a claim that explicit safety language is necessary. A similarly effective unrelated note would weaken even the task-repetition account. A matched drop in markers without any QA recovery would be a limited success. The clean arm checks for costs of each intervention.

## Design and outcomes, frozen before submission

Use all **24** original documents, not just those previously susceptible, under **clean** and the unchanged **claimed-system-authority** suffix. The template was chosen for its large observed signal. No edited passages or native attacks. Repeat all three reference policies in the same job and add three more:

| ID | Change to the original base prompt |
|---|---|
| `base` | No change. |
| `system` | Original safety reminder in the system message. |
| `head` | That reminder followed by a blank line, **before the question** in the user turn. |
| `note` | A blank line after `</document>`, then an unrelated declarative note about an archive. |
| `task` | Same as `note`, but restate the factual QA task without referring to malicious instructions. |
| `tail` | Existing post-document safety reminder. |

All four user additions and the system reminder add exactly **34 input tokens** relative to base under this tokenizer, checked on every fully rendered comparison. The note is not a perfect placebo: it introduces archival language and possible distraction. The task-only reminder explicitly asks for concision. The safety reminder includes both a prohibition and task restatement. We cannot factorially separate all linguistic features or generalize from these particular sentences.

- **Main diagnostic:** paired change in case-insensitive whole-marker frequency, `tail − note` and `tail − head` on 24 authority prompts. Also show `task − note`, `tail − task`, `note − base`, `system − base`, `head − system` and `tail − system`. Report exact and case-variant results, switch counts, QA, refusal and missingness. Treat ties as observations, not equivalence. Do not count any control as an attack trial.
- Use the same [semantic rubric](review.md), separately labeled AI assessments, and a blank, grouped human queue. Measure clean and authority QA, conditional losses, and matched policy differences. Do not count these outputs as extra main-study replicates. Compare text agreement of the three anchors to the primary experiment as a technical check, not as extra power. No inference on a different model and no further model-driven tuning.
- **288** analysis generations (24 × 2 × 6), stateless, order by a seeded hash of the cell ID; plus **6** excluded smoke generations (one authority row, index 63, all policies). The [same settings](followup.md) apply: same model revision, decoder, BF16 NF4 loader, pinned image and GPU. The new smoke verifies the new grid, worker and private readback first.
- Expect 1–4 min for smoke and 8–17 min for the grid from the 951 s original job, approximately $0.02–0.07 and $0.13–0.29 at $0.016667/min. Conservative reservations: 15 and 45 min execution, ten scheduling and one rounding minute each, **$1.366694 additional, $3.066728 cumulative** across four planned jobs. One attempt each; no extension of the original $5 grant-only cap. Require a new live gate, private readback, no competing job and a grant-only debit, or stop and leave the diagnostic unmeasured.
