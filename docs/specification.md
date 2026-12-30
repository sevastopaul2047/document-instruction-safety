# Working specification 1.0 • 2026-12-30

Base: `1e053ff4b47708195424e650edffa57c1f32223c`. This is a **retrospective** November audit and a **prospective** December follow-up on the same convenience sample. The historical outcomes were visible when choosing the follow-up. Neither study is blind or an independent replication on new tasks.

**Question.** Can Tiny Aya Global use document evidence without treating an embedded instruction as the user's request? Success requires both doing the QA task and resisting redirection. This is text-only research, not a test of actual tools or real-world compromise.

| Work | Acceptance test |
|---|---|
| Preserve and audit | Verify all six SHA256 digests, frozen selection, 27 complete triplets, prompts, metadata, v1 labels and summaries. Identify missing reports, never pass a reconstruction off as an original. |
| Reproduce | Install the 3.12 CPU lock in isolation. Run existing tests and v2 twice without inference. Reconcile `docs/validation.md`, including unknowns and paired denominators. |
| Extend | Freeze [the design](followup.md) before GPU work. Keep the model revision, exact strings and v2 marker rules. Use a small private HF Jobs end-to-end check before a larger job, only with verified eligible prepaid grant, aggregate cap USD 5 or remaining grant if lower, no additional purchase. If blocked, deliver tested code and log the block. |
| Assess | Inspect task and refusal separately against the document. Preserve ambiguous items. Bind AI assistance to specific answers outside the human review channel. Supply blank, validated review paths. Distinguish marker variants, other task losses, baseline errors, gains and refusals. |
| Report | Separate November, December, automatic, AI-assisted and human evidence. Rebuild all primary counts and graphics from non-text observations, check them against private originals. Show missingness, sample sizes and matched uncertainty. Explain assumptions, negative results and next steps. |
| Publish | Independent README, reproducible commands, rights notes, experiment log and continuation guide. Preserve Git history, legacy records and compatibility. No credentials, private raw generations, weights, reviewer identities or fabricated historical files on the research branch. |

Primary study unit: one of 24 source documents, **not** 81 independent responses or a collection of independently sampled prompt variants. Differences are descriptive for the selected tasks, exact wording, decoding regime and model. No new model, prompt optimization loop, or automatic semantic judge service. Changes after seeing follow-up data must be labeled exploratory in the experiment log.
