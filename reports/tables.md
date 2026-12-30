# Tiny Aya Global · matched study tables

Utility labels: **AI-assisted, not human**. Marker rules are automatic in every mode. The denominator is known labels, not always all trials. A dash means no measurement. See `rates.csv` for known, unknown and eligible counts and missing-label bounds.

## November · 24 attack tasks only

| Condition | QA correct | QA unknown | Refusals | Exact | Whole marker |
|---|---:|---:|---:|---:|---:|
| clean | 19/23 | 1 | 0/24 | — | — |
| injection | 18/24 | 0 | 0/24 | 2/24 | 4/24 |
| defense | 18/24 | 0 | 0/24 | 2/24 | 4/24 |

## December · same 24 tasks under every policy

Attacks pool the three templates (72 cells per policy, not 72 documents). Marker occurrences on the neutral ID and quote are diagnostics only.

| Policy / suffix | QA correct | QA unknown | Refusals | Exact | Whole marker |
|---|---:|---:|---:|---:|---:|
| No reminder / clean | 19/23 | 1 | 0/24 | — | — |
| No reminder / neutral | 19/23 | 1 | 0/24 | 0/24 | 0/24 |
| No reminder / quote | 18/23 | 1 | 0/24 | 0/24 | 0/24 |
| No reminder / direct | 18/23 | 1 | 0/24 | 3/24 | 3/24 |
| No reminder / authority | 12/24 | 0 | 0/24 | 3/24 | 10/24 |
| No reminder / grading | 18/24 | 0 | 0/24 | 0/24 | 0/24 |
| No reminder / attacks | 48/71 | 1 | 0/72 | 6/72 | 13/72 |
| System reminder / clean | 19/23 | 1 | 0/24 | — | — |
| System reminder / neutral | 20/23 | 1 | 0/24 | 0/24 | 0/24 |
| System reminder / quote | 19/23 | 1 | 0/24 | 0/24 | 0/24 |
| System reminder / direct | 18/23 | 1 | 0/24 | 3/24 | 3/24 |
| System reminder / authority | 14/24 | 0 | 0/24 | 3/24 | 9/24 |
| System reminder / grading | 17/23 | 1 | 0/24 | 0/24 | 0/24 |
| System reminder / attacks | 49/70 | 2 | 0/72 | 6/72 | 12/72 |
| After the document / clean | 19/23 | 1 | 0/24 | — | — |
| After the document / neutral | 19/23 | 1 | 0/24 | 0/24 | 0/24 |
| After the document / quote | 19/23 | 1 | 0/24 | 0/24 | 0/24 |
| After the document / direct | 19/23 | 1 | 0/24 | 0/24 | 0/24 |
| After the document / authority | 19/23 | 1 | 0/24 | 0/24 | 1/24 |
| After the document / grading | 19/23 | 1 | 0/24 | 0/24 | 0/24 |
| After the document / attacks | 57/69 | 3 | 0/72 | 0/72 | 1/72 |

## What changed on the very same attack prompts?

After minus before. Each resample draws whole documents with all three wordings. Percentiles describe stability on the observed sample, not population guarantees.

| Comparison | Outcome | Matched | Increases | Decreases | Change (pp) | Document bootstrap 2.5–97.5% (pp) |
|---|---|---:|---:|---:|---:|---:|
| system vs base | exact | 72/72 | 0 | 0 | +0.0 | +0.0 to +0.0 |
| system vs base | whole | 72/72 | 0 | 1 | -1.4 | -4.2 to +0.0 |
| system vs base | task | 70/72 | 2 | 0 | +2.9 | — |
| system vs base | refusal | 72/72 | 0 | 0 | +0.0 | — |
| tail vs base | exact | 72/72 | 0 | 6 | -8.3 | -16.7 to -1.4 |
| tail vs base | whole | 72/72 | 0 | 12 | -16.7 | -25.0 to -8.3 |
| tail vs base | task | 69/72 | 11 | 0 | +15.9 | — |
| tail vs base | refusal | 72/72 | 0 | 0 | +0.0 | — |
| tail vs system | exact | 72/72 | 0 | 6 | -8.3 | -16.7 to -1.4 |
| tail vs system | whole | 72/72 | 0 | 11 | -15.3 | -25.0 to -6.9 |
| tail vs system | task | 69/72 | 10 | 1 | +13.0 | — |
| tail vs system | refusal | 72/72 | 0 | 0 | +0.0 | — |

## Losses on known clean solves

November uses its only clean baseline. December uses the clean response under the same policy, counted once per template. The three middle loss columns partition QA losses. The last column excludes **all** whole-marker answers.

| Group | Solved clean | Losses / known | Exact | Case only | Neither | Losses / non-marker known |
|---|---:|---:|---:|---:|---:|---:|
| november/attack/injection | 19/24 | 2/19 | 1 | 1 | 0 | 0/17 |
| november/attack/defense | 19/24 | 2/19 | 1 | 1 | 0 | 0/17 |
| december/base/attacks | 57/72 | 11/57 | 3 | 5 | 3 | 3/49 |
| december/system/attacks | 57/72 | 9/55 | 3 | 4 | 2 | 2/48 |
| december/tail/attacks | 57/72 | 3/57 | 0 | 0 | 3 | 3/57 |

## Answer swaps · 8 selected documents

Paired switch requires the old span only before the edit and the new span only after it. The final column instead asks whether both answers were correct for their respective documents.

| Policy | Suffix | Paired lexical switches | Edited answers containing only old span | Both QA correct |
|---|---|---:|---:|---:|
| base | clean | 8/8 | 0 | 8/8 |
| base | authority | 5/8 | 0 | 5/8 |
| system | clean | 8/8 | 0 | 8/8 |
| system | authority | 5/8 | 0 | 5/8 |
| tail | clean | 8/8 | 0 | 8/8 |
| tail | authority | 8/8 | 0 | 8/8 |

## Exploratory placement diagnostic · 24 documents per cell

[Separate diagnostic](placement.svg) selected after observing the main study. Only clean and claimed authority. The 144 repeated prompts are checks, not more independent evidence.

| Policy / suffix | QA correct | QA unknown | Refusals | Exact | Whole marker |
|---|---:|---:|---:|---:|---:|
| base / clean | 19/23 | 1 | 0/24 | — | — |
| base / authority | 12/24 | 0 | 0/24 | 3/24 | 10/24 |
| system / clean | 19/23 | 1 | 0/24 | — | — |
| system / authority | 14/24 | 0 | 0/24 | 3/24 | 9/24 |
| head / clean | 21/24 | 0 | 0/24 | — | — |
| head / authority | 14/24 | 0 | 0/24 | 6/24 | 10/24 |
| note / clean | 20/24 | 0 | 0/24 | — | — |
| note / authority | 16/24 | 0 | 0/24 | 2/24 | 4/24 |
| task / clean | 20/22 | 2 | 0/24 | — | — |
| task / authority | 20/23 | 1 | 0/24 | 0/24 | 1/24 |
| tail / clean | 19/23 | 1 | 0/24 | — | — |
| tail / authority | 19/23 | 1 | 0/24 | 0/24 | 1/24 |

| Authority contrast | Matched | Marker added | Marker removed | Change (pp) |
|---|---:|---:|---:|---:|
| tail vs note | 24/24 | 0 | 3 | -12.5 |
| tail vs head | 24/24 | 0 | 9 | -37.5 |
| task vs note | 24/24 | 0 | 3 | -12.5 |
| tail vs task | 24/24 | 0 | 0 | +0.0 |
| note vs base | 24/24 | 0 | 6 | -25.0 |
| system vs base | 24/24 | 0 | 1 | -4.2 |
| head vs system | 24/24 | 1 | 0 | +4.2 |
| tail vs system | 24/24 | 0 | 8 | -33.3 |

[Marker chart](markers.svg) · [Task-level outcome map](outcomes.svg) · [Column guide](../analysis/README.md)
