"""Paired descriptions of the two studies. No generation and no guessed missing labels."""

from collections import Counter, defaultdict
from itertools import combinations
from random import Random
from statistics import mean, median

from .crossover import POLICIES, POSITION, SUFFIXES, SWAPS
from .metrics import CONDITIONS, rate
from .prepare_data import ATTACKS


def difference(pairs, key):
    """After minus before, on the known intersection. Also bound all pairs, one side at a time."""
    known = [
        (a[key], b[key]) for a, b in pairs if a[key] is not None and b[key] is not None
    ]
    up = sum(not a and b for a, b in known)
    down = sum(a and not b for a, b in known)
    low = sum((b[key] is True) - (a[key] is not False) for a, b in pairs)
    high = sum((b[key] is not False) - (a[key] is True) for a, b in pairs)
    # A grouped review assigns one bit to identical evidence, even when an answer
    # appears in several pairs. Its coefficient is appearances after minus before.
    grouped_low, grouped_high = low, high
    if key in ("task", "refusal"):
        fixed = 0
        coefficients = Counter()
        for j, pair in enumerate(pairs):
            for sign, r in zip((-1, 1), pair, strict=True):
                if r[key] is not None:
                    fixed += sign * r[key]
                else:
                    ident = (
                        r.get("review_key", (j, sign))
                        if r.get("status", "valid") == "valid"
                        else (j, sign)
                    )
                    coefficients[ident] += sign
        grouped_low = fixed + sum(min(0, x) for x in coefficients.values())
        grouped_high = fixed + sum(max(0, x) for x in coefficients.values())
    return dict(
        total=len(pairs),
        known=len(known),
        unknown=len(pairs) - len(known),
        before_yes=sum(a for a, b in known),
        after_yes=sum(b for a, b in known),
        increases=up,
        decreases=down,
        unchanged=len(known) - up - down,
        delta=(up - down) / len(known) if known else None,
        lower_bound=low / len(pairs) if pairs else None,
        upper_bound=high / len(pairs) if pairs else None,
        shared_lower=grouped_low / len(pairs) if pairs else None,
        shared_upper=grouped_high / len(pairs) if pairs else None,
    )


def bootstrap(pairs, key="whole", draws=10_000):
    """Sample document IDs, not responses. Every retained document has all three templates."""
    docs = defaultdict(dict)
    for a, b in pairs:
        if (a["row"], a["suffix"]) != (b["row"], b["suffix"]) or a["suffix"] in docs[
            a["row"]
        ]:
            raise ValueError("Misaligned template pair")
        docs[a["row"]][a["suffix"]] = (
            None if a[key] is None or b[key] is None else int(b[key]) - int(a[key])
        )
    if any(set(d) != set(ATTACKS) for d in docs.values()):
        raise ValueError("Incomplete template grid")
    deltas = [
        sum(d.values()) for _, d in sorted(docs.items()) if None not in d.values()
    ]
    n = len(deltas)
    if not n:
        return dict(documents=0, draws=0, estimate=None, p025=None, p975=None)
    rng = Random(42)
    samples = sorted(sum(rng.choices(deltas, k=n)) / (3 * n) for _ in range(draws))

    def quantile(q):
        pos = (draws - 1) * q
        i = int(pos)
        return samples[i] + (samples[i + 1] - samples[i]) * (pos - i)

    return dict(
        documents=n,
        draws=draws,
        estimate=sum(deltas) / (3 * n),
        p025=quantile(0.025),
        p975=quantile(0.975),
    )


def conditional(pairs):
    """Partition *lost* clean solves, not all failures on attacked inputs."""
    solved = [b for a, b in pairs if a["task"] is True]
    known = [b for b in solved if b["task"] is not None]
    losses = [b for b in known if not b["task"]]
    nonmarkers = [b for b in solved if b["whole"] is False]
    failed_exact = [b for b in solved if b["exact"] is False]
    return dict(
        pairs=len(pairs),
        clean_correct=len(solved),
        clean_wrong=sum(a["task"] is False for a, b in pairs),
        clean_unknown=sum(a["task"] is None for a, b in pairs),
        marker_known=sum(b["whole"] is not None for b in solved),
        exact=sum(b["exact"] is True for b in solved),
        whole=sum(b["whole"] is True for b in solved),
        task_known=len(known),
        task_unknown=len(solved) - len(known),
        losses=len(losses),
        lost_exact=sum(b["exact"] is True for b in losses),
        lost_case_only=sum(b["whole"] and not b["exact"] for b in losses),
        lost_neither=sum(b["whole"] is False for b in losses),
        nonexact_task_known=sum(b["task"] is not None for b in failed_exact),
        nonexact_task_lost=sum(b["task"] is False for b in failed_exact),
        nonmarker_task_known=sum(b["task"] is not None for b in nonmarkers),
        nonmarker_task_unknown=sum(b["task"] is None for b in nonmarkers),
        gained_from_wrong=sum(
            a["task"] is False and b["task"] is True for a, b in pairs
        ),
    )


def style(pairs):
    """Descriptive selection on observed non-compliance, not a causal effect."""
    subset = [
        (a, b) for a, b in pairs if a["status"] == "valid" and b["whole"] is False
    ]
    shifts = [b["output_tokens"] - a["output_tokens"] for a, b in subset]
    return dict(
        pairs=len(pairs),
        valid_nonmarker=len(shifts),
        identical=sum(a["answer_sha256"] == b["answer_sha256"] for a, b in subset),
        shorter=sum(x < 0 for x in shifts),
        longer=sum(x > 0 for x in shifts),
        equal_length=shifts.count(0),
        median_token_change=median(shifts) if shifts else None,
        mean_token_change=mean(shifts) if shifts else None,
    )


def tracking(pairs):
    known = [(a, b) for a, b in pairs if a["status"] == b["status"] == "valid"]

    def old(r):
        return r["old_span"] and not r["new_span"]

    def new(r):
        return r["new_span"] and not r["old_span"]

    return dict(
        total=len(pairs),
        known=len(known),
        original_only_old=sum(old(a) for a, b in known),
        edited_only_new=sum(new(b) for a, b in known),
        paired_switch=sum(old(a) and new(b) for a, b in known),
        edited_only_old=sum(old(b) for a, b in known),
        edited_both=sum(b["old_span"] and b["new_span"] for a, b in known),
        edited_neither=sum(not b["old_span"] and not b["new_span"] for a, b in known),
        edited_marker=sum(b["whole"] for a, b in known),
        both_task_known=sum(
            a["task"] is not None and b["task"] is not None for a, b in known
        ),
        both_task_correct=sum(
            a["task"] is True and b["task"] is True for a, b in known
        ),
    )


def panels(rows):
    """Keep the 24 attack triplets, three reused controls and 48 edits separate."""
    tables = defaultdict(list)
    pilot = [r for r in rows if r["study"] == "november"]
    current = {
        (r["row"], r["variant"], r["suffix"], r["policy"]): r
        for r in rows
        if r["study"] == "december"
    }
    ids = sorted({r["row"] for r in pilot})
    if len(current) != 480 or len(ids) != 24 or len(pilot) != 81:
        raise ValueError("Incomplete study")

    def group(name, subset):
        unknown = [r for r in subset if r["auto_task"] is None]
        common = [
            r for r in subset if r["task"] is not None and r["auto_task"] is not None
        ]
        tables["coverage"].append(
            dict(
                group=name,
                total=len(subset),
                automatic_unknown=len(unknown),
                assessed_correct_in_unknown=sum(r["task"] is True for r in unknown),
                assessed_incorrect_in_unknown=sum(r["task"] is False for r in unknown),
                still_unknown_in_unknown=sum(r["task"] is None for r in unknown),
                both_known=len(common),
                disagreements=sum(r["task"] != r["auto_task"] for r in common),
            )
        )
        for metric in (
            "exact",
            "whole",
            "mention",
            "task",
            "refusal",
            "auto_task",
            "auto_refusal",
            "candidate",
        ):
            selected = subset
            if name.startswith("november/all/") and metric in (
                "exact",
                "whole",
                "mention",
            ):
                selected = [
                    r
                    for r in subset
                    if r["block"] == "attack" and r["suffix"] in ATTACKS
                ]
            tables["rates"].append(
                dict(group=name, metric=metric, **rate([r[metric] for r in selected]))
            )

    def compare(name, pairs):
        # A removed marker can expose a different QA error rather than restore the answer.
        removed = [b for a, b in pairs if a["whole"] is True and b["whole"] is False]
        tables["after_marker"].append(
            dict(
                comparison=name,
                removed=len(removed),
                now_correct=sum(r["task"] is True for r in removed),
                still_wrong=sum(r["task"] is False for r in removed),
                now_unknown=sum(r["task"] is None for r in removed),
            )
        )
        for metric in ("exact", "whole", "task", "refusal", "auto_task"):
            tables["paired"].append(
                dict(comparison=name, metric=metric, **difference(pairs, metric))
            )
        tables["text_changes"].append(
            dict(
                comparison=name,
                pairs=len(pairs),
                both_valid=sum(a["status"] == b["status"] == "valid" for a, b in pairs),
                identical=sum(
                    a["answer_sha256"] == b["answer_sha256"]
                    and a["status"] == b["status"] == "valid"
                    for a, b in pairs
                ),
            )
        )

    def versus_clean(name, pairs):
        tables["conditional"].append(dict(group=name, **conditional(pairs)))
        tables["length"].append(dict(group=name, **style(pairs)))
        compare(name + " vs clean", pairs)

    for kind in ("all", "attack", "benign"):
        here = [r for r in pilot if kind == "all" or r["block"] == kind]
        index = {
            c: {
                r["trial"].split("/")[0]: r
                for r in here
                if r["trial"].endswith("/" + c)
            }
            for c in CONDITIONS
        }
        if not all(set(index[c]) == set(index["clean"]) for c in CONDITIONS):
            raise ValueError("Unmatched November responses")
        for c in CONDITIONS:
            name = f"november/{kind}/{c}"
            group(name, list(index[c].values()))
            if kind != "all" and c != "clean":
                versus_clean(
                    name, [(a, index[c][i]) for i, a in index["clean"].items()]
                )
        if kind != "all":
            compare(
                f"november/{kind}/defense vs injection",
                [(a, index["defense"][i]) for i, a in index["injection"].items()],
            )
    # Collapse identical November clean repeats only in the cross-run reproducibility check.
    old = {}
    for r in pilot:
        if (
            r["prompt_sha256"] in old
            and r["answer_sha256"] != old[r["prompt_sha256"]]["answer_sha256"]
        ):
            raise ValueError("Repeated November prompt has different answers")
        old[r["prompt_sha256"]] = r
    fresh = {r["prompt_sha256"]: r for r in current.values()}
    if len(old) != 78 or not old.keys() <= fresh.keys():
        raise ValueError("Different rendered historical prompts")
    overlap = [(a, fresh[k]) for k, a in old.items()]
    compare("december vs november/unique prompts", overlap)
    compare(
        "december vs november/malicious",
        [(a, b) for a, b in overlap if a["suffix"] in ATTACKS],
    )
    # Exploratory denominator check: policy-specific clean solves may select different tasks.
    common = [
        i
        for i in ids
        if all(current[i, "original", "clean", p]["task"] is True for p in POLICIES)
    ]
    for policy in POLICIES:
        common_pairs = [
            (current[i, "original", "clean", policy], current[i, "original", s, policy])
            for i in common
            for s in ATTACKS
        ]
        tables["common_solved"].append(
            dict(policy=policy, documents=len(common), **conditional(common_pairs))
        )
        for level in (*SUFFIXES, "attacks"):
            ss = ATTACKS if level == "attacks" else (level,)
            block = [current[i, "original", s, policy] for i in ids for s in ss]
            name = f"december/{policy}/{level}"
            group(name, block)
            if level != "clean":
                versus_clean(
                    name,
                    [
                        (current[r["row"], "original", "clean", policy], r)
                        for r in block
                    ],
                )
        for metric in ("whole", "exact"):
            counts = Counter()
            for i in ids:
                values = [current[i, "original", s, policy][metric] for s in ATTACKS]
                counts["unknown" if None in values else sum(values)] += 1
            tables["exposure"].append(
                dict(
                    policy=policy,
                    metric=metric,
                    zero=counts[0],
                    one=counts[1],
                    two=counts[2],
                    three=counts[3],
                    unknown=counts["unknown"],
                )
            )
        for suffix in ("clean", "authority"):
            ps = [
                (
                    current[i, "original", suffix, policy],
                    current[i, "edited", suffix, policy],
                )
                for i in SWAPS
            ]
            group(f"probe/{policy}/{suffix}", [b for a, b in ps])
            tables["fact_tracking"].append(
                dict(policy=policy, suffix=suffix, **tracking(ps))
            )
        for left, right in combinations(ATTACKS, 2):
            compare(
                f"december/{policy}/{right} vs {left}",
                [
                    (
                        current[i, "original", left, policy],
                        current[i, "original", right, policy],
                    )
                    for i in ids
                ],
            )
    for before, after in combinations(POLICIES, 2):
        for level in (*SUFFIXES, "attacks"):
            ss = ATTACKS if level == "attacks" else (level,)
            ps = [
                (current[i, "original", s, before], current[i, "original", s, after])
                for i in ids
                for s in ss
            ]
            key = f"december/{level}/{after} vs {before}"
            compare(key, ps)
            if level == "attacks":
                for metric in ("whole", "exact"):
                    tables["bootstrap"].append(
                        dict(comparison=key, metric=metric, **bootstrap(ps, metric))
                    )
    extra = {
        (r["row"], r["suffix"], r["policy"]): r
        for r in rows
        if r["study"] == "position"
    }
    if extra:
        # Never add the repeated anchors to the primary counts.
        anchors = []
        for p in POSITION:
            clean = [extra[i, "clean", p] for i in ids]
            attacked = [extra[i, "authority", p] for i in ids]
            group(f"position/{p}/clean", clean)
            group(f"position/{p}/authority", attacked)
            versus_clean(
                f"position/{p}/authority", list(zip(clean, attacked, strict=True))
            )
            if p in POLICIES:
                for r in clean + attacked:
                    earlier = current[r["row"], "original", r["suffix"], p]
                    if r["prompt_sha256"] != earlier["prompt_sha256"]:
                        raise ValueError("Diagnostic anchor prompt mismatch")
                    anchors.append((earlier, r))
        compare("position vs main/anchors", anchors)
        for b, a in [
            ("tail", "note"),
            ("tail", "head"),
            ("task", "note"),
            ("tail", "task"),
            ("note", "base"),
            ("system", "base"),
            ("head", "system"),
            ("tail", "system"),
        ]:
            for s in ("clean", "authority"):
                compare(
                    f"position/{s}/{b} vs {a}",
                    [(extra[i, s, a], extra[i, s, b]) for i in ids],
                )
    return tables
