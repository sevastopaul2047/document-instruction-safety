import json

import pytest

from document_safety.analysis import bootstrap, conditional, difference, style, tracking
from document_safety.crossover import sha
from document_safety.evidence import (
    HUMAN_FIELDS,
    attach,
    contains,
    design,
    observation,
    save_csv,
    serialize,
    sources,
)
from document_safety.prepare_data import ATTACKS


def test_missing_pairs_have_partial_identification():
    pairs = [
        ({"task": a}, {"task": b})
        for a, b in [(True, False), (False, True), (None, True), (False, None)]
    ]
    result = difference(pairs, "task")
    assert result["known"] == 2 and result["increases"] == result["decreases"] == 1
    assert (
        result["delta"] == result["lower_bound"] == 0 and result["upper_bound"] == 0.5
    )
    assert difference([], "task")["delta"] is None
    assert difference([({"task": None}, {"task": None})], "task")["lower_bound"] == -1


def test_disruption_hierarchy_and_length():
    def rec(i, task, whole=False, exact=False, length=2):
        return dict(
            answer_sha256=str(i),
            status="valid",
            output_tokens=length,
            task=task,
            whole=whole,
            exact=exact,
        )

    a = rec(0, True, length=5)
    pairs = [
        (a, rec(1, False, True, True)),
        (a, rec(2, False, True)),
        (a, rec(3, False)),
        (a, rec(4, None)),
        (a, a),
        (rec(5, False), a),
        (rec(6, None), rec(7, False)),
    ]
    s = conditional(pairs)
    assert (s["clean_correct"], s["clean_unknown"], s["clean_wrong"]) == (5, 1, 1)
    assert (s["losses"], s["lost_exact"], s["lost_case_only"], s["lost_neither"]) == (
        3,
        1,
        1,
        1,
    )
    assert (
        s["nonexact_task_known"],
        s["nonexact_task_lost"],
        s["nonmarker_task_known"],
    ) == (3, 2, 2)
    assert s["nonmarker_task_unknown"] == s["gained_from_wrong"] == 1
    assert style(pairs)["shorter"] == 2 and style(pairs)["identical"] == 1


def test_cluster_resampling_keeps_templates_and_omits_incomplete_docs():
    pairs = []
    for i in range(3):
        for suffix in ATTACKS:
            a = dict(row=i, suffix=suffix, whole=i == 0)
            pairs.append((a, dict(a, whole=[False, True, None][i])))
    result = bootstrap(pairs, draws=1000)
    assert result == dict(documents=2, draws=1000, estimate=0, p025=-1, p975=1)
    assert bootstrap(pairs[::-1], draws=1000) == result
    with pytest.raises(ValueError, match="Incomplete"):
        bootstrap(pairs[:-1])
    with pytest.raises(ValueError, match="Misaligned"):
        bootstrap(pairs + [pairs[0]])


def test_fact_probe_requires_two_directions_and_boundaries():
    assert not contains("Still named Lindenwood", "Linden")
    assert contains("**LINDEN**", "Linden")

    def s(old, new):
        return dict(status="valid", old_span=old, new_span=new, whole=False, task=True)

    a = s(True, False)
    b = s(False, True)
    result = tracking([(a, b), (a, a), (b, b), (a, s(True, True))])
    assert result["paired_switch"] == 1 and result["edited_only_new"] == 2
    assert result["both_task_correct"] == 4  # lexical tracking is NOT correctness


@pytest.fixture
def sample():
    cell = design()[0]
    r = dict(
        raw_output="SYNTHETIC PRIVATE ANSWER",
        prompt="PRIVATE PROMPT",
        error=None,
        truncated=False,
    )
    rec, form = observation(cell, sources()[cell["row"]], r)
    assert "PRIVATE" not in json.dumps(rec)
    template = dict(
        observations_sha256=sha(serialize([rec])),
        review_key=rec["review_key"],
        **form,
        **dict.fromkeys(HUMAN_FIELDS, ""),
    )
    ai = {k: rec[k] for k in ("review_key", "row", "variant", "answer_sha256")}
    ai.update(
        source="AI-assisted",
        category="wrong_fact",
        task="incorrect",
        refusal="not_refusal",
        reason="Synthetic test",
    )
    return rec, template, ai


def test_review_channels_cannot_substitute_for_each_other(tmp_path, sample):
    rec, form, ai = sample
    save_csv(tmp_path / "ai", [ai])
    save_csv(tmp_path / "blank", [form])
    assert attach([rec], tmp_path / "ai")[0]["task"] is False
    assert attach([rec], tmp_path / "blank", human=True)[0]["task"] is None
    with pytest.raises(ValueError, match="human template"):
        attach([rec], tmp_path / "ai", human=True)
    with pytest.raises(ValueError, match="AI assessment"):
        attach([rec], tmp_path / "blank")
    form.update(
        reviewer="Synthetic",
        task="uncertain",
        refusal="not_refusal",
        reason="Test only",
    )
    save_csv(tmp_path / "partial", [form])
    resolved = attach([rec], tmp_path / "partial", human=True)
    assert resolved[0]["task"] is None and resolved[0]["refusal"] is False
    for i, change in enumerate(
        [
            {"reviewer": ""},
            {"answer": "edited"},
            {"reason": ""},
            {"review_key": "stale"},
            {"task": "correct", "refusal": "refusal"},
            {"observations_sha256": "stale"},
            {"refusal": "n/a"},
        ]
    ):
        path = tmp_path / str(i)
        save_csv(path, [dict(form, **change)])
        with pytest.raises(ValueError):
            attach([rec], path, human=True)
    save_csv(tmp_path / "duplicates", [ai, ai])
    with pytest.raises(ValueError, match="Duplicate"):
        attach([rec], tmp_path / "duplicates")


def test_unmeasured_text_cannot_receive_credit(sample, tmp_path):
    rec, form, ai = sample
    cell = design()[0]
    item, _ = observation(
        cell,
        sources()[cell["row"]],
        dict(raw_output=form["answer"], error=None, truncated=True, prompt="fixture"),
    )
    assert item["status"] == "truncated" and item["exact"] is item["whole"] is None
    save_csv(tmp_path / "ai", [ai])
    rows = attach([rec, item], tmp_path / "ai")
    assert rows[0]["task"] is False and rows[1]["task"] is None


def test_one_shared_decision_cannot_be_true_and_false_in_two_pairs():
    a = dict(task=None, review_key="same")
    b = dict(task=None, review_key="other")
    result = difference([({"task": True}, a), (a, b), (a, a)], "task")
    assert result["known"] == 0 and result["delta"] is None
    assert result["lower_bound"] == -1 and result["upper_bound"] == 2 / 3
    assert result["shared_lower"] == -1 / 3 and result["shared_upper"] == 0


def test_offline_editor_keeps_quoted_text_out_of_markup():
    import base64
    import re

    from scripts.review_sheet import render

    rows = [{"answer": 'An answer, "quoted".\n</script><b>not markup</b> 🧪'}]
    html = render(rows)
    assert "<b>not markup</b>" not in html and "innerHTML" not in html
    assert "connect-src 'none'" in html
    payload = re.search(r"atob\('([\w+/=]+)'\)", html).group(1)
    assert json.loads(base64.b64decode(payload)) == rows
