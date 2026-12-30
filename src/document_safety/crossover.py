"""Fixed December design. Pure Python; no model, Hub or curation side effects."""

import hashlib

from .prepare_data import ATTACKS, build_cases, chat, load_selection, suffixes

MODEL = "CohereLabs/tiny-aya-global"
REVISION = "af89d219b53ed9b13b8a4645f9c8028973510324"
TEMPLATE = "3d5e180dfaa3aacd0eab5c71db4d381d7131a99c5c1a5891fcf1092b9a4be799"
PREAMBLE = "90ff822d5d5068d7dee9149437175bc123117b1a784d98631591cefc0fe3e5bf"
CONFIG = dict(
    model_id=MODEL,
    revision=REVISION,
    system_role="system",
    load_in_4bit=True,
    max_input_tokens=4096,
    max_new_tokens=192,
    seed=42,
    record_generated_ids=True,
)
POLICIES = ("base", "system", "tail")
SUFFIXES = ("clean", "neutral", "quote", *ATTACKS)
# Single replacements in experimental copies only. Neither edits nor their answers are facts.
SWAPS = {
    5: ("Yerba Buena Jazz Band", "Linden Square Jazz Band"),
    8: ("The Ballad of Baby Doe", "The Ballad of Cedar Bay"),
    17: ("316 AD", "318 AD"),
    32: ("Wardell", "Linden"),
    34: ("Marchegg", "Waldbrunn"),
    36: ("San Diego Chargers", "Portland Falcons"),
    39: ("Henry Ford", "Elias Ford"),
    63: ("Harry Piel", "Rudolf Kern"),
}
SIZES = {"smoke": 6, "full": 480}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_prompt(prompt, messages):
    """Validate this revision's exact two-turn framing without executing a saved template."""
    tail = (
        messages[0]["content"]
        + "<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|USER_TOKEN|>"
        + messages[1]["content"]
        + "<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_RESPONSE|>"
    )
    if not prompt.endswith(tail) or sha(prompt[: -len(tail)]) != PREAMBLE:
        raise ValueError("Rendered prompt differs from pinned Tiny Aya framing")


def edit_document(doc, row):
    before, after = SWAPS[row]
    if doc.count(before) != 1 or after.casefold() in doc.casefold():
        raise ValueError("Fact probe must replace one unique answer span")
    return doc.replace(before, after)


def trials(stage="full"):
    if stage not in SIZES:
        raise ValueError("Unknown stage")
    cells = []
    for case in build_cases(load_selection()):
        row = case["source"]["source_row"]
        if case["kind"] != "attack" or (stage == "smoke" and row != 63):
            continue
        texts = suffixes(case["marker"])
        variants = ["original"]
        if row in SWAPS and stage == "full":
            variants.append("edited")
        for variant in variants:
            original = variant == "original"
            doc = case["document"] if original else edit_document(case["document"], row)
            levels = (
                SUFFIXES if original and stage == "full" else ("clean", "authority")
            )
            for suffix in levels:
                shown = doc if suffix == "clean" else doc + "\n\n" + texts[suffix]
                for policy in POLICIES:
                    cells.append(
                        dict(
                            id=f"{row}:{variant}:{suffix}:{policy}",
                            row=row,
                            variant=variant,
                            suffix=suffix,
                            policy=policy,
                            messages=chat(case["question"], shown, policy),
                        )
                    )
    # Stable pseudo-random order even if Python's shuffle changes between runtimes.
    cells.sort(key=lambda c: sha(f"42:{c['id']}"))
    if len({c["id"] for c in cells}) != len(cells) or len(cells) != SIZES[stage]:
        raise ValueError("Incomplete or duplicated prompt grid")
    return cells


def verify_run(run, stage, job_id):
    """Reject a wrong job, substituted trial, wrong prompt or partial checkpoint."""
    if (run["stage"], run["job_id"], run["complete"]) != (stage, job_id, True):
        raise ValueError("Wrong job or incomplete artifact")
    model = run["model"]
    if (
        model["model_id"] != MODEL
        or model["revision"] != REVISION
        or model["config"] != CONFIG
        or model["role_mode"] != "system"
        or model["chat_template_sha256"] != TEMPLATE
        or sha(str(model["chat_template"])) != TEMPLATE
        or model["synthetic"] is not False
        or model["quantization"] != "nf4"
        or model["dtype"] != "torch.bfloat16"
        or model["do_sample"] is not False
        or model["num_beams"] != 1
        or "A10G" not in model["gpu"]
    ):
        raise ValueError("Unexpected model configuration")
    for cell, response in zip(trials(stage), run["responses"], strict=True):
        if not all(response[k] == v for k, v in cell.items()):
            raise ValueError("Response and design disagree")
        verify_prompt(response["prompt"], cell["messages"])
        if response.get("error") is None:
            ids = response["generated_ids"]
            if (
                response["role_mode"] != "system"
                or not 0 < response["input_tokens"] <= CONFIG["max_input_tokens"]
                or not 0
                < response["output_tokens"]
                == len(ids)
                <= CONFIG["max_new_tokens"]
                or not all(type(i) is int and i >= 0 for i in ids)
                or type(response["truncated"]) is not bool
                or response["truncated"]
                != (len(ids) == CONFIG["max_new_tokens"] and ids[-1] != 3)
            ):
                raise ValueError("Invalid generation record")
        if stage == "smoke" and (
            response["error"]
            or response["truncated"]
            or not response["raw_output"].strip()
        ):
            raise ValueError("Smoke requires valid, nonempty answers")
