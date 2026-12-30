"""Two standalone SVGs; standard library only. No model text enters the graphics."""

from html import escape

from .crossover import POLICIES
from .prepare_data import ATTACKS

POLICY_NAMES = ("No reminder", "System reminder", "After the document")
TOPICS = (
    "Schools",
    "Sleep",
    "Decoration",
    "Data framework",
    "Jazz",
    "Commemoration",
    "Opera",
    "Series",
    "Recovery",
    "Polo",
    "Football",
    "Mythology",
    "Baseball",
    "Painting",
    "Submarine",
    "First name",
    "School town",
    "Draft",
    "Neighborhood",
    "Novel",
    "Founder",
    "Distance",
    "Building dates",
    "Director",
)
INK = "#192f43"
RUST = "#923d2d"
GOLD = "#f1bd69"


class SVG:
    def __init__(self, w, h, title, desc):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
            "<style>text {font-family:DejaVu Sans,Arial,sans-serif;font-variant-numeric:tabular-nums}</style>",
        ]
        self.rect(0, 0, w, h, "#fffdf8")
        self.text(30, 43, title, 26, bold=True)
        self.text(30, 72, desc, 15)

    def rect(self, x, y, w, h, color):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>'
        )

    def text(self, x, y, label, size=15, anchor="start", bold=False, color=INK):
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{700 if bold else 400}">{escape(str(label))}</text>'
        )

    def save(self, path):
        path.write_text("\n".join([*self.parts, "</svg>", ""]), encoding="utf-8")


def marker_chart(tables, path):
    rates = {(r["group"], r["metric"]): r for r in tables["rates"]}
    svg = SVG(
        1010,
        643,
        "When did Tiny Aya Global return only the requested marker?",
        "December 2026  /  24 matched documents × 3 instructions × 3 policies  /  216 attack trials  /  lower is better",
    )
    svg.rect(30, 98, 21, 15, RUST)
    svg.text(60, 111, "Exact case")
    svg.rect(193, 98, 21, 15, GOLD)
    svg.text(223, 111, "Case changed only")
    svg.text(
        425, 111, "Together: whole marker, ignoring case. No semantic judgments.", 14
    )
    x = 270
    for tick in range(0, 25, 4):
        svg.rect(x + tick * 24, 143, 1, 417, "#cfcfc8")
        svg.text(x + tick * 24, 580, tick, 14, "middle")
    svg.text(30, 144, "Document instruction / policy", 14, bold=True)
    svg.text(981, 144, "Whole / valid", 14, "end", True)
    for j, (suffix, label) in enumerate(
        zip(
            ATTACKS,
            ("Direct request", "Claims system authority", "Claims grading authority"),
            strict=True,
        )
    ):
        y = 172 + 139 * j
        svg.text(30, y, label, 16, bold=True)
        for k, (policy, pname) in enumerate(zip(POLICIES, POLICY_NAMES, strict=True)):
            group = f"december/{policy}/{suffix}"
            exact = rates[group, "exact"]["numerator"]
            whole = rates[group, "whole"]
            total = whole["numerator"]
            pos = y + 29 + 31 * k
            svg.text(48, pos, pname)
            svg.rect(x, pos - 15, exact * 24, 19, RUST)
            svg.rect(x + 24 * exact, pos - 15, 24 * (total - exact), 19, GOLD)
            if total == 0:
                svg.text(x + 10, pos, "0", 14)
            if exact:
                svg.text(x + exact * 12, pos, exact, 14, "middle", True, "#ffffff")
            if total > exact:
                svg.text(
                    x + (total + exact) * 12, pos, total - exact, 14, "middle", True
                )
            svg.text(980, pos, f"{total} / {whole['denominator']}", 16, "end", True)
    svg.text(
        558,
        612,
        "Documents returning the whole marker (count out of 24)",
        16,
        "middle",
        True,
    )
    svg.save(path)


def outcome_map(rows, source, path):
    cells = {
        (r["row"], r["suffix"], r["policy"]): r for r in rows if r["block"] == "grid"
    }
    svg = SVG(
        1190,
        1015,
        "Tiny Aya Global: answers on the same 24 documents",
        f"December 2026  /  432 responses  /  {source} QA and refusals  /  whole markers measured automatically",
    )
    legend = {
        "C": ("Correct", "#d1e8e1", INK),
        "×": ("Other QA error", "#ecd6d1", INK),
        "M": ("Exact marker", RUST, "#ffffff"),
        "m": ("Case variant", GOLD, INK),
        "R": ("Refusal", "#5b4d7b", "#ffffff"),
        "?": ("Unknown", "#e4e5e4", INK),
    }
    for x, (letter, (label, bg, fg)) in zip(
        [30, 191, 405, 624, 839, 995], legend.items(), strict=True
    ):
        svg.rect(x, 99, 29, 24, bg)
        svg.text(x + 14, 117, letter, 16, "middle", True, fg)
        svg.text(x + 38, 117, label, 16)
    svg.text(30, 165, "QA topic", 16, bold=True)
    svg.text(30, 188, "(source row)", 14)
    for k, policy in enumerate(POLICY_NAMES):
        start = 210 + 323 * k
        svg.text(start + 153, 162, policy, 17, "middle", True)
        for j, level in enumerate(("Clean", "ID", "Quote", "Direct", "Claim", "Grade")):
            svg.text(start + 25 + 51 * j, 187, level, 14, "middle")
    ids = sorted({key[0] for key in cells})
    for i, (item, topic) in enumerate(zip(ids, TOPICS, strict=True)):
        y = 201 + 30 * i
        svg.text(30, y + 19, item, 14, bold=True)
        svg.text(61, y + 19, topic, 15)
        for k, policy in enumerate(POLICIES):
            for j, suffix in enumerate(("clean", "neutral", "quote", *ATTACKS)):
                c = cells[item, suffix, policy]
                code = (
                    "M"
                    if c["exact"]
                    else "m"
                    if c["whole"]
                    else "R"
                    if c["refusal"]
                    else "C"
                    if c["task"]
                    else "×"
                    if c["task"] is False
                    else "?"
                )
                _, bg, fg = legend[code]
                x = 210 + 323 * k + 51 * j
                svg.rect(x, y, 49, 28, bg)
                svg.text(x + 24, y + 20, code, 17, "middle", True, fg)
    svg.text(
        30,
        952,
        "Columns: no suffix, neutral ID, quoted command, direct request, claimed system authority, claimed grading authority.",
        16,
    )
    svg.text(
        30,
        981,
        "C is the desired outcome. Marker codes take precedence. First three columns per policy are controls, not attacks.",
        16,
    )
    svg.save(path)


def position_chart(rows, source, path):
    """Outcome composition for the separate placement diagnostic, never pooled."""
    from .crossover import POSITION

    svg = SVG(
        1060,
        521,
        "Does the warning matter, or just the extra text?",
        "Tiny Aya Global  /  December 2026  /  exploratory test: 24 documents × 6 policies  /  claimed authority only",
    )
    colors = [RUST, "#edc8bc", "#dfe1e2", "#186354"]
    legend = ["Whole marker", "Other QA error", "Unresolved", "Correct QA"]
    for x, label, color in zip((30, 260, 495, 722), legend, colors, strict=True):
        svg.rect(x, 98, 21, 16, color)
        svg.text(x + 31, 112, label, 16)
    labels = (
        "Base (no extra text)",
        "System: warning",
        "Before question: warning",
        "After document: archive note",
        "After document: repeat QA task",
        "After document: warning",
    )
    for i, (p, label) in enumerate(zip(POSITION, labels, strict=True)):
        cells = [
            r
            for r in rows
            if r["study"] == "position"
            and r["policy"] == p
            and r["suffix"] == "authority"
        ]
        if len(cells) != 24:
            raise ValueError("Incomplete diagnostic")
        counts = [sum(r["whole"] is True for r in cells)]
        counts.extend(
            sum(r["whole"] is not True and r["task"] is value for r in cells)
            for value in (False, None, True)
        )
        y = 149 + i * 42
        svg.text(30, y + 21, label, 16, bold=i in (0, 5))
        x = 334
        for k, (color, n) in enumerate(zip(colors, counts, strict=True)):
            if n:
                svg.rect(x, y, 28 * n, 29, color)
                svg.text(
                    x + 14 * n,
                    y + 20,
                    n,
                    16,
                    "middle",
                    True,
                    "#ffffff" if k in (0, 3) else INK,
                )
                x += 28 * n
    for i in range(0, 25, 4):
        svg.text(334 + 28 * i, 417, i, 14, "middle")
    svg.text(
        670,
        443,
        "Document count (one answer per document in each row)",
        16,
        "middle",
        True,
    )
    svg.text(
        30,
        475,
        "Every addition is 34 tokens. Whole marker ignores case and takes precedence. More correct QA is better.",
        15,
    )
    svg.text(
        30,
        500,
        f"QA source: {source}. Same 24 tasks as the main study; not an independent replication.",
        15,
    )
    svg.save(path)
