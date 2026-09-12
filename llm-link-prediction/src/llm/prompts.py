from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace


# Bumped whenever the prompt wording or the component input format changes in a
# way that makes new predictions incomparable to old ones. Written onto every
# prediction record by all three run scripts, and part of F2's identity fields,
# so a v2 run can never be appended to a v1 file.
#
# v2-2026-09-01 (legal experts' revision, `prompt link_FL_revised.docx`):
#   - "direct" link -> "immediate (with no intermediate steps)" link throughout,
#     because "direct" had been carrying two different meanings;
#   - new SUPPORT FROM FAILURE and INHIBIT definitions;
#   - one shared definition block and one shared component format across F1/F2/F3,
#     so the three formulations are given exactly the same information: no scheme
#     (S), no positional metadata, no judgment name, no dataset component ids;
#   - `component: premise/conclusion` and `premise type: factual/legal/factual+legal/null`
#     instead of `type: prem/conc` and `claim type: Legal/Factual/Mixed`;
#   - F2 candidate targets are numbered 1..n like F3's components already were;
#   - the compact F2 prompt is gone -- every model gets the same prompt.
PROMPT_VERSION = "v2-2026-09-01"


# Dataset tag_type / T codes -> the vocabulary the legal experts asked for.
TAG_TYPE_LABELS = {"prem": "premise", "conc": "conclusion"}

T_LABELS = {
    "L": "legal",
    "F": "factual",
    "L|F": "factual+legal",
    "F|L": "factual+legal",
}

# What `premise type:` shows for a component that has no T. In practice that is
# exactly the conclusions: T is non-null only on `prem` rows in
# data/raw/components_df.csv, so no tag_type special-casing is needed here.
NO_T_LABEL = "null"


# The four argumentative functions, verbatim from the experts' revision. Shared
# by all three formulations -- F3 gets the same text with SOURCE/TARGET rewritten
# as the component numbers i/j, which is the only difference allowed between the
# three definition blocks.
LINK_DEFINITIONS = [
    # "SOURCE " was an explicit tracked deletion in the .docx (w:id=29), but every
    # other bullet kept its SOURCE -- flagged as a likely slip and confirmed with
    # the team on 2026-09-01, so it's restored here for consistency.
    "- SUPPORT: SOURCE provides positive backing or evidence for TARGET, either as a",
    "  premise backing another premise, or as a premise backing a conclusion.",
    "- SUPPORT FROM FAILURE: SOURCE states that an argument attacking TARGET has failed.",
    "  By defeating the attacker, SOURCE structurally backs TARGET, even without",
    "  providing positive evidence and/or direct support.",
    "- ATTACK (rebuttal relation): SOURCE contradicts or defeats TARGET, denying its",
    "  truth or validity.",
    "- INHIBIT (undercutting relation): SOURCE denies the applicability of TARGET (e.g.,",
    "  a valid legal norm/principle, argument) to the case at hand. Unlike an ATTACK",
    "  (rebuttal) that contradicts a claim, INHIBIT demonstrates why a valid legal",
    "  argument, norm, principle or case-law is irrelevant to the current situation,",
    "  e.g., since the conditions for its application are not satisfied.",
]

CHAIN_LINK_DEFINITIONS = [
    "- SUPPORT: i provides positive backing or evidence for j, either as a premise",
    "  backing another premise, or as a premise backing a conclusion.",
    "- SUPPORT FROM FAILURE: i states that an argument attacking j has failed. By",
    "  defeating the attacker, i structurally backs j, even without providing positive",
    "  evidence and/or direct support.",
    "- ATTACK (rebuttal relation): i contradicts or defeats j, denying its truth or",
    "  validity.",
    "- INHIBIT (undercutting relation): i denies the applicability of j (e.g., a valid",
    "  legal norm/principle, argument) to the case at hand. Unlike an ATTACK (rebuttal)",
    "  that contradicts a claim, INHIBIT demonstrates why a valid legal argument, norm,",
    "  principle or case-law is irrelevant to the current situation, e.g., since the",
    "  conditions for its application are not satisfied.",
]


def component_lines(tag_type: str, T: str | None, text: str, *, indent: str = "") -> list[str]:
    """The three lines every component is shown as, in every formulation:

        component: premise
        premise type: factual
        text: "..."

    Deliberately carries nothing else. The dataset component id, the scheme (S),
    the positional gap and the judgment name were all removed in v2 so that F1,
    F2 and F3 see identical information about a component -- and so that ids,
    whose prefixes and bis/ter suffixes leak chain structure, cannot be read as
    evidence about the links the model is asked to infer.
    """
    return [
        f"{indent}component: {_tag_type_label(tag_type)}",
        f"{indent}premise type: {_t_label(T)}",
        f'{indent}text: "{text}"',
    ]


PAIRWISE_BINARY_SYSTEM = (
    "You are an expert analyst of legal argumentation in EU Court of Justice "
    "decisions on Fiscal State Aid law. Decide whether one argumentative "
    "component has an immediate (with no intermediate steps) argumentative link "
    "to another component."
)

CANDIDATE_SELECTION_SYSTEM = (
    "You are an expert analyst of legal argumentation in EU Court of Justice "
    "decisions on Fiscal State Aid law. Given one SOURCE argumentative component "
    "and a short list of candidate TARGET components from the same argument "
    "chain, score only immediate (with no intermediate steps) annotated "
    "argumentative links from SOURCE."
)

CHAIN_RECONSTRUCTION_SYSTEM = (
    "You are an expert analyst of legal argumentation in EU Court of Justice "
    "decisions on Fiscal State Aid law. Given every argumentative component in "
    "one argument chain, in document order, identify every immediate (with no "
    "intermediate steps) argumentative link between components in that chain and "
    "report it using the components' numbers."
)


# Fixed F2 examples below are verbatim training-split components with gold labels.
# Keep them provenance-safe: no synthetic ids, paraphrased texts, or generated
# explanations of anything the annotation does not actually say.
#
# Each example deliberately pairs the gold link with two contrasting negatives,
# and the `Explanation:` block names which is which (added 2026-09-01 at the
# experts' request, who noted the contrast was there but unexplained):
#   - a transitive/downstream candidate (Example 1, target 2), i.e. reachable from
#     the source but only through an intermediate step;
#   - an opposite-direction candidate (Example 2, target 2), where the gold edge
#     runs target -> source rather than source -> target;
#   - and, in both examples, one candidate with no annotated relation to the
#     source at all.
# Targets keep their real document order (the live prompt lists candidates by
# ascending positional gap), so the positive is target 3 in Example 2 rather than
# always target 1.
CANDIDATE_SELECTION_FEW_SHOT_EXAMPLES = """
Example 1
SOURCE:
component: premise
premise type: legal
text: "Also, it is clear from consistent case-law that Articles 4 CS and 67 CS concern two distinct areas, the first abolishing and prohibiting certain actions by Member States in the field which the ECSC Treaty places under Community jurisdiction, the second intended to prevent the distortion of competition which exercise of the residual powers of the Member States inevitably entails (see Banks, paragraph 88, and the case-law cited there)."

CANDIDATE TARGETS:
TARGET id: 1
component: premise
premise type: legal
text: "The Court deduces from this that Article 67 CS covers general measures which Member States may adopt in the context of their economic and social policy and measures taken by Member States which apply to industries other than coal and steel but which are capable of having significant repercussions on the conditions of competition in those industries (see Banks, paragraph 88)."

TARGET id: 2
component: premise
premise type: legal
text: "In the light of the foregoing, it must consequently be held that Article 4(c) CS applies to State aid paid to coal and steel undertakings under a State aid scheme that is not specific to the coal and steel sector."

TARGET id: 3
component: premise
premise type: factual
text: "In the present case, it is not contested that Salzgitter is an undertaking that falls within the scope of the ECSC Treaty and that the aid covered by the contested decision does not constitute protective measures falling within the scope of the first indent of Article 67(2) CS."

Correct JSON:
{"confidence_by_target": {"1": 0.90, "2": 0.10, "3": 0.10}}
Explanation:
1 is immediately linked to the source
2 is reached from the source only through intermediate steps, so the link is transitive and not immediate
3 has no relation with the source

Example 2
SOURCE:
component: premise
premise type: factual
text: "The General Court committed no error in law in ruling that the requirement to make a profit and the capping of tax at 15% of profits do not confer selective advantages."

CANDIDATE TARGETS:
TARGET id: 1
component: premise
premise type: legal
text: "Consequently, a measure by which the public authorities grant certain undertakings favourable tax treatment which, although not involving the transfer of State resources, places the recipients in a more favourable financial position than other taxpayers amounts to State aid within the meaning of Article 87(1) EC (see Case C-387/92 Banco Exterior de España [1994] ECR I-877, paragraph 14, and Paint Graphos and Others, paragraph 46 and the case-law cited)."

TARGET id: 2
component: premise
premise type: factual
text: "The advantages alleged by the Commission resulting from measures applicable without distinction to all economic operators, namely the requirement to make a profit, which would benefit unprofitable operators, and those resulting from the capping of tax, which would benefit very profitable operators, do not mean that the tax regime under consideration can be regarded as entailing selective effects."

TARGET id: 3
component: conclusion
premise type: null
text: "It follows from the foregoing that the complaints against the General Court’s conclusion that the Commission did not succeed in demonstrating that the first two elements identified in the contested decision, namely the requirement to make a profit and the capping of tax at 15% of profits, confer selective advantages must be rejected."

Correct JSON:
{"confidence_by_target": {"1": 0.10, "2": 0.10, "3": 0.90}}
Explanation:
1 has no relation with the source
2 is linked to the source, but the relation is in the opposite direction (the source is supported by 2)
3 is immediately linked to the source
""".strip()


_INSTRUCTIONS = [
    "Decide whether SOURCE has an immediate argumentative link to TARGET.",
    "",
    "A link exists when SOURCE has one of the argumentative functions listed below with",
    "respect to TARGET.",
    "Most candidate pairs are NOT linked, even when they share a topic or appear close",
    "together in the same argument chain.",
    "Only use label=1 if SOURCE and TARGET are immediately connected (without",
    "intermediate steps) through these relationships:",
    *LINK_DEFINITIONS,
    "Use label=0 if SOURCE and TARGET merely share a topic, appear near each other, or",
    "lack one of the relationships above.",
    "",
    "Return only valid JSON with this exact shape, with nothing else before or after it:",
    '{"label": 0 or 1, "confidence": number between 0 and 1}',
]


def _pair_block(
    src_tag_type: str,
    src_T: str | None,
    src_text: str,
    tgt_tag_type: str,
    tgt_T: str | None,
    tgt_text: str,
) -> list[str]:
    """SOURCE:/TARGET: lines shared by the zero-shot query, the few-shot query,
    and every few-shot demo block."""
    return [
        "SOURCE:",
        *component_lines(src_tag_type, src_T, src_text),
        "",
        "TARGET:",
        *component_lines(tgt_tag_type, tgt_T, tgt_text),
    ]


def build_pairwise_binary_zero_shot_prompt(row) -> str:
    """Build a zero-shot binary pairwise link prediction prompt."""
    lines = list(_INSTRUCTIONS)
    lines.append("")
    lines += _pair_block(
        row.src_tag_type,
        row.src_T,
        row.src_text,
        row.tgt_tag_type,
        row.tgt_T,
        row.tgt_text,
    )
    return "\n".join(lines)


def load_demonstrations(path: str = "data/fewshot_demos.json") -> list[dict]:
    """Load the curated static few-shot demo snapshot (see scripts/mine_fewshot_demos.py).

    Every field needed to render a demo is already in the snapshot, so this
    never re-queries the candidate parquets at prompt-build time.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    demos = data["demos"]
    n_pos = sum(int(d["label"]) for d in demos)
    n_neg = len(demos) - n_pos
    if n_pos < 1 or n_neg < 1:
        raise ValueError(f"{path} must contain at least one label=1 and one label=0 demo")
    return demos


def _format_demo(demo: dict, index: int) -> list[str]:
    lines = [f"--- Example {index} ---"]
    lines += _pair_block(
        demo["src_tag_type"],
        demo.get("src_T"),
        demo["src_text"],
        demo["tgt_tag_type"],
        demo.get("tgt_T"),
        demo["tgt_text"],
    )
    # confidence is a fixed placeholder, not a real model score -- it only
    # teaches the JSON answer shape, since confidence doesn't correlate with
    # correctness for this task (see false-positive analysis).
    lines += ["", "ANSWER:", json.dumps({"label": int(demo["label"]), "confidence": 0.9})]
    return lines


def build_pairwise_binary_few_shot_prompt(row, demos: list[dict]) -> str:
    """Build a few-shot binary pairwise link prediction prompt.

    Prepends k worked examples (including hard negatives: topically similar,
    nearby pairs that are NOT linked) before the query pair, using the same
    instructions and JSON answer contract as the zero-shot prompt.
    """
    lines = list(_INSTRUCTIONS)
    lines += ["", "Here are example decisions on pairs from other State Aid judgments:"]
    for i, demo in enumerate(demos, start=1):
        lines.append("")
        lines += _format_demo(demo, i)

    lines += ["", "--- Now decide this new pair ---"]
    lines += _pair_block(
        row.src_tag_type,
        row.src_T,
        row.src_text,
        row.tgt_tag_type,
        row.tgt_T,
        row.tgt_text,
    )
    return "\n".join(lines)


def _candidate_target_lines(candidates) -> list[str]:
    """`TARGET id: 1/2/3 ...` blocks for a source's candidate list.

    The number is the candidate's 1-based position in the list as passed, which
    is what the model is asked to answer with; scripts/run_llm_candidate_selection.py
    keeps the position -> tgt_id mapping and stores it on every prediction record
    as tgt_index. Real dataset ids are never shown, for the same reason F3 hides
    them: their prefixes and bis/ter suffixes leak chain structure.

    `candidates` is an iterable of (tgt_tag_type, tgt_T, tgt_text) triples.
    """
    lines: list[str] = []
    for index, (tag_type, T, text) in enumerate(candidates, start=1):
        if index > 1:
            lines.append("")
        lines.append(f"TARGET id: {index}")
        lines += component_lines(tag_type, T, text)
    return lines


def _format_candidate_demo(demo: dict, index: int) -> list[str]:
    lines = [
        f"--- Example {index} ---",
        "SOURCE:",
        *component_lines(demo["src_tag_type"], demo.get("src_T"), demo["src_text"]),
        "",
        "CANDIDATE TARGETS:",
        *_candidate_target_lines(
            (cand["tgt_tag_type"], cand.get("tgt_T"), cand["tgt_text"])
            for cand in demo["candidates"]
        ),
    ]
    # Keyed by the 1..n position shown in the prompt, matching what the live
    # query asks for -- selectors._build_candidate_demo builds the map that way.
    lines += ["", "ANSWER:", json.dumps({"confidence_by_target": demo["confidence_by_target"]})]
    return lines


_CANDIDATE_SELECTION_INSTRUCTIONS = [
    "Score which candidate TARGET components have an immediate annotated argumentative",
    "link from SOURCE.",
    "",
    "An immediate link means SOURCE stands in one of these relationships to TARGET:",
    *LINK_DEFINITIONS,
    "",
    "Only score immediate links as positive.",
    "Do not infer implicit, transitive, downstream, or multi-step links.",
    "If SOURCE supports TARGET only through another intermediate argument, score TARGET low.",
    "Prioritize recall: include every target that plausibly has an immediate argumentative link.",
    "If a target may be immediately linked but you are unsure, give it a lower confidence",
    "instead of omitting it.",
    "Do not include targets that are merely topically related or connected only through",
    "intermediate steps.",
    "",
    "Return only valid JSON with this exact shape, with one entry per candidate target,",
    "keyed by its TARGET id number as a string (e.g. \"1\"), not the literal word \"target_id\":",
    '{"confidence_by_target": {"1": number between 0 and 1, "2": number between 0 and 1}}',
    "",
    "Score every candidate target:",
    "- 0.80-1.00: clear immediate link",
    "- 0.50-0.79: plausible immediate link",
    "- 0.20-0.49: weak or uncertain link",
    "- 0.00-0.19: no immediate link",
    "",
]


def build_candidate_selection_prompt(
    source_row,
    candidate_rows,
    *,
    few_shot: bool = False,
    demos: list[dict] | None = None,
) -> str:
    """Build a prompt that scores candidate targets for one source.

    When few_shot and demos are both given, renders k dynamically selected
    source-with-candidates demos (see src/retrieval/selectors.py) instead of
    the static CANDIDATE_SELECTION_FEW_SHOT_EXAMPLES block.
    """
    task_lines = list(_CANDIDATE_SELECTION_INSTRUCTIONS)

    if few_shot:
        if demos is not None:
            demo_lines: list[str] = []
            for i, demo in enumerate(demos, start=1):
                if i > 1:
                    demo_lines.append("")
                demo_lines += _format_candidate_demo(demo, i)
            task_lines += [
                "Here are example decisions from other State Aid judgments:",
                "",
                *demo_lines,
                "",
                "Now score the real case:",
                "",
            ]
        else:
            task_lines += [
                "Use these examples as guidance:",
                "",
                CANDIDATE_SELECTION_FEW_SHOT_EXAMPLES,
                "",
                "Now score the real case:",
                "",
            ]

    task_lines += [
        "SOURCE:",
        *component_lines(source_row.src_tag_type, source_row.src_T, source_row.src_text),
        "",
        "CANDIDATE TARGETS:",
        *_candidate_target_lines(
            (row.tgt_tag_type, row.tgt_T, row.tgt_text) for row in candidate_rows
        ),
    ]
    return "\n".join(task_lines)


def build_candidate_selection_zero_shot_prompt(source_row, candidate_rows) -> str:
    """Build a zero-shot prompt that scores candidate targets for one source."""
    return build_candidate_selection_prompt(source_row, candidate_rows, few_shot=False)


def build_candidate_selection_few_shot_prompt(source_row, candidate_rows) -> str:
    """Build a few-shot prompt that scores candidate targets for one source."""
    return build_candidate_selection_prompt(source_row, candidate_rows, few_shot=True)


def build_candidate_selection_dynamic_few_shot_prompt(source_row, candidate_rows, demos: list[dict]) -> str:
    """Build a few-shot prompt using k dynamically selected demos (e.g. from
    src.retrieval.selectors.KNNSelector) instead of the static example block."""
    return build_candidate_selection_prompt(source_row, candidate_rows, few_shot=True, demos=demos)


def _normalize_T(T: str | None) -> str | None:
    if T is None:
        return None
    if isinstance(T, float) and math.isnan(T):
        return None

    value = str(T).strip()
    if not value or value.lower() in {"nan", "none", "null"}:
        return None
    if set(part.strip() for part in value.split("|")) == {"L", "F"}:
        return "L|F"
    return value


def _t_label(T: str | None) -> str:
    """`premise type:` value: factual / legal / factual+legal, or the literal
    "null" for a component with no T (in practice, every conclusion)."""
    value = _normalize_T(T)
    if not value:
        return NO_T_LABEL
    return T_LABELS.get(value, value)


def _tag_type_label(tag_type: str | None) -> str:
    value = "" if tag_type is None else str(tag_type).strip()
    return TAG_TYPE_LABELS.get(value, value)


_CHAIN_INSTRUCTIONS = [
    "Identify every immediate argumentative link between components in this argument chain.",
    "",
    "An immediate (with no intermediate steps) link from component i to component j means",
    "component i has one of these relationships with component j:",
    *CHAIN_LINK_DEFINITIONS,
    "",
    "Only include immediate links. Do not infer implicit, transitive, or downstream links:",
    "if i links to j and j links to k, do not also report i linking to k unless i",
    "independently and immediately links to k.",
    "",
    "A component may have zero, one, or multiple immediate outgoing links, and may receive",
    "immediate links from more than one other component. List every immediate link",
    "separately -- do not limit yourself to one link per component in either direction.",
    "",
    "Prioritize recall: include every immediate link that is plausible, even if you are not",
    "fully certain. It is better to include a plausible immediate link than to leave it out.",
    "Do not include a link merely because two components are nearby or share a topic, or",
    "because of a multi-step or transitive relationship covered by the rule above.",
    "",
    "Each component below is identified by the number shown before it. Answer using ONLY",
    "those numbers.",
    "",
    "Return only valid JSON with this exact shape, with nothing else before or after it:",
    '{"links": [[source_number, target_number], ...]}',
    "Each entry [i, j] means component i has an immediate link to component j.",
    'If this chain has no immediate links at all, return {"links": []}.',
]


def _chain_block(chain_rows) -> list[str]:
    """Numbered COMPONENTS listing shared by the live query and few-shot demos.

    Components are shown with a contiguous 1..n number assigned here in document
    order, never with their dataset comp_id ("A1bis", "A1ter", ...): those ids
    carry accidental structure (a shared "A" prefix, bis/ter suffixes suggesting
    subordination or insertion) that the model can read as evidence about the
    link structure it is supposed to infer. The number -> comp_id mapping is kept
    by the caller (scripts/run_llm_chain.py) and stored on every prediction
    record as src_index/tgt_index.

    chain_rows: iterable of objects with .comp_id, .tag_type, .T, .text, in
    document order (either components_df.itertuples() rows, or
    SimpleNamespace(**component_dict) built from a demo snapshot).
    """
    lines = [
        "COMPONENTS (in document order; each is identified by the number shown "
        "before it):"
    ]
    for index, row in enumerate(chain_rows, start=1):
        block = component_lines(row.tag_type, getattr(row, "T", None), row.text, indent="   ")
        # The number replaces the first line's indent, so the block reads
        # "1. component: premise" / "   premise type: ..." / "   text: ...".
        lines.append(f"{index}. {block[0].lstrip()}")
        lines += block[1:]
    return lines


def build_chain_reconstruction_zero_shot_prompt(chain_rows) -> str:
    """Build a zero-shot prompt asking the model to reconstruct every immediate
    link in one full argument chain, answering with local integer indices."""
    lines = list(_CHAIN_INSTRUCTIONS)
    lines.append("")
    lines += _chain_block(chain_rows)
    return "\n".join(lines)


def load_chain_demonstrations(path: str = "data/fewshot_chain_demos.json") -> list[dict]:
    """Load the curated static full-chain few-shot demo snapshot (see
    scripts/mine_fewshot_chain_demos.py).

    Unlike load_demonstrations (F1's pair-level demos), no positive/negative
    balance check is needed here -- a single chain demo already contains both
    linked and unlinked pairs by construction.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    demos = data["demos"]
    for demo in demos:
        if len(demo.get("components", [])) < 2 or len(demo.get("links", [])) < 1:
            raise ValueError(f"{path}: every demo must have >=2 components and >=1 link")
    return demos


def _format_chain_demo(demo: dict, index: int) -> list[str]:
    lines = [f"--- Example {index} ---"]
    demo_rows = [SimpleNamespace(**component) for component in demo["components"]]
    lines += _chain_block(demo_rows)
    lines += ["", "ANSWER:", json.dumps({"links": [list(pair) for pair in demo["links"]]})]
    return lines


def build_chain_reconstruction_few_shot_prompt(chain_rows, demos: list[dict]) -> str:
    """Build a few-shot prompt: k worked full-chain examples (complete link
    lists, including multi-link fan-out/fan-in) before the query chain."""
    lines = list(_CHAIN_INSTRUCTIONS)
    lines += ["", "Here are example chains with their correct immediate links:"]
    for i, demo in enumerate(demos, start=1):
        lines.append("")
        lines += _format_chain_demo(demo, i)

    lines += ["", "--- Now decide this new chain ---"]
    lines += _chain_block(chain_rows)
    return "\n".join(lines)
