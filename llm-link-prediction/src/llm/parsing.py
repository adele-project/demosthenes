"""Helpers for reading answers out of raw LLM responses."""
from __future__ import annotations

import re

# Closing tags a reasoning model may use to end its inline thinking. Gemma
# (`gemma-4-26b-a4b-it`) writes "<thought>...</thought>answer"; the </think>
# spelling is included because it is the other common convention and costs
# nothing to accept.
_THOUGHT_END_RE = re.compile(r"</(?:thought|think)\s*>", flags=re.IGNORECASE)


def strip_thought(text: str) -> str:
    """Return the answer half of a reply that carries inline reasoning.

    Splits on the LAST closing tag, so a tag echoed inside the reasoning cannot
    cut the answer short, and returns the text unchanged when there is no tag --
    which is every non-reasoning model, and Gemini, whose thoughts arrive as
    separate response parts that LLMClient._extract_text already drops.

    Callers pass the response content in before JSON extraction; the untouched
    text is still what gets stored as `raw_response`, so the reasoning is kept
    on the record rather than thrown away.
    """
    if not text:
        return text
    matches = list(_THOUGHT_END_RE.finditer(text))
    if not matches:
        return text
    return text[matches[-1].end():].strip()
