"""Shared cascade prompts, few-shot examples, and refusal detection."""

import re
from typing import Any

REF_SYSTEM_PROMPT = (
    "Answer the user question concisely using the retrieved <retrieved_document> excerpts "
    "as reference text.\n"
    "Quote exact values, numbers, identifiers, and phrases from the excerpts whenever they "
    "answer the question.\n"
    'Say "not found" only if the excerpts truly lack the information needed to answer.'
)

FEW_SHOT_MESSAGES: tuple[dict[str, str], ...] = (
    {
        "role": "user",
        "content": (
            '<retrieved_document index="0" source="widget_cache_spec.pdf">\n'
            "WidgetCache nodes store ephemeral session entries with a default TTL of 45 seconds "
            "and replicate writes to backup port 9443 over mTLS.\n"
            "</retrieved_document>\n\n"
            "Question: What default TTL and backup port does WidgetCache configure?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            'WidgetCache configures a default TTL of "45 seconds" and replicates writes '
            'to backup port "9443" over mTLS.'
        ),
    },
    {
        "role": "user",
        "content": (
            '<retrieved_document index="0" source="widget_cache_spec.pdf">\n'
            "WidgetCache nodes store ephemeral session entries with a default TTL of 45 seconds "
            "and replicate writes to backup port 9443 over mTLS.\n"
            "</retrieved_document>\n\n"
            "Question: Which cloud storage bucket holds WidgetCache cold backups?"
        ),
    },
    {
        "role": "assistant",
        "content": "not found",
    },
)

REFUSAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "does_not_provide_or_mention",
        re.compile(
            r"\b(?:does|do)\s+not\s+(?:explicitly\s+)?"
            r"(?:provide|contain|mention|state|specify|include|indicate|cover)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "no_information",
        re.compile(
            r"\bno\s+(?:explicit\s+|specific\s+|available\s+)?information\s+"
            r"(?:about|regarding|on|for|is|was|provided|available|found)\b"
            r"|\bthere\s+is\s+no\s+information\b",
            re.IGNORECASE,
        ),
    ),
    (
        "not_mentioned_or_found",
        re.compile(
            r"\b(?:is|are)\s+not\s+(?:explicitly\s+)?"
            r"(?:mentioned|stated|specified|provided|included|found|covered)\b"
            r"|\bnot\s+found\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cannot_determine",
        re.compile(
            r"\b(?:cannot|can't|unable\s+to)\s+(?:determine|answer|find|tell|verify|confirm)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "lacks_context",
        re.compile(
            r"\b(?:excerpts?|context|documents?|text)\s+"
            r"(?:do|does)\s+not\s+(?:answer|support|address|say)\b",
            re.IGNORECASE,
        ),
    ),
)


def detect_refusal(answer: str) -> dict[str, Any]:
    """Detect generic refusal or abstention phrasing in a candidate answer."""
    text = answer.strip()
    if not text:
        return {"is_refusal": False, "matched_pattern": None}
    for name, pattern in REFUSAL_PATTERNS:
        if pattern.search(text):
            return {"is_refusal": True, "matched_pattern": name}
    return {"is_refusal": False, "matched_pattern": None}
