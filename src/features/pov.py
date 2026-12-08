"""Experimental narrative POV detector (1st vs 3rd person) from text snippets."""

from __future__ import annotations

import re

FRONT_MATTER_MARKERS = (
    "acknowledgments",
    "acknowledgements",
    "copyright",
    "all rights reserved",
    "new york times bestselling",
    "praise for",
    "table of contents",
    "dedicated to",
    "about the author",
)

FIRST_PERSON_WORDS = {"i", "i'm", "i've", "i'd", "i'll", "my", "mine", "myself", "me"}
THIRD_PERSON_WORDS = {"he", "she", "him", "her", "his", "hers", "himself", "herself", "they", "them", "their"}


def estimate_pov_from_snippet(snippet: str, min_words: int = 20) -> str:
    """
    Estimate narrative POV from a book snippet.
    Returns 'first_person', 'third_person', 'mixed_or_ambiguous', or 'unknown'.
    Filters obvious front-matter/blurb markers to reduce false positives.
    """
    text = (snippet or "").strip()
    if not text:
        return "unknown"

    lowered = text.lower()
    if any(marker in lowered for marker in FRONT_MATTER_MARKERS):
        return "unknown"

    tokens = re.findall(r"[a-z']+", lowered)
    if len(tokens) < min_words:
        return "unknown"

    p1 = sum(1 for t in tokens if t in FIRST_PERSON_WORDS)
    p3 = sum(1 for t in tokens if t in THIRD_PERSON_WORDS)

    if p1 == 0 and p3 == 0:
        return "unknown"
    if p1 >= 2 and p1 >= (p3 * 2):
        return "first_person"
    if p3 >= 2 and p3 >= (p1 * 2):
        return "third_person"
    return "mixed_or_ambiguous"
