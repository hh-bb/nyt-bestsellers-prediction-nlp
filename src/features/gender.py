"""Author gender resolution combining verified Wikidata claims with transparent name heuristic fallback."""

from __future__ import annotations

import re

try:
    import gender_guesser.detector as gd
    _DETECTOR = gd.Detector(case_sensitive=False)
except ImportError:  # pragma: no cover
    _DETECTOR = None


def extract_first_name(author_name: str) -> str:
    """Extract usable given name; return empty string for initials (e.g. 'J.K. Rowling')."""
    name = (author_name or "").strip()
    if not name:
        return ""
    # Handle co-authors by taking the primary/first author listed
    name = re.split(r"\s+(?:and|&)\s+|,", name, maxsplit=1)[0].strip()
    first = name.split()[0].strip(".")
    if len(first) <= 1 or "." in first:
        return ""
    return re.sub(r"[^a-zA-Z-]", "", first)


def resolve_author_gender(author_name: str, wikidata_gender: str) -> tuple[str, str]:
    """Return (author_gender, author_gender_source) without hiding heuristic inferences."""
    if wikidata_gender and wikidata_gender != "unknown":
        return wikidata_gender, "wikidata"

    first_name = extract_first_name(author_name)
    if not first_name or _DETECTOR is None:
        return "unknown", "unknown"

    guess = _DETECTOR.get_gender(first_name)
    if guess in ("male", "mostly_male"):
        return "male", "name_heuristic"
    if guess in ("female", "mostly_female"):
        return "female", "name_heuristic"
    return "unknown", "unknown"
