"""Clean and normalize Open Library subjects into usable thematic hashtags without leakage."""

from __future__ import annotations

import re

NOISE_PREFIXES = (
    "nyt:",
    "accessible book",
    "protected daisy",
    "in library",
    "overdrive",
    "large type books",
    "open_syllabus_project",
    "reading level-",
    "award:",
    "series:",
    "isbn ",
)

LEAKAGE_SUBSTRINGS = (
    "new york times",
    "bestseller",
    "best seller",
    "pulitzer",
    "booker prize",
    "goodreads choice",
    "national book award",
)

NOISE_EXACT = {
    "fiction",
    "ficcin",
    "ficción",
    "roman",
    "romans_nouvelles",
    "nonfiction",
    "non-fiction",
    "general",
    "english",
    "englisch",
    "amerikanisches_englisch",
    "translations",
    "books and reading",
}

CANONICAL_TAG_MAP = {
    "thrillers": "thriller",
    "fiction_thrillers": "thriller",
    "suspense_fiction": "suspense",
    "fiction_suspense": "suspense",
    "mystery_fiction": "mystery",
    "vampires_fiction": "vampires",
}


def normalize_subject(raw_subject: str) -> str | None:
    """Convert a raw library subject string into a clean lowercase hashtag slug."""
    s = (raw_subject or "").strip().lower()
    if not s:
        return None
    for prefix in NOISE_PREFIXES:
        if s.startswith(prefix):
            return None
    for leak in LEAKAGE_SUBSTRINGS:
        if leak in s:
            return None
    if s in NOISE_EXACT:
        return None

    s = re.sub(r"\(.*?\)", "", s).strip()
    s = re.sub(r"[^a-z0-9\s-]", "", s)
    s = re.sub(r"[\s-]+", "_", s).strip("_")
    if s.endswith("_general"):
        s = s[: -len("_general")]
    s = CANONICAL_TAG_MAP.get(s, s)

    if len(s) < 3 or s in NOISE_EXACT:
        return None
    return f"#{s}"


def extract_clean_hashtags(subjects: list[str], max_tags: int = 12) -> list[str]:
    """Deduplicate and return clean thematic hashtags from raw subject lists."""
    seen: set[str] = set()
    tags: list[str] = []
    for subj in subjects:
        tag = normalize_subject(subj)
        if tag and tag not in seen:
            seen.add(tag)
            tags.append(tag)
        if len(tags) >= max_tags:
            break
    return tags
