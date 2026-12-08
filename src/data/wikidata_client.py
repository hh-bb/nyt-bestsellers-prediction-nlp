"""Wikidata enrichment client prioritizing writer occupations (P106) with 429 retry."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import requests

WIKIDATA_API_URL = "https://www.wikidata.org/w/api.php"

GENDER_QID_MAP = {
    "Q6581097": "male",
    "Q6581072": "female",
    "Q1097630": "intersex",
    "Q1052281": "transgender_female",
    "Q2449503": "transgender_male",
    "Q48270": "non_binary",
}

WRITER_OCCUPATION_QIDS = {
    "Q36180",
    "Q6625963",
    "Q482980",
    "Q49757",
    "Q1930187",
    "Q28389",
    "Q11774202",
}


def _safe_key(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name.lower())[:80]


class WikidataAuthorClient:
    """Queries Wikidata entities to resolve author gender (P21) without guessing."""

    def __init__(
        self,
        cache_dir: Path | str = "data/raw/wikidata",
        sleep_seconds: float = 0.35,
        session: requests.Session | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sleep_seconds = sleep_seconds
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "BestsellersDSProject/0.6 (research)"})

    def _get_with_retry(self, params: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(2):
            resp = self.session.get(WIKIDATA_API_URL, params=params, timeout=12)
            if resp.status_code == 429 and attempt == 0:
                time.sleep(2.5)
                continue
            resp.raise_for_status()
            return resp.json()
        return {}

    def get_author_gender(self, author_name: str) -> dict[str, Any]:
        clean_name = (author_name or "").strip()
        if not clean_name:
            return {"author_gender": "unknown", "wikidata_id": None}

        cache_file = self.cache_dir / f"author_{_safe_key(clean_name)}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("author_gender") != "unknown":
                return cached

        result = {"author_gender": "unknown", "wikidata_id": None}

        try:
            search_json = self._get_with_retry(
                {
                    "action": "wbsearchentities",
                    "search": clean_name,
                    "language": "en",
                    "format": "json",
                    "limit": 5,
                }
            )
            candidates = search_json.get("search", [])
            candidate_ids = [c["id"] for c in candidates if "id" in c]

            if candidate_ids:
                ent_json = self._get_with_retry(
                    {
                        "action": "wbgetentities",
                        "ids": "|".join(candidate_ids),
                        "props": "claims",
                        "format": "json",
                    }
                )
                entities = ent_json.get("entities", {})

                fallback_match: dict[str, Any] | None = None
                for cid in candidate_ids:
                    claims = entities.get(cid, {}).get("claims", {})
                    p31_vals = [
                        c.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("id")
                        for c in claims.get("P31", [])
                    ]
                    if "Q5" not in p31_vals:
                        continue

                    p21_vals = [
                        c.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("id")
                        for c in claims.get("P21", [])
                    ]
                    gender_found = next((GENDER_QID_MAP[q] for q in p21_vals if q in GENDER_QID_MAP), None)
                    if not gender_found:
                        continue

                    p106_vals = {
                        c.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("id")
                        for c in claims.get("P106", [])
                    }
                    if p106_vals & WRITER_OCCUPATION_QIDS:
                        result = {"author_gender": gender_found, "wikidata_id": cid}
                        break
                    if fallback_match is None:
                        fallback_match = {"author_gender": gender_found, "wikidata_id": cid}

                if result["author_gender"] == "unknown" and fallback_match is not None:
                    result = fallback_match
        except requests.RequestException as exc:
            print(f"Warning: Wikidata lookup failed for '{clean_name}' ({exc}).")
            return result

        cache_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.sleep_seconds > 0:
            time.sleep(self.sleep_seconds)
        return result
