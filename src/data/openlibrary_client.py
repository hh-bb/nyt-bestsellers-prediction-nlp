"""Open Library enrichment client with timeout retries and graceful degradation."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import requests

OL_BOOKS_URL = "https://openlibrary.org/api/books"
OL_SEARCH_URL = "https://openlibrary.org/search.json"


def _safe_key(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", text)[:80]


class OpenLibraryClient:
    """Enriches book records with number_of_pages, first_publish_year, and subjects."""

    def __init__(
        self,
        cache_dir: Path | str = "data/raw/openlibrary",
        sleep_seconds: float = 0.25,
        session: requests.Session | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sleep_seconds = sleep_seconds
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "BestsellersDSProject/0.1 (research)"})
        self._consecutive_failures = 0
        self._disabled_for_run = False

    def _safe_get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any] | None:
        if self._disabled_for_run:
            return None

        for attempt in range(2):
            try:
                resp = self.session.get(url, params=params, timeout=12)
                if resp.status_code in (429, 500, 502, 503, 504):
                    if attempt == 0:
                        time.sleep(2.0)
                        continue
                    return None
                resp.raise_for_status()
                self._consecutive_failures = 0
                return resp.json()
            except requests.RequestException as exc:
                if attempt == 0:
                    time.sleep(2.0)
                    continue
                self._consecutive_failures += 1
                print(f"Warning: Open Library request failed ({exc}).")
                if self._consecutive_failures >= 3:
                    print(
                        "Warning: Open Library failed 3 times consecutively. "
                        "Skipping remaining uncached Open Library lookups for this run."
                    )
                    self._disabled_for_run = True
                return None
        return None

    def fetch_by_isbn(self, isbn: str) -> dict[str, Any] | None:
        clean_isbn = re.sub(r"[^0-9Xx]", "", isbn or "")
        if not clean_isbn:
            return None
        cache_file = self.cache_dir / f"isbn_{clean_isbn}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        payload = self._safe_get_json(
            OL_BOOKS_URL,
            params={"bibkeys": f"ISBN:{clean_isbn}", "format": "json", "jscmd": "data"},
        )
        if payload is None:
            return None
        data = payload.get(f"ISBN:{clean_isbn}")
        if data:
            cache_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.sleep_seconds > 0:
            time.sleep(self.sleep_seconds)
        return data

    def search_work(self, title: str, author: str) -> dict[str, Any] | None:
        key = _safe_key(f"{title}__{author}".lower())
        cache_file = self.cache_dir / f"search_{key}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        payload = self._safe_get_json(
            OL_SEARCH_URL,
            params={
                "title": title,
                "author": author,
                "limit": 3,
                "fields": "key,title,author_name,first_publish_year,number_of_pages_median,subject",
            },
        )
        if payload is None:
            return None
        docs = payload.get("docs", [])
        top = docs[0] if docs else {}
        cache_file.write_text(json.dumps(top, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.sleep_seconds > 0:
            time.sleep(self.sleep_seconds)
        return top or None

    def enrich_book(self, title: str, author: str, isbn13: str = "", isbn10: str = "") -> dict[str, Any]:
        """Combine ISBN lookup and Search fallback to maximize page count and subject coverage."""
        pages: int | None = None
        subjects: list[str] = []
        first_publish_year: int | None = None
        ol_work_key: str | None = None

        for isbn in (isbn13, isbn10):
            if not isbn:
                continue
            data = self.fetch_by_isbn(isbn)
            if data:
                if pages is None and isinstance(data.get("number_of_pages"), int):
                    pages = data["number_of_pages"]
                for s in data.get("subjects", []):
                    name = s.get("name") if isinstance(s, dict) else str(s)
                    if name and name not in subjects:
                        subjects.append(name)
                break

        if pages is None or not subjects:
            work = self.search_work(title=title, author=author)
            if work:
                ol_work_key = work.get("key")
                first_publish_year = work.get("first_publish_year")
                if pages is None and isinstance(work.get("number_of_pages_median"), int):
                    pages = work["number_of_pages_median"]
                for s in work.get("subject", []):
                    if isinstance(s, str) and s not in subjects:
                        subjects.append(s)

        return {
            "number_of_pages": pages,
            "ol_subjects_raw": subjects,
            "first_publish_year": first_publish_year,
            "ol_work_key": ol_work_key,
        }
