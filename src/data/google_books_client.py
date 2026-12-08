"""Google Books API client with rate-limit backoff and graceful degradation on 429."""

from __future__ import annotations

import html
import json
import re
import time
from pathlib import Path
from typing import Any

import requests

GB_VOLUMES_URL = "https://www.googleapis.com/books/v1/volumes"


def _safe_key(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", text)[:80]


def _strip_html(text: str) -> str:
    if not text:
        return ""
    clean = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(clean)).strip()


class GoogleBooksClient:
    """Fetches and caches volume metadata from Google Books API."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path | str = "data/raw/google_books",
        sleep_seconds: float | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.api_key = api_key.strip() if api_key and api_key.strip() else None
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if sleep_seconds is not None:
            self.sleep_seconds = sleep_seconds
        else:
            self.sleep_seconds = 0.3 if self.api_key else 1.2
        self.session = session or requests.Session()
        self._consecutive_429 = 0
        self._disabled_for_run = False

    def _query(self, q: str, cache_name: str) -> dict[str, Any] | None:
        cache_file = self.cache_dir / f"{_safe_key(cache_name)}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        if self._disabled_for_run:
            return None

        params: dict[str, Any] = {"q": q, "maxResults": 1, "printType": "books"}
        if self.api_key:
            params["key"] = self.api_key

        for attempt, wait_sec in enumerate((4.0, 10.0), start=1):
            try:
                resp = self.session.get(GB_VOLUMES_URL, params=params, timeout=20)
            except requests.RequestException:
                return None

            if resp.status_code == 429:
                if attempt == 1 and self.sleep_seconds > 0:
                    time.sleep(wait_sec)
                    continue
                self._consecutive_429 += 1
                if self._consecutive_429 >= 3:
                    print(
                        "Warning: Google Books API rate limit reached (429). "
                        "Skipping remaining uncached Google Books lookups for this run."
                    )
                    self._disabled_for_run = True
                return None

            if resp.status_code >= 500:
                return None

            resp.raise_for_status()
            self._consecutive_429 = 0
            items = resp.json().get("items", [])
            top = items[0] if items else {}
            cache_file.write_text(json.dumps(top, ensure_ascii=False, indent=2), encoding="utf-8")
            if self.sleep_seconds > 0:
                time.sleep(self.sleep_seconds)
            return top or None

        return None

    def enrich_book(
        self,
        title: str,
        author: str,
        isbn13: str = "",
        isbn10: str = "",
    ) -> dict[str, Any]:
        """Query Google Books by ISBN first, falling back to title+author."""
        item: dict[str, Any] | None = None

        for isbn in (isbn13, isbn10):
            clean_isbn = re.sub(r"[^0-9Xx]", "", isbn or "")
            if clean_isbn:
                item = self._query(f"isbn:{clean_isbn}", f"isbn_{clean_isbn}")
                if item:
                    break

        if not item and title:
            q = f'intitle:"{title}"'
            if author:
                q += f' inauthor:"{author}"'
            item = self._query(q, f"search_{title}_{author}".lower())

        if not item:
            return {
                "gb_page_count": None,
                "gb_categories": [],
                "gb_average_rating": None,
                "gb_ratings_count": None,
                "gb_viewability": None,
                "gb_text_snippet": "",
                "gb_description": "",
            }

        vol = item.get("volumeInfo", {})
        access = item.get("accessInfo", {})
        search_info = item.get("searchInfo", {})

        return {
            "gb_page_count": vol.get("pageCount") if isinstance(vol.get("pageCount"), int) else None,
            "gb_categories": vol.get("categories") or [],
            "gb_average_rating": vol.get("averageRating"),
            "gb_ratings_count": vol.get("ratingsCount"),
            "gb_viewability": access.get("viewability"),
            "gb_text_snippet": _strip_html(search_info.get("textSnippet", "")),
            "gb_description": _strip_html(vol.get("description", "")),
        }
