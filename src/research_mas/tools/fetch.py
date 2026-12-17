"""Web page fetching protocol and HTTP/Trafilatura + deterministic mock implementations."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Awaitable, Callable
from html.parser import HTMLParser
from typing import Protocol, runtime_checkable
from urllib.parse import urljoin, urlparse

import httpx
import trafilatura

from research_mas.schemas import FetchedPage
from research_mas.tools.search import get_mock_article


@runtime_checkable
class FetchBackend(Protocol):
    """Protocol implemented by all page fetch backends."""

    async def fetch(self, url: str, max_chars: int = 12_000) -> FetchedPage:
        """Fetch and extract readable content for the target URL."""
        ...


class _HTMLTextExtractor(HTMLParser):
    """Lightweight stdlib HTML parser extracting <title> and visible text."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_title = False
        self._skip_depth = 0
        self._title_parts: list[str] = []
        self._text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        if tag_lower == "title" and self._skip_depth == 0:
            self._in_title = True
        elif tag_lower in self._SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower == "title":
            self._in_title = False
        elif tag_lower in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag_lower in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self._text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title_parts.append(data)
        stripped = data.strip()
        if stripped:
            self._text_parts.append(stripped + " ")

    @property
    def title(self) -> str:
        return re.sub(r"\s+", " ", "".join(self._title_parts)).strip()

    @property
    def text(self) -> str:
        joined = "".join(self._text_parts)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in joined.splitlines()]
        return "\n".join(line for line in lines if line)


def _truncate_content(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate extracted text to max_chars and report whether truncation occurred."""
    limit = max(0, max_chars)
    if len(text) > limit:
        return text[:limit], True
    return text, False


def _validate_http_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"URL must use http or https scheme with a valid host: {url!r}"
        )


class HttpTrafilaturaFetcher:
    """Async HTTP fetcher with Trafilatura extraction, redirect validation, and HTMLParser fallback."""

    name = "http_trafilatura"

    def __init__(
        self,
        timeout_s: float = 12.0,
        max_raw_bytes: int = 2_000_000,
        *,
        url_validator: Callable[[str], Awaitable[None] | None] | None = None,
        max_redirects: int = 5,
    ) -> None:
        self.timeout_s = timeout_s
        self.max_raw_bytes = max_raw_bytes
        self.url_validator = url_validator
        self.max_redirects = max_redirects

    async def _validate_target(self, target_url: str) -> None:
        _validate_http_url(target_url)
        if self.url_validator is not None:
            res = self.url_validator(target_url)
            if inspect.isawaitable(res):
                await res

    async def fetch(self, url: str, max_chars: int = 12_000) -> FetchedPage:
        """Fetch an HTTP(S) resource, extract readable text, and truncate cleanly."""
        current_url = url
        await self._validate_target(current_url)

        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(
                connect=5.0,
                read=self.timeout_s,
                write=5.0,
                pool=5.0,
            ),
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        ) as client:
            for hop in range(self.max_redirects + 1):
                await self._validate_target(current_url)
                async with client.stream("GET", current_url) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        location = response.headers.get("location")
                        if location:
                            if hop >= self.max_redirects:
                                raise ValueError(
                                    f"Exceeded maximum redirects ({self.max_redirects}) for {url!r}"
                                )
                            current_url = urljoin(current_url, location)
                            continue
                    response.raise_for_status()
                    chunks: list[bytes] = []
                    bytes_read = 0
                    async for chunk in response.aiter_bytes():
                        remaining = self.max_raw_bytes - bytes_read
                        if remaining <= 0:
                            break
                        if len(chunk) > remaining:
                            chunks.append(chunk[:remaining])
                            bytes_read += remaining
                            break
                        chunks.append(chunk)
                        bytes_read += len(chunk)
                    raw_bytes = b"".join(chunks)
                    encoding = response.encoding or "utf-8"
                    status_code = response.status_code
                    raw_content_type = response.headers.get("content-type", "text/html")
                    break

        content_type = raw_content_type.split(";")[0].strip().lower() or "text/html"
        raw_text = raw_bytes.decode(encoding, errors="replace")

        title = ""
        if content_type == "text/plain":
            extracted = raw_text.strip()
        elif content_type == "application/json" or content_type.endswith("+json"):
            try:
                parsed_json = json.loads(raw_text)
                extracted = json.dumps(parsed_json, indent=2, ensure_ascii=False)
            except ValueError:
                extracted = raw_text.strip()
        else:
            parser = _HTMLTextExtractor()
            parser.feed(raw_text)
            parser.close()
            title = parser.title
            trafilatura_text = await asyncio.to_thread(
                trafilatura.extract,
                raw_text,
                include_comments=False,
                include_tables=True,
            )
            extracted = (trafilatura_text or "").strip() or parser.text

        content, truncated = _truncate_content(extracted, max_chars)
        return FetchedPage(
            url=current_url,
            title=title or current_url,
            content=content,
            status_code=status_code,
            content_type=content_type,
            truncated=truncated,
        )


class MockFetcher:
    """Offline deterministic fetcher matching MockSearchBackend URLs and unseen URLs."""

    name = "mock_fetch"

    async def fetch(self, url: str, max_chars: int = 12_000) -> FetchedPage:
        """Return full mock article text for corpus URLs or synthesized text for any URL."""
        article = get_mock_article(url)
        if article is not None:
            content, truncated = _truncate_content(article.content, max_chars)
            return FetchedPage(
                url=url,
                title=article.title,
                content=content,
                status_code=200,
                content_type="text/html",
                truncated=truncated,
            )

        parsed = urlparse(url)
        slug = (
            (parsed.path or parsed.netloc or "research-topic")
            .strip("/")
            .replace("/", " ")
        )
        topic = re.sub(r"[-_]+", " ", slug).strip() or "general technical topic"
        synthetic_body = (
            f"Technical Reference: {topic.title()}\n\n"
            f"Overview: This reference article summarizes key architectural concepts, "
            f"empirical tradeoffs, and implementation practices related to {topic}.\n\n"
            f"Key Findings:\n"
            f"1. Design Fundamentals: Effective systems addressing {topic} separate "
            f"core data representations from orchestration and validation boundaries.\n"
            f"2. Performance & Reliability: Bounded concurrency, deterministic error handling, "
            f"and caching significantly reduce latency and failure rates.\n"
            f"3. Evaluation & Verification: Quantitative benchmarks and grounded source "
            f"tracking confirm correctness across edge cases."
        )
        content, truncated = _truncate_content(synthetic_body, max_chars)
        return FetchedPage(
            url=url,
            title=f"{topic.title()} - Technical Reference",
            content=content,
            status_code=200,
            content_type="text/html",
            truncated=truncated,
        )
