from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import time
from dataclasses import dataclass
from urllib.parse import urlparse

from .extract import extract_content_as_markdown
from .sanitize import sanitize_markdown
from ..utils.diagnostics import (
    Diagnostics,
    MAX_SAMPLE_CHARS,
    MAX_STDERR_CHARS,
    sample_data,
    truncate_text,
)


DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

LIGHTPANDA_DEFAULT_PATHS = (
    "/usr/local/bin/lightpanda",
    "/usr/bin/lightpanda",
    "/opt/homebrew/bin/lightpanda",
)


@dataclass(frozen=True)
class UniversalHtmlLoaderConfig:
    """Configuration for universal HTML loading via lightpanda."""

    user_agent: str = DEFAULT_USER_AGENT
    wait_seconds: float = 2.0
    total_timeout_seconds: float = 60.0
    max_markdown_chars: int = 50_000


def _is_probably_pdf_url(url: str) -> bool:
    try:
        return urlparse(url).path.lower().endswith(".pdf")
    except Exception:
        return url.lower().endswith(".pdf")


def _resolve_lightpanda_binary() -> str | None:
    explicit = (os.environ.get("KINDLY_LIGHTPANDA_PATH") or "").strip()
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    found = shutil.which("lightpanda")
    if found:
        return found
    for candidate in LIGHTPANDA_DEFAULT_PATHS:
        if os.path.isfile(candidate):
            return candidate
    return None


def _resolve_total_timeout_seconds(default: float) -> float:
    raw = (os.environ.get("KINDLY_HTML_TOTAL_TIMEOUT_SECONDS") or "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        value = default
    if value <= 0:
        value = default
    return max(1.0, min(value, 600.0))


async def fetch_html_via_lightpanda(
    url: str,
    *,
    referer: str | None = None,
    config: UniversalHtmlLoaderConfig = UniversalHtmlLoaderConfig(),
    diagnostics: Diagnostics | None = None,
) -> str:
    """
    Fetch a rendered HTML snapshot via the `lightpanda fetch` binary.

    Lightpanda is a lightweight headless browser (V8, no rendering) designed for
    automation. Replaces the previous Chromium+nodriver stack: ~24 MB RSS / ~100 ms
    cold start, vs ~200+ MB / ~3 s for headless Chrome.

    The `referer` argument is accepted for caller compatibility but is currently
    unused — lightpanda's `fetch` subcommand does not expose a referer flag.
    """
    binary = _resolve_lightpanda_binary()
    if binary is None:
        raise RuntimeError(
            "lightpanda binary not found. Install with: "
            "`curl -L -o /usr/local/bin/lightpanda "
            "https://github.com/lightpanda-io/browser/releases/download/nightly/lightpanda-x86_64-linux "
            "&& sudo chmod +x /usr/local/bin/lightpanda`. "
            "Override the path via KINDLY_LIGHTPANDA_PATH."
        )

    total_timeout = _resolve_total_timeout_seconds(config.total_timeout_seconds)
    wait_ms = max(100, int(config.wait_seconds * 1000))
    grace_seconds = min(5.0, max(2.0, total_timeout * 0.1))
    terminate_ms = max(wait_ms + 1000, int((total_timeout - grace_seconds) * 1000))

    cmd = [
        binary,
        "fetch",
        "--dump", "html",
        "--wait-ms", str(wait_ms),
        "--terminate-ms", str(terminate_ms),
        "--user-agent", config.user_agent,
        url,
    ]

    started = time.monotonic()
    if diagnostics:
        diagnostics.emit(
            "lightpanda.spawn",
            "Launching lightpanda fetch",
            {
                "url": url,
                "user_agent": config.user_agent,
                "wait_ms": wait_ms,
                "terminate_ms": terminate_ms,
                "total_timeout_seconds": total_timeout,
                "binary": binary,
            },
        )

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=total_timeout
        )
    except asyncio.TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
        elapsed_ms = int((time.monotonic() - started) * 1000)
        if diagnostics:
            diagnostics.emit(
                "lightpanda.timeout",
                "lightpanda fetch timed out",
                {"timeout_seconds": total_timeout, "elapsed_ms": elapsed_ms},
            )
        raise TimeoutError(
            f"lightpanda fetch timed out after {total_timeout:.1f}s"
        )

    elapsed_ms = int((time.monotonic() - started) * 1000)

    if proc.returncode != 0:
        detail_text = (stderr or b"").decode("utf-8", errors="replace").strip()
        sample, truncated, sample_len = truncate_text(detail_text, MAX_STDERR_CHARS)
        if diagnostics:
            diagnostics.emit(
                "lightpanda.exit",
                "lightpanda fetch failed",
                {
                    "exit_code": proc.returncode,
                    "elapsed_ms": elapsed_ms,
                    "stderr_sample": sample,
                    "stderr_truncated": truncated,
                    "stderr_len": sample_len,
                },
            )
        raise RuntimeError(
            f"lightpanda fetch failed (exit={proc.returncode}): "
            f"{sample or 'unknown error'}"
        )

    if diagnostics:
        diagnostics.emit(
            "lightpanda.done",
            "lightpanda fetch completed",
            {"stdout_len": len(stdout), "elapsed_ms": elapsed_ms},
        )

    return stdout.decode("utf-8", errors="ignore")


def html_to_markdown(
    html: str,
    *,
    source_url: str,
    config: UniversalHtmlLoaderConfig = UniversalHtmlLoaderConfig(),
) -> str:
    """Convert raw HTML to sanitized Markdown and cap output length."""
    markdown = extract_content_as_markdown(html)
    markdown = sanitize_markdown(markdown)
    if len(markdown) > config.max_markdown_chars:
        markdown = markdown[: config.max_markdown_chars].rstrip() + "\n\n…(truncated)\n"
    if markdown.strip() in ("", "Could not extract main content."):
        return f"_Could not extract main content._\n\nSource: {source_url}\n"
    return markdown


async def load_url_as_markdown(
    url: str,
    *,
    referer: str | None = None,
    config: UniversalHtmlLoaderConfig = UniversalHtmlLoaderConfig(),
    diagnostics: Diagnostics | None = None,
) -> str | None:
    """
    Universal fallback: fetch HTML via lightpanda and return Markdown.

    Returns `None` for obvious non-HTML targets (e.g., PDFs).
    """
    if _is_probably_pdf_url(url):
        if diagnostics:
            diagnostics.emit("content.skip", "Skipping probable PDF", {"url": url})
        return None

    try:
        html = await fetch_html_via_lightpanda(
            url, referer=referer, config=config, diagnostics=diagnostics
        )
    except Exception as exc:
        detail = str(exc).strip()
        if len(detail) > 400:
            detail = detail[:400].rstrip() + "…"
        suffix = f": {detail}" if detail else ""
        if diagnostics:
            diagnostics.emit(
                "content.error",
                "Universal HTML loader failed",
                {"error": type(exc).__name__, "detail": detail},
            )
        return f"_Failed to retrieve page content: {type(exc).__name__}{suffix}_\n\nSource: {url}\n"

    if html.lstrip().startswith("%PDF-"):
        if diagnostics:
            diagnostics.emit("content.skip", "HTML looked like PDF", {"url": url})
        return None

    if diagnostics:
        diagnostics.emit(
            "content.html_sample",
            "Captured HTML sample",
            sample_data(html, MAX_SAMPLE_CHARS),
        )

    return html_to_markdown(html, source_url=url, config=config)
