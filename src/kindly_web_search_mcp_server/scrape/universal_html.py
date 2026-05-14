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


# --- Jina Reader fallback -----------------------------------------------------
#
# r.jina.ai is a free hosted reader service that runs scraping on Jina's own
# infrastructure (their proxies, their TLS fingerprint, their JS renderer) and
# returns clean Markdown. When lightpanda's local extraction is suspiciously
# weak — short content, WAF/captcha markers, hard fetch error — we retry the
# same URL through Jina and use whichever side gives more substantive content.
#
# Trade-offs: URLs are sent to a third party (similar to using Tavily for
# search), +1–3 s latency per fallback, and we depend on a free service that
# could change. The fallback is opt-out via KINDLY_JINA_FALLBACK_ENABLED=0.

JINA_READER_URL_PREFIX = "https://r.jina.ai/"
JINA_DEFAULT_TIMEOUT_SECONDS = 30.0
JINA_MIN_USEFUL_LENGTH = 400
_WAF_MARKERS = (
    "you've been blocked",
    "blocked by network",
    "are you a human",
    "verify you are human",
    "captcha",
    "cloudflare ray id",
    "checking your browser",
    "just a moment",
    "access denied",
)


def _jina_fallback_enabled() -> bool:
    raw = (os.environ.get("KINDLY_JINA_FALLBACK_ENABLED") or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return True


def _resolve_jina_api_key() -> str | None:
    raw = (os.environ.get("KINDLY_JINA_API_KEY") or "").strip()
    return raw or None


def _extraction_looks_weak(md: str | None) -> bool:
    """
    Heuristic: did local extraction probably fail to capture real content?

    Used to decide whether to spend a Jina round-trip.
    """
    if not md:
        return True
    stripped = md.strip()
    if not stripped:
        return True
    lowered = stripped.lower()
    # Kindly's own failure placeholders.
    if "_failed to retrieve page content" in lowered:
        return True
    if "_could not extract main content_" in lowered:
        return True
    # Very short extractions are almost always broken.
    if len(stripped) < JINA_MIN_USEFUL_LENGTH:
        return True
    # WAF / anti-bot markers in shortish content (long pages may legitimately
    # mention "captcha" in body text).
    if len(stripped) < 2500:
        for marker in _WAF_MARKERS:
            if marker in lowered:
                return True
    return False


async def _fetch_via_jina(
    url: str,
    *,
    timeout_seconds: float,
    diagnostics: Diagnostics | None,
) -> str:
    """
    Fetch a URL's Markdown rendering via the r.jina.ai reader service.

    Shells out to `curl` for the same TLS-fingerprint reasons as the Reddit
    handler: Cloudflare flags Python's stdlib SSL, and curl is universally
    available on Linux/macOS hosts.
    """
    if shutil.which("curl") is None:
        raise RuntimeError(
            "curl binary not found on PATH; required for the Jina fallback."
        )

    jina_url = JINA_READER_URL_PREFIX + url
    api_key = _resolve_jina_api_key()
    argv = [
        "curl",
        "--silent",
        "--show-error",
        "--location",
        "--fail-with-body",
        "--max-time",
        str(int(timeout_seconds)),
        "--user-agent",
        "kindly-web-search-mcp-server/0.2 (+jina-fallback)",
    ]
    if api_key:
        argv.extend(["--header", f"Authorization: Bearer {api_key}"])
    argv.append(jina_url)

    started = time.monotonic()
    if diagnostics:
        diagnostics.emit(
            "jina.spawn",
            "Launching Jina Reader fallback",
            {
                "url": url,
                "jina_url": jina_url,
                "has_api_key": bool(api_key),
                "timeout_seconds": timeout_seconds,
            },
        )

    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=timeout_seconds + 5.0
        )
    except asyncio.TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
        if diagnostics:
            diagnostics.emit(
                "jina.timeout",
                "Jina Reader timed out",
                {"timeout_seconds": timeout_seconds},
            )
        raise TimeoutError(f"Jina Reader timed out after {timeout_seconds:.1f}s")

    elapsed_ms = int((time.monotonic() - started) * 1000)
    if proc.returncode != 0:
        err = (stderr or b"").decode("utf-8", errors="replace").strip()
        if diagnostics:
            diagnostics.emit(
                "jina.exit",
                "Jina Reader failed",
                {"exit_code": proc.returncode, "elapsed_ms": elapsed_ms, "stderr_sample": err[:500]},
            )
        raise RuntimeError(f"Jina Reader failed (exit={proc.returncode}): {err or 'unknown error'}")

    text = (stdout or b"").decode("utf-8", errors="replace")
    if diagnostics:
        diagnostics.emit(
            "jina.done",
            "Jina Reader completed",
            {"elapsed_ms": elapsed_ms, "len": len(text)},
        )
    return text


def _jina_response_is_useful(jina_md: str | None) -> bool:
    if not jina_md:
        return False
    stripped = jina_md.strip()
    if len(stripped) < JINA_MIN_USEFUL_LENGTH:
        return False
    # Jina prepends "Warning: Target URL returned error 4xx" when it failed too.
    if "Target URL returned error 4" in stripped[:500]:
        return False
    return True


def _format_jina_markdown(jina_md: str, *, source_url: str, max_chars: int) -> str:
    """Trim Jina's response to kindly's size cap; preserve content otherwise."""
    md = jina_md.strip()
    if len(md) > max_chars:
        md = md[:max_chars].rstrip() + "\n\n…(truncated)\n"
    return md


async def load_url_as_markdown(
    url: str,
    *,
    referer: str | None = None,
    config: UniversalHtmlLoaderConfig = UniversalHtmlLoaderConfig(),
    diagnostics: Diagnostics | None = None,
) -> str | None:
    """
    Universal fallback: fetch HTML via lightpanda and return Markdown, with
    an automatic retry through r.jina.ai when local extraction looks weak.

    Returns `None` for obvious non-HTML targets (e.g., PDFs).
    """
    if _is_probably_pdf_url(url):
        if diagnostics:
            diagnostics.emit("content.skip", "Skipping probable PDF", {"url": url})
        return None

    lightpanda_error: Exception | None = None
    lightpanda_md: str | None = None

    try:
        html = await fetch_html_via_lightpanda(
            url, referer=referer, config=config, diagnostics=diagnostics
        )
    except Exception as exc:
        lightpanda_error = exc
        if diagnostics:
            detail = str(exc).strip()
            if len(detail) > 400:
                detail = detail[:400].rstrip() + "…"
            diagnostics.emit(
                "content.error",
                "lightpanda fetch failed",
                {"error": type(exc).__name__, "detail": detail},
            )
    else:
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
        lightpanda_md = html_to_markdown(html, source_url=url, config=config)

    # If lightpanda gave us strong content, we're done.
    if lightpanda_md is not None and not _extraction_looks_weak(lightpanda_md):
        return lightpanda_md

    # Otherwise try Jina Reader (opt-out via env).
    if _jina_fallback_enabled():
        if diagnostics:
            diagnostics.emit(
                "content.fallback",
                "Trying Jina Reader fallback",
                {
                    "reason": "lightpanda_failed" if lightpanda_error else "weak_extraction",
                    "lightpanda_md_len": len(lightpanda_md or ""),
                },
            )
        try:
            jina_md = await _fetch_via_jina(
                url,
                timeout_seconds=JINA_DEFAULT_TIMEOUT_SECONDS,
                diagnostics=diagnostics,
            )
        except Exception as jina_exc:
            if diagnostics:
                diagnostics.emit(
                    "jina.error",
                    "Jina Reader fallback failed",
                    {"error": type(jina_exc).__name__, "detail": str(jina_exc)[:300]},
                )
            jina_md = None

        if _jina_response_is_useful(jina_md):
            return _format_jina_markdown(
                jina_md or "", source_url=url, max_chars=config.max_markdown_chars
            )

    # Neither path worked. Return the most informative thing we have.
    if lightpanda_md is not None:
        return lightpanda_md
    detail = str(lightpanda_error or "unknown error").strip()
    if len(detail) > 400:
        detail = detail[:400].rstrip() + "…"
    type_name = type(lightpanda_error).__name__ if lightpanda_error else "RuntimeError"
    return f"_Failed to retrieve page content: {type_name}: {detail}_\n\nSource: {url}\n"
