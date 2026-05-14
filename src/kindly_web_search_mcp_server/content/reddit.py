"""
Reddit JSON API handler.

Reddit's `*.json` endpoints (e.g. `/r/<sub>/comments/<id>.json`) return the
full thread as structured JSON without authentication. This avoids the
WAF/reCAPTCHA challenge that headless browsers (lightpanda included) hit on
the rendered HTML, and gives us a cleaner, faster, smaller payload to work
with.

Two complications:
1. Many data-center IP ranges are blocked by Reddit's edge WAF outright.
   We work around that by routing through a user-supplied proxy via
   `KINDLY_REDDIT_PROXY_URL` (e.g. `socks5://127.0.0.1:40000` for a local
   Cloudflare WARP proxy).
2. Cloudflare TLS-fingerprints (JA3) Python's stdlib SSL stack and rejects
   it as a bot even from a clean egress IP. We sidestep that by shelling
   out to the system `curl` binary, whose TLS fingerprint is allow-listed.

Why subprocess curl instead of `curl_cffi`: curl is on every Linux/macOS
machine already, costs zero extra dependency weight, and the per-call
latency overhead (~50–150 ms vs raw httpx) is negligible inside an MCP
tool call. If `curl` is missing, `RedditError` is raised with install
guidance.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse


REDDIT_JSON_BASE = "https://www.reddit.com"
DEFAULT_USER_AGENT = "linux:kindly-web-search-mcp-server:v0.2 (+https://github.com/skrabe)"
DEFAULT_MAX_COMMENTS = 25
DEFAULT_MAX_COMMENT_DEPTH = 3
DEFAULT_TIMEOUT_SECONDS = 20.0

# Permalink shape: /r/<sub>/comments/<id>[/<slug>[/<comment_id>]]
_PERMALINK_RE = re.compile(
    r"^/(?:r/(?P<sub>[A-Za-z0-9_]+)/)?comments/(?P<post_id>[A-Za-z0-9]+)(?:/[^/]*)?/?$"
)


@dataclass(frozen=True)
class RedditTarget:
    subreddit: str | None
    post_id: str

    @property
    def json_url(self) -> str:
        if self.subreddit:
            return f"{REDDIT_JSON_BASE}/r/{self.subreddit}/comments/{self.post_id}.json"
        return f"{REDDIT_JSON_BASE}/comments/{self.post_id}.json"


class RedditError(RuntimeError):
    pass


def parse_reddit_url(url: str) -> RedditTarget:
    """
    Parse a Reddit thread URL into a (subreddit, post_id) target.

    Supports:
        https://www.reddit.com/r/<sub>/comments/<id>/<slug>/
        https://old.reddit.com/r/<sub>/comments/<id>
        https://reddit.com/comments/<id>
        https://redd.it/<id>
        https://np.reddit.com/r/<sub>/comments/<id>/...
    """
    try:
        parsed = urlparse(url.strip())
    except Exception as exc:
        raise RedditError(f"Cannot parse URL: {url!r}") from exc

    host = (parsed.netloc or "").lower()
    if not host:
        raise RedditError("URL is missing a host.")

    # redd.it short-link
    if host == "redd.it" or host.endswith(".redd.it"):
        post_id = parsed.path.strip("/").split("/")[0] if parsed.path else ""
        if not re.fullmatch(r"[A-Za-z0-9]+", post_id):
            raise RedditError(f"Invalid redd.it short link: {url!r}")
        return RedditTarget(subreddit=None, post_id=post_id)

    if not (host == "reddit.com" or host.endswith(".reddit.com")):
        raise RedditError(f"Not a Reddit host: {host}")

    match = _PERMALINK_RE.match(parsed.path or "")
    if not match:
        raise RedditError(f"URL is not a recognized Reddit thread permalink: {url!r}")

    return RedditTarget(
        subreddit=match.group("sub"),
        post_id=match.group("post_id"),
    )


def _resolve_proxy_url() -> str | None:
    raw = (os.environ.get("KINDLY_REDDIT_PROXY_URL") or "").strip()
    return raw or None


def _resolve_user_agent() -> str:
    return (os.environ.get("KINDLY_REDDIT_USER_AGENT") or "").strip() or DEFAULT_USER_AGENT


def _resolve_max_comments() -> int:
    raw = (os.environ.get("KINDLY_REDDIT_MAX_COMMENTS") or "").strip()
    try:
        value = int(raw) if raw else DEFAULT_MAX_COMMENTS
    except ValueError:
        value = DEFAULT_MAX_COMMENTS
    return max(1, min(value, 200))


def _epoch_to_iso(ts: Any) -> str:
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return ""


def _format_score(score: Any) -> str:
    try:
        return f"{int(score):,}"
    except Exception:
        return "?"


def _walk_comments(
    children: list[dict[str, Any]],
    *,
    depth: int,
    max_depth: int,
    remaining: list[int],
) -> list[str]:
    """
    Render a comment subtree as indented Markdown bullets.

    `remaining` is a single-element list used as a mutable counter so the
    recursive walk shares one budget across siblings/descendants.
    """
    out: list[str] = []
    if depth > max_depth:
        return out

    indent = "  " * depth
    for entry in children:
        if remaining[0] <= 0:
            break
        if not isinstance(entry, dict):
            continue
        if entry.get("kind") != "t1":
            continue
        data = entry.get("data") or {}
        body = (data.get("body") or "").strip()
        if not body or body == "[deleted]" or body == "[removed]":
            continue
        author = data.get("author") or "[unknown]"
        score = _format_score(data.get("score"))
        first_line, *rest = body.splitlines() or [""]
        body_inline = first_line.strip()
        if len(body_inline) > 280:
            body_inline = body_inline[:280].rstrip() + "…"
        out.append(f"{indent}- **u/{author}** ({score}): {body_inline}")
        if rest:
            for line in rest[:6]:  # bound multi-line bodies
                stripped = line.strip()
                if stripped:
                    out.append(f"{indent}  {stripped}")
        remaining[0] -= 1

        replies = data.get("replies")
        if isinstance(replies, dict):
            reply_children = (replies.get("data") or {}).get("children") or []
            out.extend(
                _walk_comments(
                    reply_children,
                    depth=depth + 1,
                    max_depth=max_depth,
                    remaining=remaining,
                )
            )
    return out


def render_thread_markdown(payload: list[Any], *, max_comments: int) -> str:
    """
    Render Reddit's `[post_listing, comments_listing]` JSON to Markdown.
    """
    if not isinstance(payload, list) or len(payload) < 1:
        raise RedditError("Unexpected JSON payload shape from Reddit.")

    post_listing = payload[0]
    if not isinstance(post_listing, dict):
        raise RedditError("Unexpected post listing shape.")
    children = (post_listing.get("data") or {}).get("children") or []
    if not children:
        raise RedditError("No post returned by Reddit.")
    post = (children[0] or {}).get("data") or {}

    title = (post.get("title") or "(untitled)").strip()
    author = post.get("author") or "[unknown]"
    subreddit = post.get("subreddit") or "?"
    score = _format_score(post.get("score"))
    num_comments = _format_score(post.get("num_comments"))
    posted = _epoch_to_iso(post.get("created_utc"))
    flair = (post.get("link_flair_text") or "").strip()

    lines = [f"# {title}"]
    meta_bits = [f"**r/{subreddit}**", f"u/{author}", f"score {score}", f"{num_comments} comments"]
    if posted:
        meta_bits.append(posted)
    if flair:
        meta_bits.append(f"[{flair}]")
    lines.append(" · ".join(meta_bits))
    lines.append("")

    if post.get("is_self"):
        body = (post.get("selftext") or "").strip()
        if body:
            lines.append(body)
            lines.append("")
    else:
        link_url = (post.get("url_overridden_by_dest") or post.get("url") or "").strip()
        if link_url:
            lines.append(f"**Link**: {link_url}")
            lines.append("")

    if len(payload) >= 2 and isinstance(payload[1], dict):
        comment_children = (payload[1].get("data") or {}).get("children") or []
        remaining = [max_comments]
        comment_lines = _walk_comments(
            comment_children,
            depth=0,
            max_depth=DEFAULT_MAX_COMMENT_DEPTH,
            remaining=remaining,
        )
        if comment_lines:
            lines.append(f"## Top comments ({max_comments - remaining[0]} shown)")
            lines.extend(comment_lines)

    permalink = (post.get("permalink") or "").strip()
    if permalink:
        lines.append("")
        lines.append(f"Source: https://www.reddit.com{permalink}")

    return "\n".join(lines).rstrip() + "\n"


def _build_curl_argv(
    *,
    url: str,
    user_agent: str,
    proxy: str | None,
    timeout_seconds: float,
) -> list[str]:
    argv = [
        "curl",
        "--silent",
        "--show-error",
        "--location",
        "--fail-with-body",
        "--max-time",
        str(int(timeout_seconds)),
        "--user-agent",
        user_agent,
        "--header",
        "Accept: application/json",
    ]
    if proxy:
        # `--socks5-hostname` makes curl resolve DNS via the proxy too,
        # which is what we want for SOCKS5 proxies like Cloudflare WARP.
        # For HTTP/HTTPS proxies we fall through to `--proxy`.
        if proxy.startswith("socks5://") or proxy.startswith("socks5h://"):
            host_port = proxy.split("://", 1)[1]
            argv.extend(["--socks5-hostname", host_port])
        else:
            argv.extend(["--proxy", proxy])
    argv.append(url)
    return argv


async def _curl_fetch_json(url: str, *, user_agent: str, proxy: str | None, timeout_seconds: float) -> Any:
    if shutil.which("curl") is None:
        raise RedditError(
            "curl binary not found on PATH. Install with `sudo apt install curl` "
            "(or your platform's equivalent)."
        )

    argv = _build_curl_argv(
        url=url, user_agent=user_agent, proxy=proxy, timeout_seconds=timeout_seconds
    )
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=timeout_seconds + 5.0
        )
    except asyncio.TimeoutError as exc:
        raise RedditError(f"curl timed out after {timeout_seconds}s") from exc

    if proc.returncode != 0:
        # curl exit codes: 22 = HTTP >= 400 (we asked --fail-with-body),
        # 28 = timeout, 7 = connect fail, etc.
        body = (stdout or b"").decode("utf-8", errors="replace").strip()
        err = (stderr or b"").decode("utf-8", errors="replace").strip()
        proxy_hint = f" (via proxy {proxy})" if proxy else " (no proxy set; KINDLY_REDDIT_PROXY_URL is unset)"
        if proc.returncode == 22 and "403" in err:
            raise RedditError(
                f"Reddit returned 403{proxy_hint}. The egress IP is likely on Reddit's WAF blocklist."
            )
        if proc.returncode == 22 and "404" in err:
            raise RedditError("Reddit thread not found (404).")
        detail = err or body[:200] or "unknown"
        raise RedditError(f"curl failed (exit={proc.returncode}){proxy_hint}: {detail}")

    text = (stdout or b"").decode("utf-8", errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        sample = text[:200].replace("\n", " ")
        raise RedditError(f"Reddit response was not valid JSON: {sample!r}") from exc


async def fetch_reddit_thread_markdown(url: str) -> str:
    """
    Fetch a Reddit thread by URL and return Markdown.
    """
    target = parse_reddit_url(url)
    proxy = _resolve_proxy_url()
    user_agent = _resolve_user_agent()
    max_comments = _resolve_max_comments()

    fetch_url = f"{target.json_url}?raw_json=1&limit={max_comments}"
    payload = await _curl_fetch_json(
        fetch_url,
        user_agent=user_agent,
        proxy=proxy,
        timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
    )
    return render_thread_markdown(payload, max_comments=max_comments)
