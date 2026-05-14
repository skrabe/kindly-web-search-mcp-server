from __future__ import annotations

from .stackexchange import (
    StackExchangeError,
    fetch_stackexchange_thread_markdown,
    parse_stackexchange_url,
)
from .github_issues import (
    GitHubIssueError,
    fetch_github_issue_thread_markdown,
    parse_github_issue_url,
)
from .github_discussions import (
    GitHubDiscussionError,
    fetch_github_discussion_thread_markdown,
    parse_github_discussion_url,
)
from .wikipedia import (
    WikipediaError,
    fetch_wikipedia_article_markdown,
    parse_wikipedia_url,
)
from .arxiv import (
    ArxivError,
    fetch_arxiv_paper_markdown,
    parse_arxiv_url,
)
from .reddit import (
    RedditError,
    fetch_reddit_thread_markdown,
    parse_reddit_url,
)
from ..utils.diagnostics import Diagnostics


def _lazy_load_url_as_markdown():
    """
    Defer importing the universal HTML loader until the first call.

    The loader pulls in trafilatura → lxml → babel → dateparser, which together
    add ~50 MB of resident memory and a noticeable startup delay. URLs that match
    a specialized handler (StackExchange, GitHub, Wikipedia, arXiv) never need
    this chain, so we keep it out of the import graph until proven necessary.
    """
    from ..scrape.universal_html import load_url_as_markdown
    return load_url_as_markdown


async def resolve_page_content_markdown(
    url: str,
    *,
    diagnostics: Diagnostics | None = None,
) -> str | None:
    """Resolve a URL to LLM-ready Markdown if supported.

    Stage 1: Reddit JSON API (works around WAF blocks via KINDLY_REDDIT_PROXY_URL).
    Stage 2: StackExchange API (StackOverflow + stackexchange network).
    Stage 3: GitHub Issue / Discussion API (GitHub GraphQL).
    Stage 4: Wikipedia API (MediaWiki Action API).
    Stage 5: arXiv (Atom API + PDF → Markdown).
    Stage 6: Universal HTML loader fallback (lightpanda headless browser).
    """
    if diagnostics:
        diagnostics.emit("resolver.start", "Resolving URL", {"url": url})

    try:
        parse_reddit_url(url)
    except RedditError:
        pass
    else:
        if diagnostics:
            diagnostics.emit("resolver.route", "Matched Reddit URL", {"handler": "reddit"})
        try:
            return await fetch_reddit_thread_markdown(url)
        except Exception as e:
            if diagnostics:
                diagnostics.emit(
                    "resolver.error",
                    "Reddit handler failed",
                    {"handler": "reddit", "error": type(e).__name__},
                )
            # Reddit's HTML path triggers reCAPTCHA in lightpanda, so don't fall back —
            # return a short Markdown error that tells the LLM what went wrong.
            return f"_Failed to retrieve Reddit content: {type(e).__name__}: {e}_\n\nSource: {url}\n"

    try:
        # Validate we can parse as StackExchange first.
        parse_stackexchange_url(url)
    except StackExchangeError:
        pass
    else:
        if diagnostics:
            diagnostics.emit("resolver.route", "Matched StackExchange URL", {"handler": "stackexchange"})
        try:
            return await fetch_stackexchange_thread_markdown(url)
        except Exception as e:
            if diagnostics:
                diagnostics.emit(
                    "resolver.error",
                    "StackExchange handler failed",
                    {"handler": "stackexchange", "error": type(e).__name__},
                )
            # Best-effort: return a short Markdown error note (no secrets).
            return f"_Failed to retrieve StackExchange content: {type(e).__name__}_\n\nSource: {url}\n"

    try:
        parse_github_issue_url(url)
    except GitHubIssueError:
        pass
    else:
        if diagnostics:
            diagnostics.emit("resolver.route", "Matched GitHub Issue URL", {"handler": "github_issue"})
        try:
            return await fetch_github_issue_thread_markdown(url)
        except Exception:
            if diagnostics:
                diagnostics.emit(
                    "resolver.fallback",
                    "GitHub Issue handler failed; falling back to HTML",
                    {"handler": "github_issue"},
                )
            # Prefer falling back to HTML loader for resilience (e.g., missing token, rate-limit).
            fallback = await _lazy_load_url_as_markdown()(url, diagnostics=diagnostics)
            if fallback is not None:
                return fallback
            return f"_Failed to retrieve GitHub Issue content._\n\nSource: {url}\n"

    try:
        parse_github_discussion_url(url)
    except GitHubDiscussionError:
        pass
    else:
        if diagnostics:
            diagnostics.emit("resolver.route", "Matched GitHub Discussion URL", {"handler": "github_discussion"})
        try:
            return await fetch_github_discussion_thread_markdown(url)
        except Exception:
            if diagnostics:
                diagnostics.emit(
                    "resolver.fallback",
                    "GitHub Discussion handler failed; falling back to HTML",
                    {"handler": "github_discussion"},
                )
            fallback = await _lazy_load_url_as_markdown()(url, diagnostics=diagnostics)
            if fallback is not None:
                return fallback
            return f"_Failed to retrieve GitHub Discussion content._\n\nSource: {url}\n"

    try:
        parse_wikipedia_url(url)
    except WikipediaError:
        pass
    else:
        if diagnostics:
            diagnostics.emit("resolver.route", "Matched Wikipedia URL", {"handler": "wikipedia"})
        try:
            return await fetch_wikipedia_article_markdown(url)
        except Exception:
            if diagnostics:
                diagnostics.emit(
                    "resolver.fallback",
                    "Wikipedia handler failed; falling back to HTML",
                    {"handler": "wikipedia"},
                )
            fallback = await _lazy_load_url_as_markdown()(url, diagnostics=diagnostics)
            if fallback is not None:
                return fallback
            return f"_Failed to retrieve Wikipedia content._\n\nSource: {url}\n"

    try:
        parse_arxiv_url(url)
    except ArxivError:
        pass
    else:
        if diagnostics:
            diagnostics.emit("resolver.route", "Matched arXiv URL", {"handler": "arxiv"})
        try:
            return await fetch_arxiv_paper_markdown(url)
        except Exception as e:
            if diagnostics:
                diagnostics.emit(
                    "resolver.error",
                    "arXiv handler failed",
                    {"handler": "arxiv", "error": type(e).__name__},
                )
            # arXiv is PDF-based and the universal HTML loader intentionally skips PDFs, so
            # we return a short Markdown error rather than falling back.
            return f"_Failed to retrieve arXiv content: {type(e).__name__}_\n\nSource: {url}\n"

    if diagnostics:
        diagnostics.emit("resolver.route", "Falling back to universal HTML", {"handler": "universal_html"})
    return await _lazy_load_url_as_markdown()(url, diagnostics=diagnostics)
