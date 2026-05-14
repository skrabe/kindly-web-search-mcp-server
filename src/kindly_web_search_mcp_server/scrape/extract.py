from __future__ import annotations

import html as _html
import re


def _strip_tags_keep_text(raw_html: str) -> str:
    cleaned = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw_html or "")
    cleaned = re.sub(r"(?i)<br\s*/?>", "\n", cleaned)
    cleaned = re.sub(r"(?i)</p\s*>", "\n\n", cleaned)
    cleaned = re.sub(r"(?i)</div\s*>", "\n\n", cleaned)
    cleaned = re.sub(r"(?i)</li\s*>", "\n", cleaned)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    cleaned = _html.unescape(cleaned)
    cleaned = re.sub(r"[ \t\r\f\v]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _simple_html_to_markdown(raw_html: str) -> str:
    """
    Tiny zero-dependency HTML→Markdown fallback.

    Used only when bs4/markdownify failed to import. Output is "good enough"
    plain text with ATX headings.
    """
    h = raw_html or ""
    for level in range(1, 7):
        pattern = rf"(?is)<h{level}[^>]*>(.*?)</h{level}>"
        repl = lambda m, lvl=level: ("\n" + ("#" * lvl) + " " + _strip_tags_keep_text(m.group(1)) + "\n\n")
        h = re.sub(pattern, repl, h)
    h = re.sub(r"(?is)<li[^>]*>(.*?)</li>", lambda m: f"- {_strip_tags_keep_text(m.group(1))}\n", h)
    h = re.sub(r"(?is)<p[^>]*>(.*?)</p>", lambda m: f"{_strip_tags_keep_text(m.group(1))}\n\n", h)
    return _strip_tags_keep_text(h)


def _bs4_markdownify_fallback(html: str) -> str:
    try:
        from bs4 import BeautifulSoup  # type: ignore
        from markdownify import markdownify as md  # type: ignore
    except Exception:
        return _simple_html_to_markdown(html)

    soup = BeautifulSoup(html, "html.parser")
    for element in soup(["script", "style", "header", "footer", "nav", "aside"]):
        element.decompose()
    main_content = soup.find("main") or soup.find("article") or soup.find("body")
    if main_content:
        return md(str(main_content), heading_style="ATX", strip=["a", "assets"])
    return "Could not extract main content."


def extract_content_as_markdown(html: str) -> str:
    """
    Extracts main content from HTML and converts it to Markdown.

    Imports trafilatura/bs4/markdownify lazily (first call only) so that
    importing this module is cheap. The transitive trafilatura→lxml→babel
    chain is ~50 MB resident; deferring it speeds up server boot when the
    universal HTML loader is never reached.
    """
    try:
        import trafilatura  # type: ignore
    except Exception:
        trafilatura = None  # type: ignore

    if trafilatura is not None:
        result = trafilatura.extract(
            html,
            output_format="markdown",
            include_links=True,
            include_images=False,
            include_tables=True,
        )
        if result:
            return result

    return _bs4_markdownify_fallback(html)
