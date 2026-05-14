from __future__ import annotations

import sys
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class TestUniversalHtmlLoader(unittest.IsolatedAsyncioTestCase):
    async def test_pdf_url_returns_none(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import load_url_as_markdown

        out = await load_url_as_markdown("https://example.com/file.pdf")
        self.assertIsNone(out)

    async def test_default_total_timeout_is_60(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import (
            UniversalHtmlLoaderConfig,
        )

        config = UniversalHtmlLoaderConfig()
        self.assertEqual(config.total_timeout_seconds, 60.0)

    async def test_converts_html_to_markdown(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import load_url_as_markdown

        html = "<html><body><main><h1>Title</h1><p>Hello world</p></main></body></html>"

        with patch(
            "kindly_web_search_mcp_server.scrape.universal_html.fetch_html_via_lightpanda",
            new_callable=AsyncMock,
        ) as mock_fetch:
            mock_fetch.return_value = html
            out = await load_url_as_markdown("https://example.com")

        self.assertIsInstance(out, str)
        self.assertIn("Title", out)
        self.assertIn("Hello world", out)

    async def test_fetch_html_spawns_lightpanda_subprocess(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import fetch_html_via_lightpanda

        class _FakeProc:
            returncode = 0

            async def communicate(self):
                return b"<html><body><p>ok</p></body></html>", b"some stderr"

        with patch(
            "kindly_web_search_mcp_server.scrape.universal_html._resolve_lightpanda_binary",
            return_value="/usr/local/bin/lightpanda",
        ), patch(
            "kindly_web_search_mcp_server.scrape.universal_html.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
        ) as mock_spawn:
            mock_spawn.return_value = _FakeProc()
            html = await fetch_html_via_lightpanda("https://example.com")

        self.assertIn("ok", html)
        self.assertTrue(mock_spawn.called)
        args, _kwargs = mock_spawn.call_args
        self.assertEqual(args[0], "/usr/local/bin/lightpanda")
        self.assertIn("fetch", args)
        self.assertIn("--dump", args)
        self.assertIn("html", args)
        self.assertIn("--user-agent", args)
        self.assertIn("https://example.com", args)

    async def test_fetch_html_uses_explicit_path_env(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import fetch_html_via_lightpanda

        class _FakeProc:
            returncode = 0

            async def communicate(self):
                return b"<html></html>", b""

        with patch.dict(
            "os.environ",
            {"KINDLY_LIGHTPANDA_PATH": "/usr/local/bin/lightpanda"},
            clear=False,
        ), patch(
            "os.path.isfile", return_value=True
        ), patch(
            "kindly_web_search_mcp_server.scrape.universal_html.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
        ) as mock_spawn:
            mock_spawn.return_value = _FakeProc()
            await fetch_html_via_lightpanda("https://example.com")

        args, _kwargs = mock_spawn.call_args
        self.assertEqual(args[0], "/usr/local/bin/lightpanda")

    async def test_fetch_html_raises_when_binary_missing(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import fetch_html_via_lightpanda

        with patch(
            "kindly_web_search_mcp_server.scrape.universal_html._resolve_lightpanda_binary",
            return_value=None,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                await fetch_html_via_lightpanda("https://example.com")

        self.assertIn("lightpanda", str(ctx.exception).lower())

    async def test_fetch_html_propagates_nonzero_exit(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import fetch_html_via_lightpanda

        class _FakeProc:
            returncode = 2

            async def communicate(self):
                return b"", b"boom"

        with patch(
            "kindly_web_search_mcp_server.scrape.universal_html._resolve_lightpanda_binary",
            return_value="/usr/local/bin/lightpanda",
        ), patch(
            "kindly_web_search_mcp_server.scrape.universal_html.asyncio.create_subprocess_exec",
            new_callable=AsyncMock,
        ) as mock_spawn:
            mock_spawn.return_value = _FakeProc()
            with self.assertRaises(RuntimeError) as ctx:
                await fetch_html_via_lightpanda("https://example.com")

        self.assertIn("exit=2", str(ctx.exception))
        self.assertIn("boom", str(ctx.exception))


class TestJinaWeakExtractionHeuristic(unittest.TestCase):
    def test_none_is_weak(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import _extraction_looks_weak
        self.assertTrue(_extraction_looks_weak(None))
        self.assertTrue(_extraction_looks_weak(""))
        self.assertTrue(_extraction_looks_weak("   "))

    def test_short_is_weak(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import _extraction_looks_weak
        self.assertTrue(_extraction_looks_weak("Sorry."))
        self.assertTrue(_extraction_looks_weak("a" * 200))

    def test_failure_placeholder_is_weak(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import _extraction_looks_weak
        self.assertTrue(_extraction_looks_weak(
            "_Failed to retrieve page content: TimeoutError_\n\nSource: https://x.com\n"
        ))

    def test_could_not_extract_placeholder_is_weak(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import _extraction_looks_weak
        self.assertTrue(_extraction_looks_weak(
            "_Could not extract main content._\n\nSource: https://x.com\n"
        ))

    def test_short_with_waf_marker_is_weak(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import _extraction_looks_weak
        self.assertTrue(_extraction_looks_weak(
            "Just a moment...\nVerify you are human to continue."
        ))

    def test_long_real_content_is_strong(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import _extraction_looks_weak
        # Long body, no WAF markers -> strong.
        self.assertFalse(_extraction_looks_weak("Real article content. " * 200))

    def test_long_content_mentioning_captcha_is_still_strong(self) -> None:
        from kindly_web_search_mcp_server.scrape.universal_html import _extraction_looks_weak
        # Long article that happens to discuss captchas in body text shouldn't trigger.
        body = "How CAPTCHA systems work and their history. " * 200
        self.assertFalse(_extraction_looks_weak(body))


class TestJinaFetch(unittest.IsolatedAsyncioTestCase):
    async def test_jina_fetch_calls_curl_with_url_prefix(self) -> None:
        from unittest.mock import AsyncMock, patch
        from kindly_web_search_mcp_server.scrape.universal_html import _fetch_via_jina

        captured: dict = {}

        class _FakeProc:
            returncode = 0
            async def communicate(self):
                return b"# Real Markdown\n\nLots of content here.\n" * 20, b""

        async def _fake_spawn(*argv, **kw):
            captured["argv"] = list(argv)
            return _FakeProc()

        with patch(
            "kindly_web_search_mcp_server.scrape.universal_html.shutil.which",
            return_value="/usr/bin/curl",
        ), patch(
            "kindly_web_search_mcp_server.scrape.universal_html.asyncio.create_subprocess_exec",
            new=AsyncMock(side_effect=_fake_spawn),
        ):
            md = await _fetch_via_jina(
                "https://news.ycombinator.com/item?id=1",
                timeout_seconds=10,
                diagnostics=None,
            )

        self.assertIn("# Real Markdown", md)
        self.assertEqual(captured["argv"][0], "curl")
        self.assertEqual(captured["argv"][-1], "https://r.jina.ai/https://news.ycombinator.com/item?id=1")
        self.assertNotIn("Authorization: Bearer", " ".join(captured["argv"]))

    async def test_jina_fetch_includes_api_key_header_when_set(self) -> None:
        import os as _os
        from unittest.mock import AsyncMock, patch
        from kindly_web_search_mcp_server.scrape.universal_html import _fetch_via_jina

        captured: dict = {}

        class _FakeProc:
            returncode = 0
            async def communicate(self):
                return b"# OK\n", b""

        async def _fake_spawn(*argv, **kw):
            captured["argv"] = list(argv)
            return _FakeProc()

        with patch.dict(_os.environ, {"KINDLY_JINA_API_KEY": "jina_xxx_secret"}, clear=False), patch(
            "kindly_web_search_mcp_server.scrape.universal_html.shutil.which",
            return_value="/usr/bin/curl",
        ), patch(
            "kindly_web_search_mcp_server.scrape.universal_html.asyncio.create_subprocess_exec",
            new=AsyncMock(side_effect=_fake_spawn),
        ):
            await _fetch_via_jina("https://x", timeout_seconds=5, diagnostics=None)

        joined = " ".join(captured["argv"])
        self.assertIn("Authorization: Bearer jina_xxx_secret", joined)


class TestJinaIntegrationInLoader(unittest.IsolatedAsyncioTestCase):
    async def test_strong_extraction_does_not_call_jina(self) -> None:
        from unittest.mock import AsyncMock, patch
        from kindly_web_search_mcp_server.scrape.universal_html import load_url_as_markdown

        long_html = "<html><body><main><h1>T</h1>" + "<p>Real content here.</p>" * 200 + "</main></body></html>"

        with patch(
            "kindly_web_search_mcp_server.scrape.universal_html.fetch_html_via_lightpanda",
            new=AsyncMock(return_value=long_html),
        ), patch(
            "kindly_web_search_mcp_server.scrape.universal_html._fetch_via_jina",
            new=AsyncMock(),
        ) as mock_jina:
            md = await load_url_as_markdown("https://example.com")

        self.assertIsNotNone(md)
        self.assertIn("Real content here", md)
        mock_jina.assert_not_called()

    async def test_weak_extraction_triggers_jina_and_uses_its_result(self) -> None:
        from unittest.mock import AsyncMock, patch
        from kindly_web_search_mcp_server.scrape.universal_html import load_url_as_markdown

        # Lightpanda returns minimal HTML that will extract poorly.
        thin_html = "<html><body>Just a moment...</body></html>"

        with patch(
            "kindly_web_search_mcp_server.scrape.universal_html.fetch_html_via_lightpanda",
            new=AsyncMock(return_value=thin_html),
        ), patch(
            "kindly_web_search_mcp_server.scrape.universal_html._fetch_via_jina",
            new=AsyncMock(return_value="# From Jina\n\n" + ("Real article body. " * 50)),
        ) as mock_jina:
            md = await load_url_as_markdown("https://quora.com/q")

        self.assertIn("From Jina", md)
        self.assertIn("Real article body", md)
        mock_jina.assert_called_once()

    async def test_lightpanda_failure_then_jina_recovers(self) -> None:
        from unittest.mock import AsyncMock, patch
        from kindly_web_search_mcp_server.scrape.universal_html import load_url_as_markdown

        with patch(
            "kindly_web_search_mcp_server.scrape.universal_html.fetch_html_via_lightpanda",
            new=AsyncMock(side_effect=RuntimeError("lightpanda fetch failed")),
        ), patch(
            "kindly_web_search_mcp_server.scrape.universal_html._fetch_via_jina",
            new=AsyncMock(return_value="# Saved by Jina\n\n" + ("Body text. " * 60)),
        ):
            md = await load_url_as_markdown("https://x.com/something")

        self.assertIn("Saved by Jina", md)

    async def test_jina_disabled_returns_lightpanda_weak_result(self) -> None:
        import os as _os
        from unittest.mock import AsyncMock, patch
        from kindly_web_search_mcp_server.scrape.universal_html import load_url_as_markdown

        with patch.dict(_os.environ, {"KINDLY_JINA_FALLBACK_ENABLED": "0"}, clear=False), patch(
            "kindly_web_search_mcp_server.scrape.universal_html.fetch_html_via_lightpanda",
            new=AsyncMock(return_value="<html><body>tiny</body></html>"),
        ), patch(
            "kindly_web_search_mcp_server.scrape.universal_html._fetch_via_jina",
            new=AsyncMock(),
        ) as mock_jina:
            md = await load_url_as_markdown("https://x")

        mock_jina.assert_not_called()
        self.assertIsNotNone(md)

    async def test_jina_returns_garbage_falls_back_to_lightpanda(self) -> None:
        from unittest.mock import AsyncMock, patch
        from kindly_web_search_mcp_server.scrape.universal_html import load_url_as_markdown

        thin_html = "<html><body><main>Tiny but real.</main></body></html>"

        with patch(
            "kindly_web_search_mcp_server.scrape.universal_html.fetch_html_via_lightpanda",
            new=AsyncMock(return_value=thin_html),
        ), patch(
            "kindly_web_search_mcp_server.scrape.universal_html._fetch_via_jina",
            new=AsyncMock(return_value="Warning: Target URL returned error 403: Forbidden"),
        ):
            md = await load_url_as_markdown("https://x")

        # Jina was useless; we keep lightpanda's (weak but real) extraction.
        self.assertIsNotNone(md)
        self.assertNotIn("Target URL returned error", md)


if __name__ == "__main__":
    unittest.main()
