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


if __name__ == "__main__":
    unittest.main()
