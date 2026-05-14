from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class TestRedditUrlParsing(unittest.TestCase):
    def test_parse_full_permalink(self) -> None:
        from kindly_web_search_mcp_server.content.reddit import parse_reddit_url

        target = parse_reddit_url(
            "https://www.reddit.com/r/MachineLearning/comments/hzov3n/d_the_gpt3_architecture_on_a_napkin/"
        )
        self.assertEqual(target.subreddit, "MachineLearning")
        self.assertEqual(target.post_id, "hzov3n")
        self.assertIn("/r/MachineLearning/comments/hzov3n.json", target.json_url)

    def test_parse_old_subdomain(self) -> None:
        from kindly_web_search_mcp_server.content.reddit import parse_reddit_url

        target = parse_reddit_url(
            "https://old.reddit.com/r/Python/comments/abcdef"
        )
        self.assertEqual(target.subreddit, "Python")
        self.assertEqual(target.post_id, "abcdef")

    def test_parse_no_slug_trailing_slash(self) -> None:
        from kindly_web_search_mcp_server.content.reddit import parse_reddit_url

        target = parse_reddit_url(
            "https://www.reddit.com/r/Python/comments/abcdef/"
        )
        self.assertEqual(target.post_id, "abcdef")

    def test_parse_no_subreddit_in_path(self) -> None:
        from kindly_web_search_mcp_server.content.reddit import parse_reddit_url

        target = parse_reddit_url("https://www.reddit.com/comments/xyz123")
        self.assertIsNone(target.subreddit)
        self.assertEqual(target.post_id, "xyz123")
        self.assertIn("/comments/xyz123.json", target.json_url)
        self.assertNotIn("/r/", target.json_url)

    def test_parse_redd_it_short_link(self) -> None:
        from kindly_web_search_mcp_server.content.reddit import parse_reddit_url

        target = parse_reddit_url("https://redd.it/hzov3n")
        self.assertIsNone(target.subreddit)
        self.assertEqual(target.post_id, "hzov3n")

    def test_rejects_non_reddit(self) -> None:
        from kindly_web_search_mcp_server.content.reddit import parse_reddit_url, RedditError

        with self.assertRaises(RedditError):
            parse_reddit_url("https://github.com/owner/repo")
        with self.assertRaises(RedditError):
            parse_reddit_url("https://www.reddit.com/r/Python/")

    def test_rejects_invalid_short_link(self) -> None:
        from kindly_web_search_mcp_server.content.reddit import parse_reddit_url, RedditError

        with self.assertRaises(RedditError):
            parse_reddit_url("https://redd.it/")


class TestRedditMarkdownRendering(unittest.TestCase):
    def _payload(self) -> list[dict]:
        return [
            {
                "kind": "Listing",
                "data": {
                    "children": [
                        {
                            "kind": "t3",
                            "data": {
                                "title": "Hello world",
                                "selftext": "This is the body.\n\nWith two paragraphs.",
                                "is_self": True,
                                "author": "alice",
                                "subreddit": "test",
                                "score": 1234,
                                "num_comments": 2,
                                "created_utc": 1_700_000_000,
                                "link_flair_text": "Discussion",
                                "permalink": "/r/test/comments/abc/hello_world/",
                            },
                        }
                    ]
                },
            },
            {
                "kind": "Listing",
                "data": {
                    "children": [
                        {
                            "kind": "t1",
                            "data": {
                                "author": "bob",
                                "body": "Top comment text",
                                "score": 50,
                                "replies": {
                                    "kind": "Listing",
                                    "data": {
                                        "children": [
                                            {
                                                "kind": "t1",
                                                "data": {
                                                    "author": "carol",
                                                    "body": "Reply to bob",
                                                    "score": 5,
                                                    "replies": "",
                                                },
                                            }
                                        ]
                                    },
                                },
                            },
                        },
                        {
                            "kind": "t1",
                            "data": {
                                "author": "dave",
                                "body": "[deleted]",
                                "score": -2,
                            },
                        },
                    ]
                },
            },
        ]

    def test_renders_post_and_comments(self) -> None:
        from kindly_web_search_mcp_server.content.reddit import render_thread_markdown

        md = render_thread_markdown(self._payload(), max_comments=10)
        self.assertIn("# Hello world", md)
        self.assertIn("**r/test**", md)
        self.assertIn("u/alice", md)
        self.assertIn("[Discussion]", md)
        self.assertIn("This is the body.", md)
        self.assertIn("With two paragraphs.", md)
        self.assertIn("## Top comments", md)
        self.assertIn("u/bob", md)
        self.assertIn("Top comment text", md)
        self.assertIn("u/carol", md)
        self.assertIn("Reply to bob", md)
        self.assertNotIn("u/dave", md)  # [deleted] dropped
        self.assertIn("Source: https://www.reddit.com/r/test/comments/abc/hello_world/", md)

    def test_link_post_includes_external_url(self) -> None:
        from kindly_web_search_mcp_server.content.reddit import render_thread_markdown

        payload = self._payload()
        payload[0]["data"]["children"][0]["data"].update(
            {"is_self": False, "url": "https://example.com/article", "selftext": ""}
        )
        md = render_thread_markdown(payload, max_comments=10)
        self.assertIn("**Link**: https://example.com/article", md)


class TestRedditCurlInvocation(unittest.TestCase):
    def test_socks5_proxy_uses_socks5_hostname_flag(self) -> None:
        from kindly_web_search_mcp_server.content.reddit import _build_curl_argv

        argv = _build_curl_argv(
            url="https://www.reddit.com/r/s/comments/abc.json",
            user_agent="ua",
            proxy="socks5://127.0.0.1:40000",
            timeout_seconds=20,
        )
        self.assertIn("--socks5-hostname", argv)
        self.assertIn("127.0.0.1:40000", argv)
        self.assertNotIn("--proxy", argv)
        self.assertEqual(argv[0], "curl")
        self.assertEqual(argv[-1], "https://www.reddit.com/r/s/comments/abc.json")

    def test_socks5h_proxy_also_uses_socks5_hostname_flag(self) -> None:
        from kindly_web_search_mcp_server.content.reddit import _build_curl_argv

        argv = _build_curl_argv(
            url="https://x", user_agent="ua",
            proxy="socks5h://1.2.3.4:9999", timeout_seconds=10,
        )
        self.assertIn("--socks5-hostname", argv)
        self.assertIn("1.2.3.4:9999", argv)

    def test_http_proxy_uses_proxy_flag(self) -> None:
        from kindly_web_search_mcp_server.content.reddit import _build_curl_argv

        argv = _build_curl_argv(
            url="https://x", user_agent="ua",
            proxy="http://proxy.example:8080", timeout_seconds=10,
        )
        self.assertIn("--proxy", argv)
        self.assertIn("http://proxy.example:8080", argv)

    def test_no_proxy_omits_proxy_flags(self) -> None:
        from kindly_web_search_mcp_server.content.reddit import _build_curl_argv

        argv = _build_curl_argv(
            url="https://x", user_agent="ua", proxy=None, timeout_seconds=10,
        )
        self.assertNotIn("--proxy", argv)
        self.assertNotIn("--socks5-hostname", argv)


class TestRedditEndToEnd(unittest.IsolatedAsyncioTestCase):
    async def test_fetch_reddit_uses_proxy_env_via_curl(self) -> None:
        import json as _json
        from unittest.mock import AsyncMock, patch
        from kindly_web_search_mcp_server.content.reddit import fetch_reddit_thread_markdown

        sample_payload = [
            {"kind": "Listing", "data": {"children": [{"kind": "t3", "data": {
                "title": "T", "selftext": "B", "is_self": True, "author": "a",
                "subreddit": "s", "score": 1, "num_comments": 0, "created_utc": 0,
                "permalink": "/r/s/comments/abc/t/",
            }}]}},
            {"kind": "Listing", "data": {"children": []}},
        ]

        captured: dict = {}

        class _FakeProc:
            returncode = 0
            async def communicate(self):
                return _json.dumps(sample_payload).encode(), b""

        async def _fake_spawn(*argv, **kwargs):
            captured["argv"] = list(argv)
            return _FakeProc()

        with patch.dict(os.environ, {"KINDLY_REDDIT_PROXY_URL": "socks5://1.2.3.4:9999"}, clear=False), patch(
            "kindly_web_search_mcp_server.content.reddit.shutil.which", return_value="/usr/bin/curl"
        ), patch(
            "kindly_web_search_mcp_server.content.reddit.asyncio.create_subprocess_exec",
            new=AsyncMock(side_effect=_fake_spawn),
        ):
            md = await fetch_reddit_thread_markdown("https://www.reddit.com/r/s/comments/abc/t/")

        self.assertIn("--socks5-hostname", captured["argv"])
        self.assertIn("1.2.3.4:9999", captured["argv"])
        self.assertIn("# T", md)


if __name__ == "__main__":
    unittest.main()
