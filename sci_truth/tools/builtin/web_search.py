"""
sci_truth.tools.builtin.web_search — 通用 Web 搜索工具（快速版）
=============================================================
DuckDuckGo + Bing 回退，超时 8 秒/每个引擎。
"""
from typing import Any, Dict, List
import logging
import re
import urllib.parse

import aiohttp

from ..base import BaseTool

logger = logging.getLogger("sci_truth.tool.web")

TIMEOUT_SEC = 8   # 每个搜索引擎超时（原15秒 → 8秒）


class WebSearchTool(BaseTool):
    """Web 通用搜索（快速版）"""

    name: str = "web_search"
    description: str = (
        "在互联网上搜索相关信息。"
        "\n\n参数: query (str); max_results (int), 默认6"
    )

    async def execute(self, **kwargs) -> Dict[str, Any]:
        query = kwargs.get("query", "") or kwargs.get("claim", "") or kwargs.get("text", "")
        max_results = int(kwargs.get("max_results", 6))

        if not query:
            return {"source": "web", "source_label": "Web",
                    "count": 0, "results": [], "error": "未提供查询"}

        results = []

        # 只用 DuckDuckGo（最快）
        try:
            results = await self._ddg_search(query, max_results)
            logger.info("[Web] DDG '%s' → %d 条", query[:40], len(results))
        except Exception as e:
            logger.warning("[Web] DDG 失败: %s", e)

        # DDG 完全失败时才尝试 Bing
        if not results:
            try:
                results = await self._bing_search(query, max_results)
                logger.info("[Web] Bing '%s' → %d 条", query[:40], len(results))
            except Exception:
                pass

        return {
            "source": "web", "source_label": "Web",
            "count": len(results), "results": results,
        }

    async def _ddg_search(self, query: str, max_results: int) -> List[Dict]:
        """DuckDuckGo HTML 版搜索（8 秒超时）。"""
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        }
        timeout = aiohttp.ClientTimeout(total=TIMEOUT_SEC)

        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query, "kl": "cn-zh"},
                headers=headers,
            ) as resp:
                text = await resp.text()

        return self._parse_ddg(text, max_results)

    async def _bing_search(self, query: str, max_results: int) -> List[Dict]:
        """Bing 回退搜索（8 秒超时）。"""
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        }
        timeout = aiohttp.ClientTimeout(total=TIMEOUT_SEC)

        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(
                "https://www.bing.com/search",
                params={"q": query, "setlang": "zh-Hans"},
                headers=headers,
            ) as resp:
                text = await resp.text()

        return self._parse_bing(text, max_results)

    # ── HTML 解析 ──

    @staticmethod
    def _parse_ddg(html: str, max_results: int) -> List[Dict]:
        results = []
        blocks = re.findall(
            r'<div[^>]*class="[^"]*result[^"]*"[^>]*>(.*?)</div>\s*(?=<div|$)',
            html, re.DOTALL | re.IGNORECASE,
        )
        for block in blocks[:max_results]:
            m = re.search(
                r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]*)"[^>]*>(.*?)</a>',
                block, re.DOTALL,
            )
            if not m:
                continue
            raw_url, title_raw = m.group(1), m.group(2)
            title = re.sub(r'<[^>]+>', '', title_raw).strip()
            if not title:
                continue
            url = WebSearchTool._resolve_url(raw_url)

            sm = re.search(r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>', block, re.DOTALL)
            snippet = re.sub(r'<[^>]+>', '', sm.group(1)).strip() if sm else ""

            results.append({"title": title, "url": url, "snippet": snippet})
        return results

    @staticmethod
    def _parse_bing(html: str, max_results: int) -> List[Dict]:
        results = []
        blocks = re.findall(
            r'<li[^>]*class="[^"]*b_algo[^"]*"[^>]*>(.*?)</li>',
            html, re.DOTALL | re.IGNORECASE,
        )
        for block in blocks[:max_results]:
            m = re.search(r'<h2><a[^>]*href="(https?://[^"]*)"[^>]*>(.*?)</a></h2>', block, re.DOTALL)
            if not m:
                continue
            url, title_raw = m.group(1), m.group(2)
            title = re.sub(r'<[^>]+>', '', title_raw).strip()
            if not title:
                continue
            sm = re.search(r'<p[^>]*>(.*?)</p>', block, re.DOTALL)
            snippet = re.sub(r'<[^>]+>', '', sm.group(1)).strip()[:300] if sm else ""
            results.append({"title": title, "url": url, "snippet": snippet})
        return results

    @staticmethod
    def _resolve_url(url: str) -> str:
        if "duckduckgo.com" in url and "udg=" in url:
            parsed = urllib.parse.urlparse(url)
            params = urllib.parse.parse_qs(parsed.query)
            if "udg" in params:
                try:
                    return urllib.parse.unquote(params["udg"][0])
                except Exception:
                    pass
        return url
