"""
sci_truth.tools.builtin.wikipedia_search — 维基百科检索工具（快速版）
==============================================================
使用 Wikipedia API + jieba 实体提取，超时 8 秒。
"""
from typing import Any, Dict, List
import logging
import re

import aiohttp
import jieba.posseg as pseg

from ..base import BaseTool

logger = logging.getLogger("sci_truth.tool.wiki")

TIMEOUT_SEC = 8
API_URL = "https://zh.wikipedia.org/w/api.php"
FILTER_TITLES = ["回文", "豆腐", "生鱼片", "花枝娘", "迷因", "meme",
                  "搞笑", "娱乐", "动漫", "歌曲", "电影", "电视剧"]


class WikipediaSearchTool(BaseTool):
    """维基百科知识检索（快速版）"""

    name: str = "wikipedia_search"
    description: str = (
        "搜索维基百科获取背景知识。"
        "\n\n参数: query / claim (str)"
    )

    async def execute(self, **kwargs) -> Dict[str, Any]:
        query = kwargs.get("query", "") or kwargs.get("claim", "") or kwargs.get("text", "")

        if not query:
            return {"source": "wikipedia", "source_label": "Wikipedia",
                    "count": 0, "results": [], "error": "未提供查询"}

        try:
            results = await self._search(query)
            logger.info("[Wiki] '%s' → %d 条", query[:40], len(results))
            return {
                "source": "wikipedia", "source_label": "Wikipedia",
                "count": len(results), "results": results,
            }
        except Exception as e:
            logger.error("[Wiki] 搜索失败: %s", e)
            return {"source": "wikipedia", "source_label": "Wikipedia",
                    "count": 0, "results": [], "error": str(e)}

    async def _search(self, query: str) -> List[Dict]:
        """用 jieba 提取实体 → 搜索 Wikipedia API。"""
        entities = self._extract_entities(query)
        if not entities:
            return []

        timeout = aiohttp.ClientTimeout(total=TIMEOUT_SEC)
        headers = {"User-Agent": "SciTruthAgent/1.0"}

        all_results = []
        seen_titles = set()

        async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
            for entity in entities[:3]:  # 最多搜3个实体
                try:
                    params = {
                        "action": "query", "list": "search",
                        "srsearch": entity, "format": "json",
                        "srlimit": 3, "srprop": "snippet", "srwhat": "title",
                    }
                    async with session.get(API_URL, params=params) as resp:
                        data = await resp.json()

                    for item in data.get("query", {}).get("search", []):
                        title = item.get("title", "")
                        if title in seen_titles:
                            continue
                        if any(bad in title for bad in FILTER_TITLES):
                            continue
                        seen_titles.add(title)
                        all_results.append({
                            "title": title,
                            "content": item.get("snippet", ""),
                            "url": f"https://zh.wikipedia.org/wiki/{title.replace(' ', '_')}",
                        })
                except Exception as e:
                    logger.debug("[Wiki] 实体 '%s' 搜索失败: %s", entity, e)

        return all_results[:3]

    @staticmethod
    def _extract_entities(text: str) -> List[str]:
        """用 jieba 提取名词实体（≥2字）。"""
        entities = []
        for word, flag in pseg.lcut(text):
            if flag.startswith("n") or flag == "vn":
                if len(word) >= 2 and word not in ("可以", "能够", "可能"):
                    entities.append(word)
        seen = set()
        unique = []
        for e in entities:
            if e not in seen:
                seen.add(e)
                unique.append(e)
        return unique[:3]
