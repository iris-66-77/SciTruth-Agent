"""
sci_truth.tools.builtin.myth_database — 辟谣库查询工具（自含版）
=========================================================
完全本地 JSON 查询，零网络依赖，~1ms 响应。
"""
from typing import Any, Dict, List, Optional
import json
import logging
from pathlib import Path

from ..base import BaseTool

logger = logging.getLogger("sci_truth.tool.myth")

# 数据文件路径：项目根目录/data/local_myths.json
_DATA_FILE = Path(__file__).resolve().parent.parent.parent.parent / "data" / "local_myths.json"

# 缓存（进程级，避免每次读文件）
_cache: Optional[List[Dict[str, Any]]] = None


class MythDatabaseTool(BaseTool):
    """权威辟谣数据库查询（纯本地，极快）"""

    name: str = "myth_database"
    description: str = (
        "查询本地权威辟谣数据库。"
        "\n\n参数: query / claim (str)"
    )

    async def execute(self, **kwargs) -> Dict[str, Any]:
        query = kwargs.get("query", "") or kwargs.get("claim", "") or kwargs.get("text", "")

        if not query:
            return {"source": "myth_database", "source_label": "权威辟谣库",
                    "count": 0, "results": [], "is_known_myth": False,
                    "exact_match": None}

        try:
            myths = _load_myths()
            results, exact = self._search(myths, query)

            return {
                "source": "myth_database", "source_label": "权威辟谣库",
                "count": len(results), "results": results,
                "exact_match": exact, "is_known_myth": len(results) > 0,
            }
        except Exception as e:
            logger.error("[MythDB] 查询失败: %s", e)
            return {"source": "myth_database", "source_label": "权威辟谣库",
                    "count": 0, "results": [], "is_known_myth": False,
                    "error": str(e)}

    @staticmethod
    def _search(myths: List[Dict], query: str):
        """搜索匹配的谣言条目。返回 (结果列表, 精确匹配项)。"""
        q = query.lower()
        exact_match = None
        results = []

        for myth in myths:
            claim = myth.get("claim", "").lower()

            # 精确匹配
            if claim == q:
                exact_match = myth
                results.append({**myth, "_match_type": "exact"})
                continue

            # 包含匹配
            if q in claim or claim in q:
                results.append({**myth, "_match_type": "contains"})
                continue

            # 关键词重叠
            for kw in ["维生素", "预防", "治疗", "新冠", "病毒", "5G",
                        "疫苗", "美白", "柠檬", "烟酰胺", "鲸鱼"]:
                if kw in q and kw in claim:
                    results.append({**myth, "_match_type": "keyword"})
                    break

        # 按匹配质量排序
        order = {"exact": 0, "contains": 1, "keyword": 2}
        results.sort(key=lambda x: order.get(x.pop("_match_type", "keyword"), 99))

        return results, exact_match


def _load_myths() -> List[Dict[str, Any]]:
    """加载并缓存谣言数据。"""
    global _cache
    if _cache is not None:
        return _cache

    if not _DATA_FILE.exists():
        logger.warning("[MythDB] 数据文件不存在: %s", _DATA_FILE)
        _cache = []
        return _cache

    try:
        with open(_DATA_FILE, "r", encoding="utf-8") as f:
            _cache = json.load(f)
        logger.info("[MythDB] 加载 %d 条记录", len(_cache))
    except Exception as e:
        logger.error("[MythDB] 加载失败: %s", e)
        _cache = []

    return _cache
