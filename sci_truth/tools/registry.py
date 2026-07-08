"""
sci_truth.tools.registry — 工具注册中心
=========================================
提供工具的动态注册、查找和管理。
Agent 通过 registry 发现和调用工具。
"""
from typing import Dict, List, Optional
import logging

from .base import BaseTool

logger = logging.getLogger("sci_truth.tool")


class ToolRegistry:
    """工具注册中心

    使用方式:
        registry = ToolRegistry()
        registry.register(PubMedSearch())
        registry.register(CNKISearch())

        tool = registry.get("pubmed_search")
        result = await tool.execute(query="vitamin C skin")
    """

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}
        self._categories: Dict[str, List[str]] = {}

    # ── 注册 ──

    def register(self, tool: BaseTool, *, category: str = "general") -> "ToolRegistry":
        """注册一个工具实例"""
        if tool.name in self._tools:
            logger.warning("工具 %s 已存在，将被覆盖", tool.name)

        self._tools[tool.name] = tool
        self._categories.setdefault(category, []).append(tool.name)
        logger.debug("注册工具: %s → %s", category, tool.name)
        return self

    def register_many(self, tools: List[BaseTool], *, category: str = "general") -> "ToolRegistry":
        """批量注册工具"""
        for tool in tools:
            self.register(tool, category=category)
        return self

    def unregister(self, name: str) -> bool:
        """移除工具"""
        if name in self._tools:
            del self._tools[name]
            for cat in self._categories.values():
                if name in cat:
                    cat.remove(name)
            logger.debug("移除工具: %s", name)
            return True
        return False

    # ── 查询 ──

    def get(self, name: str) -> Optional[BaseTool]:
        """按名称获取工具"""
        return self._tools.get(name)

    def get_all(self) -> List[BaseTool]:
        """获取所有工具"""
        return list(self._tools.values())

    def get_by_category(self, category: str) -> List[BaseTool]:
        """按分类获取工具"""
        names = self._categories.get(category, [])
        return [self._tools[n] for n in names if n in self._tools]

    def list_names(self) -> List[str]:
        """列出所有工具名称"""
        return list(self._tools.keys())

    def list_categories(self) -> List[str]:
        """列出所有分类"""
        return list(self._categories.keys())

    # ── 工具描述 ──

    def to_function_schemas(self) -> List[dict]:
        """导出所有工具的 function calling schema"""
        return [t.to_schema() for t in self._tools.values()]

    def describe(self) -> str:
        """生成工具列表描述（供 LLM 理解可用工具）"""
        lines = []
        for tool in self._tools.values():
            lines.append(f"  - {tool.name}: {tool.description}")
        return "\n".join(lines) if lines else "  (无已注册工具)"

    # ── 特殊方法 ──

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __getitem__(self, name: str) -> BaseTool:
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"工具 {name} 未注册")
        return tool

    def __len__(self) -> int:
        return len(self._tools)

    def __repr__(self) -> str:
        cats = {c: len(ts) for c, ts in self._categories.items() if ts}
        cat_str = ", ".join(f"{c}:{n}" for c, n in cats.items())
        return f"<ToolRegistry: {len(self._tools)} tools [{cat_str}]>"
