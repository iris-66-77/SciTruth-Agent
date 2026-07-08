"""
sci_truth.tools.chain — 工具链管理
====================================
支持串行/并行执行多个工具，像管道一样编排工具调用。
"""
from typing import Any, Dict, List, Optional, Callable, Awaitable
from dataclasses import dataclass, field
import asyncio
import logging

from .base import BaseTool

logger = logging.getLogger("sci_truth.tool")


@dataclass
class ToolStep:
    """工具链中的单个步骤"""
    tool: BaseTool
    params: Dict[str, Any] = field(default_factory=dict)
    depends_on: Optional[List[str]] = None  # 依赖之前步骤的输出
    on_success: Optional[Callable[[Any], Any]] = None
    on_failure: Optional[Callable[[Exception], Any]] = None


class ToolChain:
    """工具链 — 有序执行多个工具"""

    def __init__(self, name: str = "chain"):
        self.name = name
        self.steps: List[ToolStep] = []
        self._results: Dict[str, Any] = {}
        self._errors: Dict[str, Exception] = {}

    def add(
        self,
        tool: BaseTool,
        params: Optional[Dict[str, Any]] = None,
        *,
        depends_on: Optional[List[str]] = None,
        on_success: Optional[Callable[[Any], Any]] = None,
        on_failure: Optional[Callable[[Exception], Any]] = None,
    ) -> "ToolChain":
        """添加一个步骤"""
        self.steps.append(ToolStep(
            tool=tool,
            params=params or {},
            depends_on=depends_on,
            on_success=on_success,
            on_failure=on_failure,
        ))
        return self

    async def execute(self) -> Dict[str, Any]:
        """顺序执行所有步骤"""
        for i, step in enumerate(self.steps):
            key = step.tool.name or f"step_{i}"
            logger.debug("[%s] 步骤 %d: %s", self.name, i + 1, key)

            try:
                # 解析参数（可引用之前的结果）
                resolved_params = self._resolve_params(step.params)
                result = await step.tool.execute(**resolved_params)
                self._results[key] = result

                if step.on_success:
                    step.on_success(result)

            except Exception as e:
                logger.error("[%s] 步骤 %d (%s) 失败: %s", self.name, i + 1, key, e)
                self._errors[key] = e

                if step.on_failure:
                    step.on_failure(e)

        return {
            "results": self._results,
            "errors": {k: str(v) for k, v in self._errors.items()},
            "success": len(self._errors) == 0,
        }

    async def execute_parallel(self, step_indices: List[int] = None) -> Dict[str, Any]:
        """并发执行指定步骤（无依赖的步骤）"""
        if step_indices:
            steps = [self.steps[i] for i in step_indices]
        else:
            steps = [s for s in self.steps if not s.depends_on]

        tasks = []
        for step in steps:
            resolved = self._resolve_params(step.params)
            tasks.append(step.tool.execute(**resolved))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for step, result in zip(steps, results):
            key = step.tool.name
            if isinstance(result, Exception):
                self._errors[key] = result
            else:
                self._results[key] = result

        return {
            "results": self._results,
            "errors": {k: str(v) for k, v in self._errors.items()},
            "success": len(self._errors) == 0,
        }

    def _resolve_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """解析参数中的引用（$ref:step_key.path）"""
        resolved = {}
        for key, val in params.items():
            if isinstance(val, str) and val.startswith("$ref:"):
                ref_path = val[5:].split(".")
                ref_val = self._results
                for part in ref_path:
                    if isinstance(ref_val, dict):
                        ref_val = ref_val.get(part)
                    else:
                        ref_val = None
                        break
                resolved[key] = ref_val
            else:
                resolved[key] = val
        return resolved

    @property
    def has_errors(self) -> bool:
        return len(self._errors) > 0

    def __repr__(self) -> str:
        return f"<ToolChain '{self.name}': {len(self.steps)} steps>"
