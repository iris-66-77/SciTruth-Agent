"""
sci_truth.tools.async_executor — 异步工具执行器
==================================================
支持超时控制、重试、并发执行、错误隔离。
"""
from typing import Any, Dict, List, Optional, Tuple
import asyncio
import logging

from .base import BaseTool

logger = logging.getLogger("sci_truth.tool")


class AsyncToolExecutor:
    """异步工具执行器 — 安全的工具调度"""

    def __init__(
        self,
        max_concurrency: int = 5,
        default_timeout: float = 30.0,
        max_retries: int = 2,
    ):
        self.max_concurrency = max_concurrency
        self.default_timeout = default_timeout
        self.max_retries = max_retries
        self._semaphore = asyncio.Semaphore(max_concurrency)

    # ── 单个执行 ──

    async def execute(
        self,
        tool: BaseTool,
        params: Dict[str, Any],
        *,
        timeout: Optional[float] = None,
        retries: Optional[int] = None,
    ) -> Tuple[str, Any, Optional[Exception]]:
        """执行单个工具，返回 (tool_name, result, error)"""
        t = timeout or self.default_timeout
        r = retries if retries is not None else self.max_retries
        last_error = None

        async with self._semaphore:
            for attempt in range(r + 1):
                try:
                    result = await asyncio.wait_for(
                        tool.execute(**params),
                        timeout=t,
                    )
                    return (tool.name, result, None)
                except asyncio.TimeoutError:
                    last_error = TimeoutError(f"{tool.name} 执行超时 ({t}s)")
                    logger.warning("[%s] 第 %d/%d 次尝试超时", tool.name, attempt + 1, r + 1)
                except Exception as e:
                    last_error = e
                    logger.warning("[%s] 第 %d/%d 次尝试失败: %s", tool.name, attempt + 1, r + 1, e)

            logger.error("[%s] 全部 %d 次重试失败: %s", tool.name, r + 1, last_error)
            return (tool.name, None, last_error)

    # ── 并发执行 ──

    async def execute_all(
        self,
        tools: List[BaseTool],
        params_list: Optional[List[Dict[str, Any]]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> List[Tuple[str, Any, Optional[Exception]]]:
        """并发执行多个工具，保持错误隔离"""
        if params_list is None:
            params_list = [{}] * len(tools)

        tasks = [
            self.execute(tool, params, timeout=timeout)
            for tool, params in zip(tools, params_list)
        ]
        return await asyncio.gather(*tasks)

    # ── 结果处理 ──

    @staticmethod
    def filter_success(results: List[Tuple[str, Any, Optional[Exception]]]):
        """筛选成功的执行结果"""
        return [(name, result) for name, result, err in results if err is None]

    @staticmethod
    def filter_errors(results: List[Tuple[str, Any, Optional[Exception]]]):
        """筛选失败的执行结果"""
        return [(name, str(err)) for name, _, err in results if err is not None]

    @staticmethod
    def summary(results: List[Tuple[str, Any, Optional[Exception]]]) -> Dict[str, Any]:
        """生成执行摘要"""
        success = AsyncToolExecutor.filter_success(results)
        errors = AsyncToolExecutor.filter_errors(results)
        return {
            "total": len(results),
            "success_count": len(success),
            "error_count": len(errors),
            "results": {name: r for name, r in success},
            "errors": {name: e for name, e in errors},
        }
