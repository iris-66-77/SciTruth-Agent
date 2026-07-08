"""
sci_truth.core.agent — Agent 基类
==================================
所有 Agent 实现的抽象基类，提供：
  - 统一的 run/run_stream 接口
  - Tool 注册与管理
  - 消息历史追踪
  - 异常处理钩子
"""
from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any, AsyncIterator, Callable
import logging
import functools

from .llm import BaseLLM
from .message import Message, UserMessage
from .exceptions import AgentError
from ..tools.base import BaseTool
from ..tools.registry import ToolRegistry

logger = logging.getLogger("sci_truth.agent")


class BaseAgent(ABC):
    """Agent 抽象基类

    子类必须实现：
      - run(query, **kwargs) → 执行 Agent 主循环
      - run_stream(query, **kwargs) → 流式执行

    可选覆盖：
      - on_start(query) → 初始化钩子
      - on_finish(result) → 完成钩子
      - on_error(error, context) → 错误处理钩子
      - on_tool_call(tool_name, params) → 工具调用前钩子
    """

    name: str = "base"
    description: str = "SciTruth Agent 基类"

    def __init__(
        self,
        llm: Optional[BaseLLM] = None,
        tools: Optional[ToolRegistry] = None,
        **kwargs,
    ):
        self.llm = llm
        self.tools = tools or ToolRegistry()
        self.message_history: List[Message] = []
        self._running = False

        # 子类可用的额外配置
        for key, val in kwargs.items():
            setattr(self, key, val)

    # ── 抽象接口 ──

    @abstractmethod
    async def run(self, query: str, **kwargs) -> Dict[str, Any]:
        """执行 Agent 主循环，返回结构化结果"""
        ...

    async def run_stream(self, query: str, **kwargs) -> AsyncIterator[Dict[str, Any]]:
        """流式执行，逐个 yield 事件字典。默认回退到 run() 后一次性 yield 结果"""
        result = await self.run(query, **kwargs)
        yield {"type": "result", "data": result}

    # ── 生命周期钩子 ──

    async def on_start(self, query: str) -> None:
        """任务开始时调用"""
        self.message_history = [UserMessage(query)]
        self._running = True
        logger.info("[%s] 开始处理: %s", self.name, query[:80])

    async def on_finish(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """任务完成时调用，可修改最终结果"""
        self._running = False
        logger.info("[%s] 处理完成", self.name)
        return result

    async def on_error(self, error: Exception, context: str = "") -> None:
        """错误处理钩子"""
        self._running = False
        logger.error("[%s] 异常 (%s): %s", self.name, context, error)

    async def on_tool_call(self, tool_name: str, params: Dict[str, Any]) -> None:
        """工具调用前钩子"""
        logger.debug("[%s] 调用工具: %s(%s)", self.name, tool_name, params)

    # ── Tool 装饰器 ──

    def tool(
        self,
        name: str = "",
        description: str = "",
    ):
        """装饰器：将方法注册为可用工具"""

        def decorator(func: Callable):
            tool_name = name or func.__name__
            tool_desc = description or func.__doc__ or ""

            class _MethodTool(BaseTool):
                async def execute(self, **kwargs):
                    return await func(**kwargs)

            _MethodTool.__name__ = f"{func.__name__}_tool"
            instance = _MethodTool(name=tool_name, description=tool_desc)
            instance._bound_agent = self
            instance.execute = functools.partial(func, self)
            self.tools.register(instance)
            return func

        return decorator

    # ── 便利方法 ──

    @property
    def has_llm(self) -> bool:
        return self.llm is not None

    async def _llm_generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        max_tokens: int = 2048,
    ) -> str:
        """调用 LLM 生成（带错误处理）"""
        if not self.llm:
            raise AgentError("LLM 不可用", recoverable=False)
        try:
            return await self.llm.generate(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as e:
            raise AgentError(f"LLM 调用失败: {e}", recoverable=False)
