"""
sci_truth.tools.base — 工具基类
=================================
定义所有工具的抽象接口。每个工具必须有：
  - name: 工具唯一标识
  - description: 工具功能描述
  - execute(**kwargs): 异步执行方法
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, get_type_hints
import inspect
import logging

logger = logging.getLogger("sci_truth.tool")


class BaseTool(ABC):
    """工具抽象基类

    使用示例:
        class PubMedSearch(BaseTool):
            name = "pubmed_search"
            description = "搜索 PubMed 学术文献数据库"

            async def execute(self, query: str, max_results: int = 10) -> Dict[str, Any]:
                ...
    """

    name: str = ""
    description: str = ""
    _bound_agent = None

    def __init__(self, *, name: str = "", description: str = ""):
        if name:
            self.name = name
        if description:
            self.description = description

        if not self.name:
            raise ValueError(f"{self.__class__.__name__}: 工具必须设置 name")

    @abstractmethod
    async def execute(self, **kwargs) -> Any:
        """执行工具逻辑，任意关键字参数，返回执行结果"""
        ...

    def to_schema(self) -> Dict[str, Any]:
        """生成工具的 JSON Schema（供 LLM function calling 使用）"""
        hints = get_type_hints(self.execute)
        params = {}
        required_params = []

        # 获取 execute 方法的参数签名
        sig = inspect.signature(self.execute)
        for param_name, param in sig.parameters.items():
            if param_name == "self":
                continue
            param_type = "string"
            if param_name in hints:
                py_type = hints[param_name]
                param_type = self._py_type_to_json(py_type)
            params[param_name] = {
                "type": param_type,
                "description": f"Parameter: {param_name}",
            }
            if param.default is inspect.Parameter.empty:
                required_params.append(param_name)

        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": params,
                "required": required_params,
            },
        }

    @staticmethod
    def _py_type_to_json(py_type) -> str:
        origin = getattr(py_type, "__origin__", py_type)
        mapping = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
            list: "array",
            dict: "object",
        }
        return mapping.get(origin, "string")

    def __call__(self, **kwargs) -> Any:
        """同步调用（内部异步调度）"""
        import asyncio
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            future = asyncio.run_coroutine_threadsafe(self.execute(**kwargs), loop)
            return future.result()
        else:
            return asyncio.run(self.execute(**kwargs))

    def __repr__(self) -> str:
        return f'<Tool name="{self.name}" desc="{self.description[:40]}">'
