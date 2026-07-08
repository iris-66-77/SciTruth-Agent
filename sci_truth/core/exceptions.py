"""
sci_truth.core.exceptions — 异常体系
=====================================
统一的异常类型，使错误定位和处理更加清晰。
"""


class SciTruthError(Exception):
    """SciTruth 框架基础异常，所有自定义异常继承自此"""

    def __init__(self, message: str, *, detail: str = "", recoverable: bool = True):
        super().__init__(message)
        self.detail = detail
        self.recoverable = recoverable


class AgentError(SciTruthError):
    """Agent 运行时异常（ReAct 循环失败、工具调用异常等）"""


class ToolError(SciTruthError):
    """工具执行异常（外部 API 超时、数据格式错误等）"""

    def __init__(self, tool_name: str, message: str, *, detail: str = "", recoverable: bool = True):
        super().__init__(f"[{tool_name}] {message}", detail=detail, recoverable=recoverable)
        self.tool_name = tool_name


class LLMError(SciTruthError):
    """LLM 调用异常（API 不可达、Token 超限、模型返回错误等）"""


class EvidenceError(SciTruthError):
    """证据收集/评估异常（无搜索结果、证据质量过低等）"""


class ConfigurationError(SciTruthError):
    """配置异常（缺少必要的 API Key、无效配置值等）"""
    recoverable: bool = False
