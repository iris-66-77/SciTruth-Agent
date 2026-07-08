"""
sci_truth.core — 核心框架层
===========================
提供 Agent 基类、LLM 统一接口、消息系统、配置管理、异常体系。
"""
from .agent import BaseAgent
from .llm import BaseLLM, DeepSeekLLM
from .message import Message, SystemMessage, UserMessage, AssistantMessage, ToolMessage
from .config import get_settings, Settings
from .exceptions import (
    SciTruthError,
    AgentError,
    ToolError,
    LLMError,
    EvidenceError,
    ConfigurationError,
)

__all__ = [
    # Agent
    "BaseAgent",
    # LLM
    "BaseLLM",
    "DeepSeekLLM",
    # Message
    "Message",
    "SystemMessage",
    "UserMessage",
    "AssistantMessage",
    "ToolMessage",
    # Config
    "get_settings",
    "Settings",
    # Exceptions
    "SciTruthError",
    "AgentError",
    "ToolError",
    "LLMError",
    "EvidenceError",
    "ConfigurationError",
]
