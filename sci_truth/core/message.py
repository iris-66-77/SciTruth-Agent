"""
sci_truth.core.message — 消息系统
===================================
标准化的消息类型，用于 Agent-LLM 之间的结构化通信。
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, Dict, Any


class Message:
    """消息基类"""

    content: str
    role: str
    metadata: Dict[str, Any]
    timestamp: str

    def __init__(
        self,
        content: str,
        *,
        role: str = "generic",
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.content = content
        self.role = role
        self.metadata = metadata or {}
        self.timestamp = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
        }

    def to_openai(self) -> Dict[str, Any]:
        """转为 OpenAI API 兼容格式"""
        return {"role": self.role, "content": self.content}

    def __repr__(self) -> str:
        preview = self.content[:60].replace("\n", " ")
        return f'<{self.__class__.__name__} role="{self.role}"> {preview}...'


class SystemMessage(Message):
    """系统消息（设定 Agent 行为和上下文）"""

    def __init__(self, content: str, **kwargs):
        super().__init__(content, role="system", **kwargs)


class UserMessage(Message):
    """用户消息（输入的谣言/说法）"""

    def __init__(self, content: str, **kwargs):
        super().__init__(content, role="user", **kwargs)


class AssistantMessage(Message):
    """Assistant 消息（Agent 的推理输出）"""

    def __init__(self, content: str, *, tool_calls: Optional[list] = None, **kwargs):
        super().__init__(content, role="assistant", **kwargs)
        self.tool_calls = tool_calls or []

    def to_openai(self) -> Dict[str, Any]:
        result = super().to_openai()
        if self.tool_calls:
            result["tool_calls"] = self.tool_calls
        return result


class ToolMessage(Message):
    """工具返回消息（工具执行结果）"""

    def __init__(self, content: str, *, tool_name: str = "", tool_call_id: str = "", **kwargs):
        super().__init__(content, role="tool", **kwargs)
        self.tool_name = tool_name
        self.tool_call_id = tool_call_id

    def to_openai(self) -> Dict[str, Any]:
        return {
            "role": "tool",
            "content": self.content,
            "tool_name": self.tool_name,
            "tool_call_id": self.tool_call_id,
        }
