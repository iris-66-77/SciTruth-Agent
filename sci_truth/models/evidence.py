"""
sci_truth.models.evidence — 证据与推理数据模型
================================================
定义证据项、推理步骤和思考轨迹的结构。
"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from datetime import datetime, timezone


@dataclass
class EvidenceItem:
    """单条证据"""

    id: str
    source_type: str               # pubmed / cnki / wikipedia / myth_database
    source_name: str               # 来源显示名称
    title: str                     # 标题
    content: str                   # 内容摘要
    url: str = ""                  # 原始链接
    stance: str = "neutral"        # support / refute / neutral
    strength: str = "中"           # 证据等级: 高 / 中 / 低

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "source_type": self.source_type,
            "source_name": self.source_name,
            "title": self.title,
            "content": self.content,
            "url": self.url,
            "stance": self.stance,
            "strength": self.strength,
        }


@dataclass
class LogicStep:
    """推理链中的一步"""

    step: int
    title: str
    reasoning: str
    conclusion: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "title": self.title,
            "reasoning": self.reasoning,
            "conclusion": self.conclusion,
        }


@dataclass
class ThoughtStep:
    """ReAct 思考轨迹中的一步"""

    step: int
    thought: str                  # Agent 的思考
    action: str                   # 采取的行动（工具名）
    observation: str = ""         # 观察结果
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "thought": self.thought,
            "action": self.action,
            "observation": self.observation,
            "timestamp": self.timestamp,
        }
