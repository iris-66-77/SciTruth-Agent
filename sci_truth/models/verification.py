"""
sci_truth.models.verification — 验证结果数据模型
==================================================
定义最终验证结果和反思结果的结构。
"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from datetime import datetime, timezone

from .evidence import EvidenceItem, LogicStep, ThoughtStep


@dataclass
class ReflectionResult:
    """自我审查结果"""

    issues_found: List[str] = field(default_factory=list)
    should_iterate: bool = False
    recommendation: str = ""
    iteration: int = 0
    confidence_adjustment: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "issues_found": self.issues_found,
            "should_iterate": self.should_iterate,
            "recommendation": self.recommendation,
            "iteration": self.iteration,
            "confidence_adjustment": self.confidence_adjustment,
        }


@dataclass
class VerificationResult:
    """谣言鉴别最终结果"""

    # ── 核心判定 ──
    verdict: str                    # TRUE / FALSE / PARTIALLY_TRUE / UNVERIFIABLE
    confidence: int                 # 置信度 0-100
    confidence_level: str           # 高 / 中 / 低

    # ── 文本结论 ──
    summary: str                    # 一句话总结
    detailed_conclusion: str        # 详细 Markdown 结论
    consensus: str                  # 学界共识 / 存在争议 / 证据不足

    # ── 推理与证据 ──
    evidence: List[EvidenceItem] = field(default_factory=list)
    logic_chain: List[LogicStep] = field(default_factory=list)
    thought_trace: List[ThoughtStep] = field(default_factory=list)

    # ── 自我审查 ──
    reflection: Optional[ReflectionResult] = None
    iterations: int = 0

    # ── 推荐阅读 ──
    recommendations: List[Dict[str, str]] = field(default_factory=list)

    # ── 元数据 ──
    claim: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    agent_type: str = ""            # 使用的 Agent 类型（simple/react/reflection/plan_solve）

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "confidence": self.confidence,
            "confidence_level": self.confidence_level,
            "summary": self.summary,
            "detailed_conclusion": self.detailed_conclusion,
            "consensus": self.consensus,
            "evidence": [e.to_dict() for e in self.evidence],
            "logic_chain": [s.to_dict() for s in self.logic_chain],
            "thought_trace": [t.to_dict() for t in self.thought_trace],
            "reflection": self.reflection.to_dict() if self.reflection else None,
            "iterations": self.iterations,
            "recommendations": self.recommendations,
            "claim": self.claim,
            "created_at": self.created_at,
            "agent_type": self.agent_type,
        }


# ── 判定常量 ──

class Verdict:
    TRUE = "TRUE"
    FALSE = "FALSE"
    PARTIALLY_TRUE = "PARTIALLY_TRUE"
    UNVERIFIABLE = "UNVERIFIABLE"

    @classmethod
    def all(cls) -> List[str]:
        return [cls.TRUE, cls.FALSE, cls.PARTIALLY_TRUE, cls.UNVERIFIABLE]


# 判定显示映射
VERDICT_LABELS = {
    Verdict.TRUE: "真实",
    Verdict.FALSE: "谣言",
    Verdict.PARTIALLY_TRUE: "部分真实",
    Verdict.UNVERIFIABLE: "无法判断",
}

VERDICT_ICONS = {
    Verdict.TRUE: "✅",
    Verdict.FALSE: "❌",
    Verdict.PARTIALLY_TRUE: "⚠️",
    Verdict.UNVERIFIABLE: "❓",
}
