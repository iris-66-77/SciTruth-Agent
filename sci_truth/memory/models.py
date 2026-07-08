"""
sci_truth.memory.models — 记忆数据模型
==========================================
定义记忆条目和检索结果的结构。
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional


@dataclass
class MemoryEntry:
    """单条记忆条目——存储一次完整的验证结果"""

    # 核心标识
    claim: str                          # 原始说法
    claim_norm: str = ""                # 归一化后的说法（用于去重）

    # 验证结果
    verdict: str = ""                   # TRUE / FALSE / PARTIALLY_TRUE / UNVERIFIABLE
    confidence: int = 0                # 置信度 0-100
    summary: str = ""                   # 一句话总结
    detailed_conclusion: str = ""       # 详细结论

    # 证据数据（存储完整证据列表用于缓存恢复）
    raw_evidence: str = ""               # JSON 序列化的完整 evidence 列表
    evidence_count: int = 0
    evidence_summary: str = ""         # 证据摘要文本

    # 元数据
    created_at: str = ""               # 首次验证时间（ISO 8601）
    last_accessed: str = ""            # 最后访问时间
    access_count: int = 0              # 被访问次数
    agent_type: str = ""               # 使用的 Agent 类型

    # 自动生成的检索字段（不存储，运行时计算）
    similarity: float = 0.0            # 与查询的相似度

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()
        if not self.last_accessed:
            self.last_accessed = self.created_at
        if not self.claim_norm:
            self.claim_norm = self._normalize(self.claim)

    @staticmethod
    def _normalize(text: str) -> str:
        """归一化说法：去标点、小写、去多余空格"""
        import re
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim": self.claim,
            "verdict": self.verdict,
            "confidence": self.confidence,
            "summary": self.summary,
            "detailed_conclusion": self.detailed_conclusion,
            "evidence_count": self.evidence_count,
            "evidence_summary": self.evidence_summary,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
            "agent_type": self.agent_type,
            "similarity": round(self.similarity, 3),
        }

    @classmethod
    def from_verification_result(cls, claim: str, result: Dict[str, Any]) -> "MemoryEntry":
        """从 VerificationResult.to_dict() 构建 MemoryEntry"""
        evidence = result.get("evidence", [])
        evidence_summary = ""
        if evidence:
            support = sum(1 for e in evidence if e.get("stance") == "support")
            refute = sum(1 for e in evidence if e.get("stance") == "refute")
            evidence_summary = f"支持 {support} 条，反对 {refute} 条，共 {len(evidence)} 条证据"

        import json as _json
        raw_evidence = _json.dumps(evidence, ensure_ascii=False) if evidence else ""

        return cls(
            claim=claim,
            verdict=result.get("verdict", ""),
            confidence=result.get("confidence", 0),
            summary=result.get("summary", ""),
            detailed_conclusion=result.get("detailed_conclusion", ""),
            raw_evidence=raw_evidence,
            evidence_count=len(evidence),
            evidence_summary=evidence_summary,
            agent_type=result.get("agent_type", ""),
        )


@dataclass
class RetrievalResult:
    """记忆检索结果"""

    entry: MemoryEntry
    similarity: float           # 相似度分数 0-1
    match_type: str = "semantic"  # exact / semantic / keyword

    def to_dict(self) -> Dict[str, Any]:
        d = self.entry.to_dict()
        d["similarity"] = round(self.similarity, 3)
        d["match_type"] = self.match_type
        return d


@dataclass
class MemoryStats:
    """记忆模块统计信息"""

    total_entries: int = 0
    total_accesses: int = 0
    oldest_entry: str = ""
    newest_entry: str = ""
    verdict_distribution: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_entries": self.total_entries,
            "total_accesses": self.total_accesses,
            "oldest_entry": self.oldest_entry,
            "newest_entry": self.newest_entry,
            "verdict_distribution": self.verdict_distribution,
        }
