"""
交叉验证引擎 - 多源证据一致性检查与矛盾检测
"""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import re


class AgreementLevel(Enum):
    """一致性等级"""
    FULL = "完全一致"
    HIGH = "高度一致"
    PARTIAL = "部分一致"
    CONFLICTING = "存在矛盾"
    UNRELATED = "不相关"


@dataclass
class ValidationResult:
    """验证结果"""
    evidence_id: str
    is_consistent: bool
    agreement_level: AgreementLevel
    supporting_evidence: List[str] = field(default_factory=list)  # 支持该证据的其他证据ID
    conflicting_evidence: List[str] = field(default_factory=list)  # 矛盾的证据ID
    confidence: float = 0.0  # 验证置信度
    reasoning: str = ""


class CrossValidator:
    """交叉验证引擎"""

    # 支持性关键词
    SUPPORT_KEYWORDS = [
        "effective", "beneficial", "improve", "reduce", "prevent", "positive",
        "显著", "有效", "改善", "降低", "预防", "积极", "成功",
        "support", "confirm", "demonstrate", "show", "prove",
        "支持", "证实", "表明", "证明"
    ]

    # 反对性关键词
    OPPOSE_KEYWORDS = [
        "no effect", "ineffective", "fail", "insufficient", "negative",
        "无效", "不足", "缺乏", "失败", "否定", "不显著",
        "not support", "contradict", "refute", "oppose",
        "不支持", "矛盾", "反驳", "反对"
    ]

    # 谨慎性关键词
    CAUTION_KEYWORDS = [
        "may", "might", "possibly", "potential", "suggest",
        "可能", "或许", "潜在", "暗示", "表明",
        "limitation", "caution", "further research",
        "局限", "谨慎", "需要进一步研究"
    ]

    def validate(
        self,
        evidence_items: List[Any],
        query: str
    ) -> List[ValidationResult]:
        """
        对证据列表进行交叉验证

        Args:
            evidence_items: 证据列表
            query: 原始查询

        Returns:
            每条证据的验证结果
        """
        if not evidence_items:
            return []

        results = []

        for i, item in enumerate(evidence_items):
            ev_id = getattr(item, 'id', f'ev_{i}')

            # 分析该证据的立场
            stance = self._analyze_stance(item)

            # 查找支持和矛盾的证据
            supporting = []
            conflicting = []

            for j, other in enumerate(evidence_items):
                if i == j:
                    continue
                other_id = getattr(other, 'id', f'ev_{j}')
                other_stance = self._analyze_stance(other)

                # 判断一致性
                agreement = self._calculate_agreement(stance, other_stance, item, other)

                if agreement >= 0.6:
                    supporting.append(other_id)
                elif agreement <= -0.3:
                    conflicting.append(other_id)

            # 计算验证置信度
            total_related = len(supporting) + len(conflicting)
            if total_related > 0:
                confidence = len(supporting) / total_related
            else:
                confidence = 0.5

            # 确定一致性等级
            if len(conflicting) == 0 and len(supporting) >= 2:
                level = AgreementLevel.FULL
            elif len(conflicting) == 0 and len(supporting) >= 1:
                level = AgreementLevel.HIGH
            elif len(supporting) > len(conflicting):
                level = AgreementLevel.PARTIAL
            elif len(conflicting) > 0:
                level = AgreementLevel.CONFLICTING
            else:
                level = AgreementLevel.UNRELATED

            # 生成推理
            reasoning_parts = []
            if supporting:
                reasoning_parts.append(f"获得{len(supporting)}条证据支持")
            if conflicting:
                reasoning_parts.append(f"与{len(conflicting)}条证据存在矛盾")
            if not supporting and not conflicting:
                reasoning_parts.append("独立证据，缺乏交叉验证")

            results.append(ValidationResult(
                evidence_id=ev_id,
                is_consistent=level in [AgreementLevel.FULL, AgreementLevel.HIGH, AgreementLevel.PARTIAL],
                agreement_level=level,
                supporting_evidence=supporting,
                conflicting_evidence=conflicting,
                confidence=round(confidence, 2),
                reasoning="; ".join(reasoning_parts),
            ))

        return results

    def _analyze_stance(self, evidence_item: Any) -> Dict[str, Any]:
        """分析证据的立场（支持/反对/中立）"""
        title = getattr(evidence_item, 'title', '') or ''
        content = getattr(evidence_item, 'content', '') or ''
        source_type = getattr(evidence_item, 'source_type', '')
        text = f"{title} {content}".lower()

        # 本地辟谣库特殊处理
        if source_type == "local_myth":
            raw = getattr(evidence_item, 'raw_data', {})
            truth = raw.get('truth', False) if isinstance(raw, dict) else False
            return {
                "stance": "positive" if truth else "negative",
                "confidence": 0.95,
                "source": "authority",
            }

        # 统计关键词
        support_count = sum(1 for kw in self.SUPPORT_KEYWORDS if kw in text)
        oppose_count = sum(1 for kw in self.OPPOSE_KEYWORDS if kw in text)
        caution_count = sum(1 for kw in self.CAUTION_KEYWORDS if kw in text)

        # 判断立场
        if support_count > oppose_count + 1:
            stance = "positive"
            confidence = min(0.9, 0.5 + support_count * 0.1)
        elif oppose_count > support_count + 1:
            stance = "negative"
            confidence = min(0.9, 0.5 + oppose_count * 0.1)
        elif caution_count > 0:
            stance = "cautious"
            confidence = 0.6
        else:
            stance = "neutral"
            confidence = 0.5

        return {
            "stance": stance,
            "confidence": confidence,
            "source": source_type,
            "support_count": support_count,
            "oppose_count": oppose_count,
        }

    def _calculate_agreement(
        self,
        stance1: Dict[str, Any],
        stance2: Dict[str, Any],
        item1: Any,
        item2: Any
    ) -> float:
        """计算两条证据之间的一致性分数 (-1 到 1)"""
        s1 = stance1.get("stance", "neutral")
        s2 = stance2.get("stance", "neutral")

        # 相同立场
        if s1 == s2 and s1 != "neutral":
            return 0.8

        # 相反立场
        if (s1 == "positive" and s2 == "negative") or (s1 == "negative" and s2 == "positive"):
            return -0.8

        # 一个中立
        if s1 == "neutral" or s2 == "neutral":
            return 0.1

        # 都是谨慎
        if s1 == "cautious" and s2 == "cautious":
            return 0.5

        # 默认
        return 0.0

    def detect_contradictions(
        self,
        evidence_items: List[Any],
        validation_results: List[ValidationResult]
    ) -> List[Dict[str, Any]]:
        """检测证据之间的矛盾"""
        contradictions = []

        # 构建ID到证据的映射
        id_to_evidence = {}
        for item in evidence_items:
            ev_id = getattr(item, 'id', '')
            if ev_id:
                id_to_evidence[ev_id] = item

        checked_pairs = set()

        for result in validation_results:
            if result.agreement_level == AgreementLevel.CONFLICTING:
                for conflict_id in result.conflicting_evidence:
                    pair = tuple(sorted([result.evidence_id, conflict_id]))
                    if pair not in checked_pairs:
                        checked_pairs.add(pair)

                        ev1 = id_to_evidence.get(result.evidence_id)
                        ev2 = id_to_evidence.get(conflict_id)

                        if ev1 and ev2:
                            contradictions.append({
                                "evidence_1": {
                                    "id": result.evidence_id,
                                    "title": getattr(ev1, 'title', '')[:80],
                                    "source": getattr(ev1, 'source_name', ''),
                                },
                                "evidence_2": {
                                    "id": conflict_id,
                                    "title": getattr(ev2, 'title', '')[:80],
                                    "source": getattr(ev2, 'source_name', ''),
                                },
                                "reason": "立场相反",
                                "severity": "high" if getattr(ev1, 'source_type', '') == "pubmed" and getattr(ev2, 'source_type', '') == "pubmed" else "medium",
                            })

        return contradictions

    def summarize_validation(
        self,
        validation_results: List[ValidationResult]
    ) -> Dict[str, Any]:
        """总结验证结果"""
        total = len(validation_results)
        if total == 0:
            return {"summary": "无证据可验证", "reliability": 0}

        consistent_count = sum(1 for r in validation_results if r.is_consistent)
        conflicting_count = sum(1 for r in validation_results if r.agreement_level == AgreementLevel.CONFLICTING)
        avg_confidence = sum(r.confidence for r in validation_results) / total

        # 可靠性评分
        reliability = (consistent_count / total) * avg_confidence * 100

        return {
            "total_evidence": total,
            "consistent_count": consistent_count,
            "conflicting_count": conflicting_count,
            "average_confidence": round(avg_confidence, 2),
            "reliability_score": round(reliability, 1),
            "summary": f"共{total}条证据，{consistent_count}条一致，{conflicting_count}条存在矛盾，平均置信度{avg_confidence:.0%}",
        }
