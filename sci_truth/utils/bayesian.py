"""
sci_truth.utils.bayesian — 贝叶斯置信度计算器
=================================================
使用贝叶斯定理从证据的立场分布计算后验概率置信度。

数学原理:
  P(H|E) = P(E|H) * P(H) / P(E)
  其中 H = 说法为真, E = 观察到的证据
  每次有新的证据，用前一步的后验作为新的先验进行迭代更新

证据权重:
  - support 证据: likelihood = 0.70 (高质量) / 0.60 (中) / 0.55 (低)
  - refute 证据: likelihood = 0.30 (高质量) / 0.40 (中) / 0.45 (低)
  - neutral 证据: likelihood = 0.50 (无影响)
"""
import math
from typing import List, Tuple

from ..models.evidence import EvidenceItem


class BayesianConfidenceCalculator:
    """贝叶斯置信度计算器"""

    # 证据质量的似然比参数
    QUALITY_WEIGHTS = {
        "support": {"高": 0.70, "中": 0.60, "低": 0.55},
        "refute": {"高": 0.30, "中": 0.40, "低": 0.45},
        "neutral": {"高": 0.50, "中": 0.50, "低": 0.50},
    }

    MIN_PRIOR = 0.05   # 最低先验
    MAX_PRIOR = 0.95   # 最高先验

    def __init__(self, prior: float = 0.50):
        """
        Args:
            prior: 初始先验概率（默认为 0.5，即均匀先验）
        """
        self._prior = max(self.MIN_PRIOR, min(self.MAX_PRIOR, prior))

    def calculate(
        self,
        evidence: List[EvidenceItem],
    ) -> Tuple[int, str, str]:
        """
        计算贝叶斯后验置信度。

        Returns:
            (confidence_0_100, consensus_label, confidence_level)
        """
        if not evidence:
            return (self._prior_to_percent(self._prior), "证据不足", "低")

        posterior = self._prior

        for ev in evidence:
            likelihood = self._get_likelihood(ev)
            # 贝叶斯更新: P(H|E) = P(E|H) * P(H) / P(E)
            posterior = self._bayesian_update(posterior, likelihood)

        # 转换为百分比
        confidence = self._prior_to_percent(posterior)

        # 共识标签
        consensus = self._get_consensus(evidence)

        # 置信度等级
        level = self._get_level(confidence)

        return (confidence, consensus, level)

    def _bayesian_update(self, prior: float, likelihood: float) -> float:
        """单步贝叶斯更新"""
        # P(E) = P(E|H) * P(H) + P(E|¬H) * P(¬H)
        p_e_given_not_h = 1 - likelihood
        evidence_prob = likelihood * prior + p_e_given_not_h * (1 - prior)

        if evidence_prob == 0:
            return prior

        posterior = likelihood * prior / evidence_prob
        return max(self.MIN_PRIOR, min(self.MAX_PRIOR, posterior))

    def _get_likelihood(self, ev: EvidenceItem) -> float:
        """获取证据的似然值"""
        quality_weights = self.QUALITY_WEIGHTS.get(ev.stance, self.QUALITY_WEIGHTS["neutral"])
        return quality_weights.get(ev.strength, 0.50)

    @staticmethod
    def _prior_to_percent(posterior: float) -> int:
        return max(0, min(100, round(posterior * 100)))

    @staticmethod
    def _get_level(confidence: int) -> str:
        if confidence >= 70:
            return "高"
        elif confidence >= 40:
            return "中"
        return "低"

    @staticmethod
    def _get_consensus(evidence: List[EvidenceItem]) -> str:
        support = sum(1 for e in evidence if e.stance == "support")
        refute = sum(1 for e in evidence if e.stance == "refute")
        if support > refute * 2:
            return "学界共识"
        if refute > support * 2:
            return "学界共识"
        if support > 0 or refute > 0:
            return "存在争议"
        return "证据不足"
