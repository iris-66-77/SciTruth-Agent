"""
LLM 综合分析器 - 使用大语言模型进行深度证据综合与报告生成
"""
import json
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class SynthesisResult:
    """综合分析结果"""
    verdict: str                    # true, false, partially_true, inconclusive
    verdict_label: str              # 真实 / 虚假 / 部分真实 / 无法判断
    confidence: float               # 0-100
    summary: str                    # 综合结论摘要
    detailed_analysis: str          # 详细分析
    key_findings: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    reasoning_chain: str = ""       # 推理链


class LLMSynthesizer:
    """LLM综合分析器"""

    def __init__(self, llm_client: Any):
        self.llm_client = llm_client

    async def synthesize(
        self,
        query: str,
        evidence_items: List[Any],
        assessments: List[Any],
        validation_results: Optional[List[Any]] = None,
        consensus_info: Optional[Dict[str, Any]] = None
    ) -> SynthesisResult:
        """
        使用LLM对所有证据进行综合分析

        Args:
            query: 用户原始查询
            evidence_items: 证据列表
            assessments: 证据评估结果
            validation_results: 交叉验证结果
            consensus_info: 共识信息

        Returns:
            SynthesisResult 综合分析结果
        """
        # 构建证据上下文
        context = self._build_evidence_context(evidence_items, assessments, validation_results, consensus_info)

        # 构建LLM提示
        prompt = self._build_synthesis_prompt(query, context)

        try:
            # 调用LLM
            response = await self.llm_client.generate(
                prompt,
                model="deepseek-chat",
                max_tokens=2000,
                temperature=0.3
            )

            # 解析LLM响应
            result = self._parse_synthesis_response(response, query)
            return result

        except Exception as e:
            print(f"[LLMSynthesizer] LLM分析失败: {e}")
            # 回退到规则-based分析
            return self._fallback_synthesis(query, evidence_items, assessments, consensus_info)

    def _build_evidence_context(
        self,
        evidence_items: List[Any],
        assessments: List[Any],
        validation_results: Optional[List[Any]],
        consensus_info: Optional[Dict[str, Any]]
    ) -> str:
        """构建证据上下文文本"""
        parts = []

        # 添加证据
        parts.append("=" * 50)
        parts.append("【收集到的证据】")
        parts.append("=" * 50)

        # 按来源类型分组
        source_groups = {}
        for item in evidence_items:
            st = getattr(item, 'source_type', 'unknown')
            if st not in source_groups:
                source_groups[st] = []
            source_groups[st].append(item)

        for source_type, items in source_groups.items():
            parts.append(f"\n--- {source_type.upper()} ({len(items)}条) ---")
            for i, item in enumerate(items[:5], 1):  # 每类最多5条
                title = getattr(item, 'title', '')[:100]
                content = getattr(item, 'content', '')[:300]
                parts.append(f"{i}. {title}")
                if content:
                    parts.append(f"   摘要: {content}...")

        # 添加证据评估
        parts.append("\n" + "=" * 50)
        parts.append("【证据质量评估】")
        parts.append("=" * 50)

        grade_counts = {"高": 0, "中": 0, "低": 0, "极低": 0}
        for a in assessments:
            g = getattr(a, 'grade', None)
            if g:
                grade_counts[g.value] = grade_counts.get(g.value, 0) + 1

        for grade, count in grade_counts.items():
            if count > 0:
                parts.append(f"- {grade}质量证据: {count}条")

        # 添加共识信息
        if consensus_info:
            parts.append("\n" + "=" * 50)
            parts.append("【证据共识】")
            parts.append("=" * 50)
            parts.append(f"共识等级: {consensus_info.get('consensus_level', '未知')}")
            parts.append(f"一致性分数: {consensus_info.get('agreement_score', 0)}")
            parts.append(f"高质量证据数: {consensus_info.get('high_quality_count', 0)}")

        return "\n".join(parts)

    def _build_synthesis_prompt(self, query: str, context: str) -> str:
        """构建综合分析提示"""
        return f"""你是一位专业的科学事实核查专家。请基于以下收集到的证据，对用户的说法进行全面、客观的分析。

【用户查询】
{query}

{context}

【分析要求】
1. 仔细阅读所有证据，分析它们对用户说法的支持或反驳程度
2. 区分高质量证据（RCT、Meta分析）和低质量证据（个案报告、网页信息）
3. 注意证据之间是否存在矛盾
4. 考虑研究样本量、对照组设置、发表期刊等因素
5. 给出明确的结论，并说明推理过程

【输出格式】
请严格按照以下JSON格式输出分析结果（只输出JSON，不要其他文字）：

{{
  "verdict": "true/false/partially_true/inconclusive",
  "verdict_label": "真实/虚假/部分真实/无法判断",
  "confidence": 85,
  "summary": "一句话总结结论",
  "detailed_analysis": "详细分析（200-500字），包括：\n1. 主要发现\n2. 证据质量分析\n3. 关键限制\n4. 实际意义",
  "key_findings": ["关键发现1", "关键发现2", "关键发现3"],
  "limitations": ["限制1", "限制2"],
  "recommendations": ["建议1", "建议2"],
  "reasoning_chain": "逐步推理过程（100-200字）"
}}

请确保JSON格式正确，可以被Python的json.loads解析。"""

    def _parse_synthesis_response(self, response: str, query: str) -> SynthesisResult:
        """解析LLM的综合分析响应"""
        try:
            # 尝试提取JSON
            # 先尝试直接解析
            try:
                data = json.loads(response)
            except json.JSONDecodeError:
                # 尝试从文本中提取JSON
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    data = json.loads(json_match.group())
                else:
                    raise ValueError("无法从响应中提取JSON")

            return SynthesisResult(
                verdict=data.get("verdict", "inconclusive"),
                verdict_label=data.get("verdict_label", "无法判断"),
                confidence=data.get("confidence", 50),
                summary=data.get("summary", ""),
                detailed_analysis=data.get("detailed_analysis", ""),
                key_findings=data.get("key_findings", []),
                limitations=data.get("limitations", []),
                recommendations=data.get("recommendations", []),
                reasoning_chain=data.get("reasoning_chain", ""),
            )

        except Exception as e:
            print(f"[LLMSynthesizer] 解析响应失败: {e}")
            return self._fallback_synthesis(query, [], [], None)

    def _fallback_synthesis(
        self,
        query: str,
        evidence_items: List[Any],
        assessments: List[Any],
        consensus_info: Optional[Dict[str, Any]]
    ) -> SynthesisResult:
        """当LLM失败时的回退分析"""
        # 基于规则生成简单结论
        high_positive = 0
        high_negative = 0

        for item in evidence_items:
            st = getattr(item, 'source_type', '')
            if st == "local_myth":
                raw = getattr(item, 'raw_data', {})
                if isinstance(raw, dict) and raw.get('truth', False):
                    high_positive += 1
                else:
                    high_negative += 1

        if high_negative > 0:
            return SynthesisResult(
                verdict="false",
                verdict_label="虚假",
                confidence=90,
                summary="该说法已被权威机构辟谣。",
                detailed_analysis="基于权威来源的辟谣信息，该说法缺乏科学依据。",
                key_findings=["权威机构已明确辟谣"],
                limitations=["可能缺少最新的研究证据"],
                recommendations=["参考权威机构发布的科普信息"],
            )

        # 默认返回不确定
        return SynthesisResult(
            verdict="inconclusive",
            verdict_label="无法判断",
            confidence=30,
            summary="目前缺乏足够的证据来判断该说法的真实性。",
            detailed_analysis="由于证据收集或分析过程中出现问题，无法给出明确结论。",
            key_findings=["证据不足"],
            limitations=["分析过程出现错误"],
            recommendations=["建议查阅更多专业文献或咨询相关领域专家"],
        )
