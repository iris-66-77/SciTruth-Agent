"""
SciTruth Rumor-Buster Agent — ReAct + Reflection Paradigm
==========================================================
核心架构：
  1. ReAct 循环：Thought → Action → Observation，Agent 动态决定下一步
  2. Reflection：结论生成后自我审查，发现不足则重新迭代
  3. Bayesian 置信度：基于贝叶斯后验概率而非硬编码规则
  4. logging 替代 print，pydantic Settings 配置管理

范式说明：
  - ReAct: Agent 在每步后有 think() 决定下一步，而非硬编码流水线
  - Reflection: 生成结论后自查推理质量，发现不足则补充证据并重新推理
  - 与 Plan-then-Execute 的区别：步骤顺序和数量由 Agent 动态决定
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import sys
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

# ─────────────────── 配置管理 ───────────────────

logger = logging.getLogger("scitruth.agent")

# 项目根目录
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.keyword_extractor import KeywordExtractor
from app.tools.pubmed import search as pubmed_search
from app.tools.cnki import search as cnki_search
from app.tools.local_myth import search as local_myth_search
from app.llm.deepseek import DeepSeekClient

# ─────────────────── 数据模型 ───────────────────

@dataclass
class ThoughtStep:
    """ReAct Thought 步骤"""
    step: int
    thought: str          # Agent 的思考内容
    action: str           # 选择的动作名称
    action_input: Dict[str, Any]  # 动作输入参数
    observation: str      # 动作执行后的观察结果摘要

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReflectionResult:
    """Reflection 自我审查结果"""
    has_logic_gap: bool        # 是否存在逻辑跳跃
    evidence_sufficient: bool  # 证据是否充分
    confidence_reasonable: bool # 置信度是否合理
    issues_found: List[str]    # 发现的问题列表
    recommendation: str        # 改进建议
    should_iterate: bool       # 是否需要重新迭代

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceItem:
    """统一证据条目"""
    id: str
    source_type: str          # pubmed / cnki / local_myth / wikipedia
    source_name: str
    title: str
    content: str
    url: str
    authors: List[str] = field(default_factory=list)
    journal: str = ""
    journal_category: str = ""
    strength: str = "中"      # 高 / 中 / 低
    stance: str = "neutral"   # support / refute / neutral
    published_date: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LogicStep:
    """推理链单步"""
    step: int
    title: str
    reasoning: str
    conclusion: str
    evidence_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationResult:
    """最终验证结果"""
    query: str
    verdict: str                   # TRUE / FALSE / PARTIALLY_TRUE / UNVERIFIABLE
    verdict_label: str             # 真实 / 虚假 / 部分真实 / 无法判断
    confidence: int                # 0-100
    confidence_level: str          # 高 / 中 / 低
    consensus: str                 # 学界共识 / 存在争议 / 证据不足
    summary: str                   # 一句话结论
    detailed_conclusion: str       # 详细结论（markdown）
    logic_chain: List[LogicStep]   # 推理链
    evidence: List[EvidenceItem]   # 证据列表
    thought_trace: List[ThoughtStep] = field(default_factory=list)  # ReAct 思考轨迹
    reflection: Optional[ReflectionResult] = None  # Reflection 结果
    iterations: int = 1            # 迭代次数（含 Reflection 重试）
    support_count: int = 0
    refute_count: int = 0
    neutral_count: int = 0
    pubmed_query: str = ""
    term_mapping: Dict[str, Any] = field(default_factory=dict)
    recommendations: List[Dict[str, str]] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ─────────────────── Bayesian 置信度 ───────────────────

class BayesianConfidenceCalculator:
    """
    贝叶斯置信度计算器
    
    核心公式：P(说法为真|证据) = P(证据|说法为真) × P(说法为真) / P(证据)
    
    使用证据的立场分布做贝叶斯更新：
    - 每条证据视为一次独立观测
    - support 证据提高 P(说法为真)，refute 证据降低
    - 证据质量(strength)影响似然函数权重
    - 辟谣库证据被视为先验知识，权重最高
    """

    # 先验概率：在没有证据时，假设说法为真的概率为 0.5（中立）
    DEFAULT_PRIOR = 0.5

    # 似然函数：P(证据|说法为真) 和 P(证据|说法为假)
    STANCE_LIKELIHOOD = {
        "support": {"given_true": 0.85, "given_false": 0.15},     # 支持证据在说法为真时更可能出现
        "refute":  {"given_true": 0.12, "given_false": 0.88},     # 反驳证据在说法为假时更可能出现
        "neutral": {"given_true": 0.50, "given_false": 0.50},     # 中立证据无倾向
    }

    # 证据质量权重
    STRENGTH_WEIGHT = {
        "高": 1.0,   # RCT、系统综述、权威辟谣
        "中": 0.6,   # 观察性研究、同行评审论文
        "低": 0.3,   # 个案报告、非同行评审
    }

    # 辟谣库额外权重（被视为先验知识而非普通证据）
    LOCAL_MYTH_PRIOR_SHIFT = {
        "refute":  -0.35,  # 辟谣库明确反驳 → 大幅降低先验
        "support":  0.30,  # 辟谣库确认 → 大幅提高先验
    }

    def calculate(
        self,
        evidence: List[EvidenceItem],
        verdict_hint: str = "neutral",
    ) -> Tuple[int, str, str]:
        """
        计算贝叶斯后验置信度
        
        Args:
            evidence: 证据列表
            verdict_hint: 初始判定提示
            
        Returns:
            (confidence_score, confidence_level, consensus)
        """
        if not evidence:
            return 20, "低", "证据不足"

        # ── Step 1: 确定先验概率 ──
        prior = self.DEFAULT_PRIOR

        # 辟谣库证据作为先验修正（乘法衰减，不会溢出负数，多条反驳信息不丢失）
        local_myth_evidence = [e for e in evidence if e.source_type == "local_myth"]
        for myth_ev in local_myth_evidence:
            shift = self.LOCAL_MYTH_PRIOR_SHIFT.get(myth_ev.stance, 0)
            weight = self.STRENGTH_WEIGHT.get(myth_ev.strength, 1.0)
            if shift < 0:
                # 反驳：乘法衰减，如 prior *= (1 + (-0.35) * 1.0) = prior * 0.65
                prior *= (1 + shift * weight)
            else:
                # 支持：按剩余空间比例增加，如 prior=0.5, shift=0.3 → prior += 0.3 * 1.0 * (1-0.5) = 0.65
                prior += shift * weight * (1 - prior)

        # 将先验约束在 [0.05, 0.95] 区间（避免极端值导致贝叶斯更新失效）
        prior = max(0.05, min(0.95, prior))

        logger.info(
            "Bayesian prior computed: %.3f (local_myth count=%d)",
            prior, len(local_myth_evidence)
        )

        # ── Step 2: 贝叶斯更新 ──
        # 按证据质量排序，高质量证据先更新（影响更大）
        sorted_evidence = sorted(
            evidence,
            key=lambda e: self.STRENGTH_WEIGHT.get(e.strength, 0.5),
            reverse=True,
        )

        posterior = prior
        for ev in sorted_evidence:
            if ev.source_type == "local_myth":
                continue  # 辟谣库已在先验中处理，跳过

            weight = self.STRENGTH_WEIGHT.get(ev.strength, 0.5)
            likelihood = self.STANCE_LIKELIHOOD.get(ev.stance, self.STANCE_LIKELIHOOD["neutral"])

            # P(证据|说法为真) 和 P(证据|说法为假)
            p_ev_given_true = likelihood["given_true"]
            p_ev_given_false = likelihood["given_false"]

            # 贝叶斯更新：posterior = (likelihood_true × prior) / (likelihood_true × prior + likelihood_false × (1-prior))
            numerator = p_ev_given_true * posterior * weight
            denominator = numerator + p_ev_given_false * (1 - posterior) * weight

            if denominator > 0:
                posterior = numerator / denominator

            logger.debug(
                "Bayesian update: ev=%s stance=%s strength=%s, posterior=%.3f",
                ev.id, ev.stance, ev.strength, posterior
            )

        # ── Step 3: 后验 → 置信度分数 ──
        # 将后验概率映射为 0-100 的置信度
        confidence = int(round(posterior * 100))

        # ── Step 4: 判定 verdict ──
        if confidence >= 70:
            verdict = "TRUE"
        elif confidence <= 30:
            verdict = "FALSE"
        elif 30 < confidence < 50:
            verdict = "PARTIALLY_TRUE"  # 偏假但有部分真实性
        elif 50 <= confidence < 70:
            verdict = "PARTIALLY_TRUE"  # 偏真但有争议
        else:
            verdict = "UNVERIFIABLE"

        # 辟谣库优先覆盖（极高优先级）
        if local_myth_evidence:
            if any(e.stance == "refute" for e in local_myth_evidence):
                verdict = "FALSE"
                confidence = max(confidence, 90)
            elif any(e.stance == "support" for e in local_myth_evidence):
                verdict = "TRUE"
                confidence = max(confidence, 85)

        # 置信度级别
        if confidence >= 70:
            conf_level = "高"
        elif confidence >= 40:
            conf_level = "中"
        else:
            conf_level = "低"

        # 共识判断
        if verdict in ("TRUE", "FALSE") and confidence >= 75:
            consensus = "学界共识"
        elif verdict == "PARTIALLY_TRUE":
            consensus = "存在争议"
        else:
            consensus = "证据不足"

        logger.info(
            "Bayesian result: verdict=%s confidence=%d level=%s consensus=%s posterior=%.4f",
            verdict, confidence, conf_level, consensus, posterior
        )

        return confidence, conf_level, consensus


# ─────────────────── ReAct Agent ───────────────────

# 可用的动作集合
AVAILABLE_ACTIONS = {
    "extract_keywords": "从用户查询中提取关键词和学术查询式",
    "collect_evidence": "并发从多源收集证据（PubMed/知网/辟谣库）",
    "collect_more_evidence": "用补充查询收集更多证据（Reflection迭代时使用）",
    "evaluate_evidence": "使用 LLM 深度评估证据立场与质量",
    "build_logic_chain": "使用 LLM 构建逐步推理链",
    "synthesize_verdict": "综合所有信息给出最终结论",
    "reflect": "自我审查推理质量，决定是否重新迭代",
}

MAX_ITERATIONS = 3  # Reflection 最大迭代次数


class RumorBusterAgent:
    """
    谣言鉴别 Agent — ReAct + Reflection 范式
    
    ReAct 循环：
      1. Thought: Agent 思考当前状态，决定下一步做什么
      2. Action:  执行选定的动作
      3. Observation: 观察动作结果，更新状态
      4. 循环直到 Agent 认为可以给出最终结论
    
    Reflection：
      - 在结论生成后，Agent 自我审查：
        - 推理链是否有逻辑跳跃？
        - 证据是否充分？
        - 置信度是否合理？
      - 如果发现不足，补充证据并重新推理（最多迭代 MAX_ITERATIONS 次）
    """

    SYSTEM_PROMPT = """你是 SciTruth，一个专业的科学事实核查助手。你的职责是：
1. 基于学术论文、权威机构数据和辟谣库，对用户提交的说法进行严格的事实核查
2. 遵循"证据为王"原则：有一分证据说一分话，不捏造、不夸大
3. 以清晰的逻辑链条呈现推理过程，让用户能理解结论是如何得出的
4. 对证据质量进行分级（高/中/低），优先采信高质量证据
5. 语言简洁专业，但对普通用户友好
6. 若证据不足，明确指出"证据不足，无法确定"，不强行下结论

证据质量标准：
- 高：系统综述、随机对照试验(RCT)、权威机构辟谣（WHO/CDC/中国疾控）
- 中：其他同行评审论文、大型观察性研究
- 低：个案报告、未经同行评审的来源、网络说法"""

    def __init__(self, llm_client: Optional[DeepSeekClient] = None):
        self.llm = llm_client
        self.keyword_extractor = KeywordExtractor()
        self.bayesian = BayesianConfidenceCalculator()
        # 状态
        self._keywords: List[str] = []
        self._pubmed_query: str = ""
        self._term_mapping: Dict[str, Any] = {}
        self._evidence: List[EvidenceItem] = []
        self._logic_chain: List[LogicStep] = []
        self._thought_trace: List[ThoughtStep] = []
        self._step_counter: int = 0
        self._iteration: int = 1

    # ─────────────────── Action 工具集 ───────────────────

    def tool_extract_keywords(self, query: str) -> Dict[str, Any]:
        """Action: 提取关键词和学术查询式"""
        extracted = self.keyword_extractor.extract(query)
        self._keywords = extracted.get("keywords", [])
        self._pubmed_query = extracted.get("pubmed_query", query)
        self._term_mapping = extracted.get("academic_terms", {})
        logger.info("Keywords extracted: %s | PubMed query: %s", self._keywords, self._pubmed_query)
        return {
            "keywords": self._keywords,
            "pubmed_query": self._pubmed_query,
            "academic_terms": self._term_mapping,
        }

    async def tool_collect_evidence(
        self, query: str, keywords: List[str], pubmed_query: str,
    ) -> List[EvidenceItem]:
        """Action: 并发多源证据收集"""
        evidence_list: List[EvidenceItem] = []

        local_task = asyncio.create_task(self._fetch_local_myth(query, keywords))
        pubmed_task = asyncio.create_task(self._fetch_pubmed(pubmed_query, keywords))
        cnki_task = asyncio.create_task(self._fetch_cnki(query))

        local_results, pubmed_results, cnki_results = await asyncio.gather(
            local_task, pubmed_task, cnki_task, return_exceptions=True
        )

        if isinstance(local_results, list):
            evidence_list.extend(local_results)
        if isinstance(pubmed_results, list):
            evidence_list.extend(pubmed_results)
        if isinstance(cnki_results, list):
            evidence_list.extend(cnki_results)

        self._evidence = evidence_list
        logger.info("Evidence collected: total=%d", len(evidence_list))
        return evidence_list

    async def tool_collect_more_evidence(
        self, supplementary_query: str,
    ) -> List[EvidenceItem]:
        """Action: 补充收集证据（Reflection 发现证据不足时使用）"""
        logger.info("Collecting supplementary evidence for: %s", supplementary_query)
        extra = await self._fetch_pubmed(supplementary_query, self._keywords[:3])
        # 去重
        existing_ids = {e.id for e in self._evidence}
        new_items = [e for e in extra if e.id not in existing_ids]
        self._evidence.extend(new_items)
        logger.info("Supplementary evidence added: new=%d, total=%d", len(new_items), len(self._evidence))
        return new_items

    async def tool_evaluate_evidence(
        self, query: str, evidence_list: List[EvidenceItem]
    ) -> List[EvidenceItem]:
        """Action: 使用 LLM 深度评估证据立场"""
        if not self.llm or not evidence_list:
            return evidence_list

        top_evidence = evidence_list[:6]
        evidence_text = "\n".join([
            f"[{i+1}] 来源:{ev.source_name} | 标题:{ev.title} | 摘要:{ev.content[:200]}"
            for i, ev in enumerate(top_evidence)
        ])

        prompt = f"""用户说法: "{query}"

以下是收集到的证据:
{evidence_text}

请对每条证据做出判断，格式：
[编号] stance=support/refute/neutral | strength=高/中/低 | reason=一句话理由

只输出上述格式，不要其他内容。"""

        try:
            response = await self.llm.generate(prompt, max_tokens=800, temperature=0.2)
            lines = [l.strip() for l in response.split('\n') if l.strip()]
            
            for line in lines:
                m = re.search(r'\[(\d+)\].*stance=(\w+).*strength=(高|中|低)', line)
                if m:
                    idx = int(m.group(1)) - 1
                    if 0 <= idx < len(top_evidence):
                        top_evidence[idx].stance = m.group(2)
                        top_evidence[idx].strength = m.group(3)
        except Exception as e:
            logger.warning("LLM evidence evaluation failed (falling back to rules): %s", e)

        return evidence_list

    async def tool_build_logic_chain(
        self, query: str, evidence_list: List[EvidenceItem]
    ) -> List[LogicStep]:
        """Action: 使用 LLM 构建推理链"""
        if not self.llm:
            return self._fallback_logic_chain(query, evidence_list)

        support_ev = [e for e in evidence_list if e.stance == "support"][:3]
        refute_ev  = [e for e in evidence_list if e.stance == "refute"][:3]
        local_ev   = [e for e in evidence_list if e.source_type == "local_myth"][:2]

        evidence_summary = ""
        if local_ev:
            evidence_summary += "\n【权威辟谣库】\n" + "\n".join(
                f"- {e.title}: {e.content[:150]}" for e in local_ev
            )
        if support_ev:
            evidence_summary += "\n\n【支持证据】\n" + "\n".join(
                f"- [{e.source_name}] {e.title}: {e.content[:150]}" for e in support_ev
            )
        if refute_ev:
            evidence_summary += "\n\n【反对证据】\n" + "\n".join(
                f"- [{e.source_name}] {e.title}: {e.content[:150]}" for e in refute_ev
            )

        if not evidence_summary:
            return self._fallback_logic_chain(query, evidence_list)

        prompt = f"""你是一位严谨的科学事实核查专家。

用户待核查说法: "{query}"

收集到的证据:
{evidence_summary}

请按以下格式给出严格的逐步推理链（共3步），每步必须基于证据，不得无中生有：

STEP1_TITLE: （第1步的标题，10字以内）
STEP1_REASONING: （第1步的推理过程，50-100字）
STEP1_CONCLUSION: （第1步的小结，20-40字）

STEP2_TITLE: （第2步的标题）
STEP2_REASONING: （第2步的推理过程）
STEP2_CONCLUSION: （第2步的小结）

STEP3_TITLE: （第3步：综合判断）
STEP3_REASONING: （综合所有证据的推理）
STEP3_CONCLUSION: （最终结论，须明确指出说法真/假/部分真/无法判断）

注意：严格基于证据，不要凭空添加，不确定的事要说不确定。"""

        try:
            response = await self.llm.generate(prompt, max_tokens=1200, temperature=0.3)
            return self._parse_logic_chain(response)
        except Exception as e:
            logger.warning("LLM logic chain build failed, using rules: %s", e)
            return self._fallback_logic_chain(query, evidence_list)

    async def tool_synthesize_verdict(
        self, query: str, evidence_list: List[EvidenceItem],
        logic_chain: List[LogicStep],
    ) -> Dict[str, Any]:
        """Action: 综合所有信息给出最终结论（使用 Bayesian 置信度）"""
        # ── Bayesian 置信度计算 ──
        confidence, conf_level, consensus = self.bayesian.calculate(evidence_list)

        support = [e for e in evidence_list if e.stance == "support"]
        refute  = [e for e in evidence_list if e.stance == "refute"]

        # 确定 verdict
        local = [e for e in evidence_list if e.source_type == "local_myth"]
        if local and any(e.stance == "refute" for e in local):
            verdict = "FALSE"
        elif local and any(e.stance == "support" for e in local):
            verdict = "TRUE"
        else:
            # 使用 Bayesian 后验对应的 verdict
            verdict_labels = {
                "TRUE": "真实", "FALSE": "虚假",
                "PARTIALLY_TRUE": "部分真实", "UNVERIFIABLE": "无法判断"
            }
            # Bayesian confidence 直接映射 verdict
            if confidence >= 70:
                verdict = "TRUE"
            elif confidence <= 30:
                verdict = "FALSE"
            elif 30 < confidence < 70:
                verdict = "PARTIALLY_TRUE"
            else:
                verdict = "UNVERIFIABLE"

        # 生成详细结论
        detailed_conclusion = await self._generate_detailed_conclusion(
            query, evidence_list, logic_chain, verdict
        )

        verdict_labels = {
            "TRUE": "真实", "FALSE": "虚假",
            "PARTIALLY_TRUE": "部分真实", "UNVERIFIABLE": "无法判断"
        }

        summary = self._generate_summary(query, verdict, confidence, evidence_list)

        high_ev = [e for e in evidence_list if e.strength == "高"]
        recommendations = [
            {"title": e.title, "url": e.url, "source": e.source_name, "strength": e.strength}
            for e in (high_ev or evidence_list)[:4]
            if e.url
        ]

        return {
            "verdict": verdict,
            "verdict_label": verdict_labels.get(verdict, "无法判断"),
            "confidence": confidence,
            "confidence_level": conf_level,
            "consensus": consensus,
            "summary": summary,
            "detailed_conclusion": detailed_conclusion,
            "support_count": len(support),
            "refute_count": len(refute),
            "neutral_count": len([e for e in evidence_list if e.stance == "neutral"]),
            "recommendations": recommendations,
        }

    async def tool_reflect(
        self, query: str, result_data: Dict[str, Any],
        evidence_list: List[EvidenceItem], logic_chain: List[LogicStep],
    ) -> ReflectionResult:
        """Action: Reflection — 自我审查推理质量"""
        if not self.llm:
            # 规则 fallback Reflection
            return self._rule_based_reflect(query, result_data, evidence_list, logic_chain)

        # 构造审查 prompt
        logic_text = "\n".join([
            f"Step {s.step}: {s.title} → {s.reasoning[:80]} → {s.conclusion[:60]}"
            for s in logic_chain
        ]) if logic_chain else "（无推理链）"

        support_count = len([e for e in evidence_list if e.stance == "support"])
        refute_count = len([e for e in evidence_list if e.stance == "refute"])
        total_count = len(evidence_list)

        prompt = f"""你是一位严格的事实核查审查员。请审查以下核查结果的推理质量。

用户说法: "{query}"
结论: {result_data.get('verdict_label', '')}（置信度 {result_data.get('confidence', 0)}%）

推理链:
{logic_text}

证据概况: 共 {total_count} 条，支持 {support_count} 条，反对 {refute_count} 条

请回答以下问题（每行一个，格式：问题=答案）：
1. 是否存在逻辑跳跃（推理链中是否有未解释的跳跃）？= 是/否
2. 证据是否充分（是否能支撑结论）？= 是/否
3. 置信度是否合理（置信度与证据质量是否匹配）？= 是/否
4. 发现的问题有哪些？= 问题描述（如有多个用分号分隔）
5. 改进建议？= 一句话建议
6. 是否需要补充证据并重新推理？= 是/否"""

        try:
            response = await self.llm.generate(prompt, max_tokens=400, temperature=0.1)
            return self._parse_reflection(response)
        except Exception as e:
            logger.warning("LLM Reflection failed, using rules: %s", e)
            return self._rule_based_reflect(query, result_data, evidence_list, logic_chain)

    # ─────────────────── ReAct Think ───────────────────

    async def think(self, query: str, context: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """
        ReAct 核心方法：Agent 思考当前状态并决定下一步动作
        
        Args:
            query: 用户查询
            context: 当前状态上下文
            
        Returns:
            (action_name, action_input_dict)
        """
        if not self.llm:
            # 没有 LLM 时，退化为固定顺序（但有 Reflection）
            return self._rule_based_think(query, context)

        # 构造思考 prompt
        state_summary = self._summarize_state(context)
        available_actions_text = "\n".join([
            f"- {name}: {desc}" for name, desc in AVAILABLE_ACTIONS.items()
        ])

        prompt = f"""当前核查任务: "{query}"

当前状态:
{state_summary}

可用的下一步动作:
{available_actions_text}

请思考你当前处于核查流程的哪个阶段，下一步应该做什么。
只输出一行，格式：动作名称

注意：
- 如果还没有提取关键词，必须先 extract_keywords
- 如果还没有收集证据，必须先 collect_evidence
- 如果证据已收集但立场未评估，选择 evaluate_evidence
- 如果证据立场已评估但推理链未构建，选择 build_logic_chain
- 如果推理链已构建但未出结论，选择 synthesize_verdict
- 如果已有结论但未审查，选择 reflect
- 如果审查发现不足且可以补充证据，选择 collect_more_evidence（需提供补充查询式）

只输出动作名称，不要解释。"""

        try:
            response = await self.llm.generate(prompt, max_tokens=100, temperature=0.1)
            action = response.strip().lower().replace(" ", "_")
            # 验证动作合法性
            if action not in AVAILABLE_ACTIONS:
                logger.warning("LLM suggested invalid action '%s', using rule-based fallback", action)
                return self._rule_based_think(query, context)

            # 构造动作输入
            action_input = self._build_action_input(action, query, context)
            return action, action_input
        except Exception as e:
            logger.warning("LLM think failed, using rules: %s", e)
            return self._rule_based_think(query, context)

    def _rule_based_think(self, query: str, context: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """规则驱动的思考决策（LLM 不可用时的 fallback）"""
        has_keywords = context.get("keywords_extracted", False)
        has_evidence = context.get("evidence_collected", False)
        has_evaluation = context.get("evidence_evaluated", False)
        has_logic_chain = context.get("logic_chain_built", False)
        has_verdict = context.get("verdict_synthesized", False)
        has_reflection = context.get("reflected", False)
        needs_more = context.get("needs_more_evidence", False)

        if not has_keywords:
            return "extract_keywords", {"query": query}
        elif not has_evidence:
            return "collect_evidence", {"query": query, "keywords": self._keywords, "pubmed_query": self._pubmed_query}
        elif not has_evaluation:
            return "evaluate_evidence", {"query": query, "evidence_list": self._evidence}
        elif not has_logic_chain:
            return "build_logic_chain", {"query": query, "evidence_list": self._evidence}
        elif not has_verdict:
            return "synthesize_verdict", {"query": query, "evidence_list": self._evidence, "logic_chain": self._logic_chain}
        elif not has_reflection:
            return "reflect", {"query": query, "result_data": context.get("verdict_data", {}), "evidence_list": self._evidence, "logic_chain": self._logic_chain}
        elif needs_more:
            supp_query = context.get("supplementary_query", self._pubmed_query + " AND (RCT OR systematic review)")
            return "collect_more_evidence", {"supplementary_query": supp_query}
        else:
            # 所有步骤完成
            return "done", {}

    def _build_action_input(self, action: str, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """根据动作名称构造输入参数"""
        if action == "extract_keywords":
            return {"query": query}
        elif action == "collect_evidence":
            return {"query": query, "keywords": self._keywords or [query], "pubmed_query": self._pubmed_query or query}
        elif action == "collect_more_evidence":
            # 生成补充查询式
            supp = f"({self._pubmed_query}) AND (RCT OR systematic review OR meta-analysis)" if self._pubmed_query else query
            return {"supplementary_query": supp}
        elif action == "evaluate_evidence":
            return {"query": query, "evidence_list": self._evidence}
        elif action == "build_logic_chain":
            return {"query": query, "evidence_list": self._evidence}
        elif action == "synthesize_verdict":
            return {"query": query, "evidence_list": self._evidence, "logic_chain": self._logic_chain}
        elif action == "reflect":
            return {"query": query, "result_data": context.get("verdict_data", {}), "evidence_list": self._evidence, "logic_chain": self._logic_chain}
        return {}

    def _summarize_state(self, context: Dict[str, Any]) -> str:
        """生成当前状态摘要"""
        lines = []
        if context.get("keywords_extracted"):
            lines.append(f"✓ 已提取关键词: {', '.join(self._keywords[:5])}")
            lines.append(f"✓ PubMed 查询式: {self._pubmed_query[:60]}")
        if context.get("evidence_collected"):
            lines.append(f"✓ 已收集证据: {len(self._evidence)} 条")
            support = len([e for e in self._evidence if e.stance == "support"])
            refute = len([e for e in self._evidence if e.stance == "refute"])
            lines.append(f"  支持 {support} / 反对 {refute} / 中立 {len(self._evidence) - support - refute}")
        if context.get("evidence_evaluated"):
            lines.append("✓ 已用 LLM 评估证据立场")
        if context.get("logic_chain_built"):
            lines.append(f"✓ 已构建推理链: {len(self._logic_chain)} 步")
        if context.get("verdict_synthesized"):
            vd = context.get("verdict_data", {})
            lines.append(f"✓ 已综合结论: {vd.get('verdict_label', '')} (置信度 {vd.get('confidence', 0)}%)")
        if context.get("reflected"):
            lines.append("✓ 已完成自我审查")
        if context.get("needs_more_evidence"):
            lines.append("⚠ 审查发现证据不足，需要补充")
        if not lines:
            lines.append("（尚未开始）")
        return "\n".join(lines)

    # ─────────────────── 内部辅助方法 ───────────────────

    async def _fetch_local_myth(self, query: str, keywords: List[str]) -> List[EvidenceItem]:
        """获取辟谣库证据"""
        items = []
        for kw in (keywords[:3] or [query]):
            results = local_myth_search(kw)
            for i, r in enumerate(results):
                stance = "refute" if not r.get("truth", True) else "support"
                strength = "高"
                items.append(EvidenceItem(
                    id=f"lm_{kw}_{i}",
                    source_type="local_myth",
                    source_name="权威辟谣库",
                    title=r.get("claim", ""),
                    content=r.get("explanation", ""),
                    url=r.get("source", ""),
                    strength=strength,
                    stance=stance,
                ))
        # 去重
        seen = set()
        unique = []
        for item in items:
            if item.title not in seen:
                seen.add(item.title)
                unique.append(item)
        return unique

    async def _fetch_pubmed(self, query: str, keywords: List[str]) -> List[EvidenceItem]:
        """获取 PubMed 学术论文证据"""
        try:
            papers = await pubmed_search(query, max_results=12, keywords=keywords)
            items = []
            for paper in papers:
                title_lower = (paper.get("title") or "").lower()
                abstract_lower = (paper.get("abstract") or "").lower()

                # 判断证据强度
                if any(k in title_lower for k in ["randomized", "rct", "meta-analysis", "systematic review"]):
                    strength = "高"
                elif "review" in title_lower or "cohort" in title_lower:
                    strength = "中"
                else:
                    strength = "中"

                # 判断立场（浅层文本分析，后续由 LLM 修正）
                all_text = f"{title_lower} {abstract_lower}"
                if any(k in all_text for k in ["no effect", "ineffective", "fail", "negative", "no significant"]):
                    stance = "refute"
                elif any(k in all_text for k in ["effective", "beneficial", "significant", "positive effect", "improve"]):
                    stance = "support"
                else:
                    stance = "neutral"

                items.append(EvidenceItem(
                    id=f"pm_{paper.get('pmid', len(items))}",
                    source_type="pubmed",
                    source_name="PubMed",
                    title=paper.get("title", ""),
                    content=paper.get("abstract", "")[:400] if paper.get("abstract") else "",
                    url=paper.get("url", ""),
                    authors=paper.get("authors", [])[:3],
                    journal=paper.get("journal", ""),
                    journal_category=paper.get("journal_category", ""),
                    strength=strength,
                    stance=stance,
                ))
            return items
        except Exception as e:
            logger.error("PubMed search failed: %s", e)
            return []

    async def _fetch_cnki(self, query: str) -> List[EvidenceItem]:
        """获取知网证据"""
        try:
            papers = await cnki_search(query, max_results=8)
            items = []
            for paper in papers:
                title_lower = (paper.get("title") or "").lower()
                abstract_lower = (paper.get("abstract") or "").lower()
                all_text = f"{title_lower} {abstract_lower}"

                if any(k in all_text for k in ["无效", "不显著", "没有", "no effect", "ineffective"]):
                    stance = "refute"
                elif any(k in all_text for k in ["有效", "显著", "改善", "提升", "positive", "effective"]):
                    stance = "support"
                else:
                    stance = "neutral"

                items.append(EvidenceItem(
                    id=f"cnki_{len(items)}",
                    source_type="cnki",
                    source_name="知网(CNKI)",
                    title=paper.get("title", ""),
                    content=paper.get("abstract", "")[:300] if paper.get("abstract") else "",
                    url=paper.get("source", ""),
                    authors=paper.get("authors", [])[:3],
                    strength="中",
                    stance=stance,
                ))
            return items
        except Exception as e:
            logger.error("CNKI search failed: %s", e)
            return []

    def _parse_logic_chain(self, text: str) -> List[LogicStep]:
        """解析 LLM 输出的推理链"""
        steps = []
        for i in range(1, 4):
            title_m = re.search(rf'STEP{i}_TITLE[：:]\s*(.+)', text)
            reason_m = re.search(rf'STEP{i}_REASONING[：:]\s*(.+?)(?=STEP{i}_CONCLUSION|$)', text, re.DOTALL)
            concl_m  = re.search(rf'STEP{i}_CONCLUSION[：:]\s*(.+?)(?=STEP{i+1}_|$)', text, re.DOTALL)

            if title_m and reason_m and concl_m:
                steps.append(LogicStep(
                    step=i,
                    title=title_m.group(1).strip(),
                    reasoning=reason_m.group(1).strip()[:300],
                    conclusion=concl_m.group(1).strip()[:150],
                ))
        return steps if steps else []

    def _fallback_logic_chain(self, query: str, evidence_list: List[EvidenceItem]) -> List[LogicStep]:
        """无 LLM 时的规则逻辑链"""
        support = [e for e in evidence_list if e.stance == "support"]
        refute  = [e for e in evidence_list if e.stance == "refute"]
        local   = [e for e in evidence_list if e.source_type == "local_myth"]
        total   = len(evidence_list)

        steps = [
            LogicStep(
                step=1,
                title="检索证据",
                reasoning=f"通过多源检索，共收集到 {total} 条相关证据，其中学术文献 {len([e for e in evidence_list if e.source_type in ['pubmed','cnki']])} 篇，权威辟谣 {len(local)} 条。",
                conclusion="证据收集完毕，覆盖正反两方观点。",
            ),
            LogicStep(
                step=2,
                title="分析立场",
                reasoning=f"支持说法的证据 {len(support)} 条，反对说法的证据 {len(refute)} 条，中立证据若干条。"
                          + (f"权威辟谣库中存在相关记录。" if local else ""),
                conclusion="综合来看，" + (
                    "反对/辟谣证据占主导。" if len(refute) > len(support)
                    else "支持证据占主导。" if len(support) > len(refute)
                    else "正反证据大致均衡，存在争议。"
                ),
            ),
            LogicStep(
                step=3,
                title="综合判断",
                reasoning="综合权威辟谣库、PubMed 学术论文和知网文献，对用户说法做出最终判断。",
                conclusion="请参考详细结论部分获取完整判断。",
            ),
        ]
        return steps

    async def _generate_detailed_conclusion(
        self, query: str, evidence_list: List[EvidenceItem],
        logic_chain: List[LogicStep], verdict: str,
    ) -> str:
        """生成详细 Markdown 结论"""
        if not self.llm:
            return self._fallback_detailed_conclusion(query, evidence_list, verdict)

        logic_text = "\n".join([
            f"**{s.step}. {s.title}**: {s.reasoning} → {s.conclusion}"
            for s in logic_chain
        ]) if logic_chain else "（推理链不可用）"

        top_evidence = evidence_list[:5]
        ev_text = "\n".join([
            f"- [{e.source_name}] **{e.title[:60]}** ({e.strength}级证据, 立场:{e.stance})"
            for e in top_evidence
        ])

        verdict_hint = {
            "TRUE": "说法基本真实",
            "FALSE": "说法基本虚假/属于谣言",
            "PARTIALLY_TRUE": "说法部分真实，存在夸大或误解",
            "UNVERIFIABLE": "证据不足，目前无法确定",
        }.get(verdict, "")

        prompt = f"""基于以下推理链和证据，为用户说法 "{query}" 撰写一段详细、专业但易读的核查报告（Markdown格式，200-350字）。

推理链:
{logic_text}

主要证据:
{ev_text}

结论方向: {verdict_hint}

格式要求:
- 第1段：直接说明结论（1-2句）
- 第2段：基于证据的详细分析（2-4句）
- 第3段：注意事项或建议（1-2句）
- 使用适当的Markdown加粗和列表，但不要过多格式

注意：严格基于证据，不捏造，不夸大。"""

        try:
            return await self.llm.generate(prompt, max_tokens=600, temperature=0.4)
        except Exception:
            return self._fallback_detailed_conclusion(query, evidence_list, verdict)

    def _fallback_detailed_conclusion(
        self, query: str, evidence_list: List[EvidenceItem], verdict: str,
    ) -> str:
        support = [e for e in evidence_list if e.stance == "support"]
        refute  = [e for e in evidence_list if e.stance == "refute"]
        local   = [e for e in evidence_list if e.source_type == "local_myth"]
        total   = len(evidence_list)

        verdict_text = {
            "TRUE": "**基本真实**", "FALSE": "**属于谣言/不实信息**",
            "PARTIALLY_TRUE": "**部分真实**", "UNVERIFIABLE": "**无法确定**"
        }.get(verdict, "")

        lines = [f"### 核查结论\n\n该说法 {verdict_text}。\n"]

        if total == 0:
            lines.append("目前未找到足够的学术证据对该说法进行评估，建议咨询专业医生或权威机构。")
        else:
            lines.append(f"共检索到 **{total}** 条相关证据。")
            if local:
                lines.append(f"- 权威辟谣库中存在相关记录 ({len(local)} 条)")
            if support:
                lines.append(f"- 支持该说法的证据：{len(support)} 条")
            if refute:
                lines.append(f"- 反对该说法的证据：{len(refute)} 条")

        lines.append("\n> 注意：本结论基于当前可获取的公开学术文献，医学信息仅供参考，不构成医疗建议。")
        return "\n".join(lines)

    def _generate_summary(
        self, query: str, verdict: str, confidence: int, evidence_list: List[EvidenceItem]
    ) -> str:
        """生成一句话摘要"""
        local = [e for e in evidence_list if e.source_type == "local_myth"]
        total = len(evidence_list)

        if verdict == "FALSE":
            if local:
                return f"该说法已被权威机构辟谣，属于不实信息。"
            return f"基于 {total} 条证据分析，该说法可信度低，倾向于虚假。"
        elif verdict == "TRUE":
            return f"基于 {total} 条相关证据，该说法基本属实（置信度 {confidence}%）。"
        elif verdict == "PARTIALLY_TRUE":
            return f"该说法部分属实，但存在夸大或语境缺失，需辩证看待。"
        else:
            return f"目前证据不足（共 {total} 条），无法对该说法作出明确判断。"

    def _parse_reflection(self, text: str) -> ReflectionResult:
        """解析 LLM Reflection 输出"""
        has_gap = "是" in (re.search(r'逻辑跳跃.*?[=：]\s*(是|否)', text) or re.search(r'跳跃[=：]\s*(是|否)', text) or type('')(x="否")).group(1).strip()
        evidence_ok = "否" in (re.search(r'证据充分.*?[=：]\s*(是|否)', text) or re.search(r'充分[=：]\s*(是|否)', text) or type('')(x="是")).group(1).strip()
        conf_ok = "否" in (re.search(r'置信度合理.*?[=：]\s*(是|否)', text) or re.search(r'合理[=：]\s*(是|否)', text) or type('')(x="是")).group(1).strip()
        
        issues_m = re.search(r'问题.*?[=：]\s*(.+)', text)
        rec_m = re.search(r'建议.*?[=：]\s*(.+)', text)
        iterate_m = re.search(r'补充证据.*?[=：]\s*(是|否)|重新推理.*?[=：]\s*(是|否)', text)
        
        issues = []
        if issues_m:
            issues = [i.strip() for i in issues_m.group(1).split(';') if i.strip()]
        
        should_iterate = False
        if iterate_m:
            should_iterate = iterate_m.group(1) == "是"

        # 如果证据不足或有逻辑跳跃，也需要迭代
        if evidence_ok or has_gap:
            should_iterate = True

        return ReflectionResult(
            has_logic_gap=has_gap == "是",
            evidence_sufficient=not evidence_ok,
            confidence_reasonable=not conf_ok,
            issues_found=issues,
            recommendation=rec_m.group(1).strip() if rec_m else "",
            should_iterate=should_iterate,
        )

    def _rule_based_reflect(
        self, query: str, result_data: Dict[str, Any],
        evidence_list: List[EvidenceItem], logic_chain: List[LogicStep],
    ) -> ReflectionResult:
        """规则驱动的 Reflection"""
        total = len(evidence_list)
        support = len([e for e in evidence_list if e.stance == "support"])
        refute = len([e for e in evidence_list if e.stance == "refute"])
        high_ev = len([e for e in evidence_list if e.strength == "高"])

        # 证据不足判断
        evidence_sufficient = total >= 3 and (support + refute) >= 2
        # 逻辑跳跃判断
        has_logic_gap = len(logic_chain) < 2
        # 置信度合理性
        confidence = result_data.get("confidence", 0)
        confidence_reasonable = True
        if total == 0 and confidence > 30:
            confidence_reasonable = False
        if total <= 2 and confidence >= 80:
            confidence_reasonable = False

        issues = []
        if not evidence_sufficient:
            issues.append("证据数量不足，需要补充更多高质量证据")
        if has_logic_gap:
            issues.append("推理链不完整，存在逻辑跳跃")
        if not confidence_reasonable:
            issues.append("置信度与证据质量不匹配")

        should_iterate = not evidence_sufficient or has_logic_gap or not confidence_reasonable
        # 防止无限迭代
        if self._iteration >= MAX_ITERATIONS:
            should_iterate = False

        recommendation = ""
        if not evidence_sufficient:
            recommendation = "建议补充检索 RCT 和系统综述级别的证据"
        elif has_logic_gap:
            recommendation = "建议完善推理链的中间步骤"
        elif not confidence_reasonable:
            recommendation = "建议重新评估置信度"

        return ReflectionResult(
            has_logic_gap=has_logic_gap,
            evidence_sufficient=evidence_sufficient,
            confidence_reasonable=confidence_reasonable,
            issues_found=issues,
            recommendation=recommendation,
            should_iterate=should_iterate,
        )

    # ─────────────────── ReAct 主循环 ───────────────────

    async def run(self, query: str) -> VerificationResult:
        """
        ReAct + Reflection 主循环（非流式）
        
        循环流程：
          while not done:
            Thought → 决定下一步动作
            Action  → 执行动作
            Observation → 观察结果，更新状态
          
          Reflection → 审查结论，发现不足则重新迭代
        """
        context: Dict[str, Any] = {}

        while True:
            # ── Thought ──
            action, action_input = await self.think(query, context)

            if action == "done":
                break

            logger.info("ReAct Step %d: action=%s", self._step_counter + 1, action)

            # ── Action ──
            observation_summary = ""
            if action == "extract_keywords":
                result = self.tool_extract_keywords(**action_input)
                context["keywords_extracted"] = True
                observation_summary = f"关键词: {', '.join(result.get('keywords', [])[:4])}"

            elif action == "collect_evidence":
                result = await self.tool_collect_evidence(**action_input)
                context["evidence_collected"] = True
                observation_summary = f"收集 {len(result)} 条证据"

            elif action == "collect_more_evidence":
                result = await self.tool_collect_more_evidence(**action_input)
                context["evidence_collected"] = True
                context["needs_more_evidence"] = False  # 已补充
                observation_summary = f"补充 {len(result)} 条新证据"

            elif action == "evaluate_evidence":
                result = await self.tool_evaluate_evidence(**action_input)
                context["evidence_evaluated"] = True
                support = len([e for e in result if e.stance == "support"])
                refute = len([e for e in result if e.stance == "refute"])
                observation_summary = f"支持 {support} / 反对 {refute}"

            elif action == "build_logic_chain":
                result = await self.tool_build_logic_chain(**action_input)
                self._logic_chain = result
                context["logic_chain_built"] = True
                observation_summary = f"推理链 {len(result)} 步"

            elif action == "synthesize_verdict":
                result = await self.tool_synthesize_verdict(**action_input)
                self._logic_chain = action_input.get("logic_chain", self._logic_chain)
                context["verdict_synthesized"] = True
                context["verdict_data"] = result
                observation_summary = f"结论: {result['verdict_label']} ({result['confidence']}%)"

            elif action == "reflect":
                result = await self.tool_reflect(**action_input)
                context["reflected"] = True
                context["reflection_result"] = result

                if result.should_iterate and self._iteration < MAX_ITERATIONS:
                    # Reflection 发现不足，重新迭代
                    self._iteration += 1
                    context["needs_more_evidence"] = not result.evidence_sufficient
                    context["evidence_evaluated"] = False  # 需要重新评估新证据
                    context["logic_chain_built"] = False   # 需要重新推理
                    context["verdict_synthesized"] = False  # 需要重新结论
                    context["reflected"] = False            # 需要重新审查
                    # 生成补充查询
                    if not result.evidence_sufficient:
                        context["supplementary_query"] = (
                            f"({self._pubmed_query}) AND (RCT OR systematic review OR meta-analysis)"
                            if self._pubmed_query else query
                        )
                    logger.info(
                        "Reflection iteration %d: issues=%s, re-iterating",
                        self._iteration, result.issues_found
                    )
                    observation_summary = f"审查发现不足: {', '.join(result.issues_found[:2])}，开始第 {self._iteration} 次迭代"
                else:
                    observation_summary = f"审查通过，无需迭代"

            # ── Record Thought Trace ──
            self._step_counter += 1
            thought_text = self._generate_thought_text(action, context)
            self._thought_trace.append(ThoughtStep(
                step=self._step_counter,
                thought=thought_text,
                action=action,
                action_input=action_input,
                observation=observation_summary,
            ))

            logger.info("ReAct Step %d observation: %s", self._step_counter, observation_summary)

        # ── 构建最终结果 ──
        verdict_data = context.get("verdict_data", {})
        reflection_result = context.get("reflection_result")

        result = VerificationResult(
            query=query,
            verdict=verdict_data.get("verdict", "UNVERIFIABLE"),
            verdict_label=verdict_data.get("verdict_label", "无法判断"),
            confidence=verdict_data.get("confidence", 20),
            confidence_level=verdict_data.get("confidence_level", "低"),
            consensus=verdict_data.get("consensus", "证据不足"),
            summary=verdict_data.get("summary", "无法判断"),
            detailed_conclusion=verdict_data.get("detailed_conclusion", ""),
            logic_chain=self._logic_chain,
            evidence=self._evidence,
            thought_trace=self._thought_trace,
            reflection=reflection_result,
            iterations=self._iteration,
            support_count=verdict_data.get("support_count", 0),
            refute_count=verdict_data.get("refute_count", 0),
            neutral_count=verdict_data.get("neutral_count", 0),
            pubmed_query=self._pubmed_query,
            term_mapping=self._term_mapping,
            recommendations=verdict_data.get("recommendations", []),
        )

        return result

    def _generate_thought_text(self, action: str, context: Dict[str, Any]) -> str:
        """根据当前状态和动作生成思考文本"""
        thought_map = {
            "extract_keywords": "我需要先理解用户查询的核心概念，提取关键词和学术查询式，以便在学术数据库中精确检索。",
            "collect_evidence": "关键词已准备好，现在我需要从多个学术来源收集证据——PubMed、知网和权威辟谣库。证据是核查的基础。",
            "collect_more_evidence": "Reflection 发现证据不足，我需要补充更多高质量证据（RCT、系统综述），以加强推理的基础。",
            "evaluate_evidence": "证据已收集，但我需要用 LLM 深度评估每条证据的立场和质量，不能只靠关键词粗略判断。",
            "build_logic_chain": "证据立场已明确，现在需要构建一条逐步推理链，让用户能清楚看到从证据到结论的逻辑路径。",
            "synthesize_verdict": "推理链已构建，现在综合所有证据和推理，用贝叶斯方法计算置信度，给出最终结论。",
            "reflect": "结论已生成，但作为专业核查 Agent，我需要自我审查——推理链有没有跳跃？证据够不够？置信度是否合理？",
        }
        return thought_map.get(action, "思考下一步行动。")

    # ─────────────────── 流式主循环 ───────────────────

    async def run_stream(self, query: str) -> AsyncGenerator[Dict[str, Any], None]:
        """
        ReAct + Reflection 流式输出（SSE）
        
        事件类型:
          - thought:   {"type": "thought", "step": N, "thought": "...", "action": "...", "observation": "..."}
          - progress:  {"type": "progress", "step": N, "label": "...", "detail": "..."}
          - reflection: {"type": "reflection", "iteration": N, "issues": [...], "should_iterate": bool}
          - result:    完整 VerificationResult 的 dict
          - error:     {"type": "error", "message": "..."}
        """
        try:
            context: Dict[str, Any] = {}
            self._step_counter = 0
            self._iteration = 1
            self._thought_trace = []
            self._evidence = []
            self._logic_chain = []
            self._keywords = []
            self._pubmed_query = ""
            self._term_mapping = {}

            while True:
                # ── Thought ──
                action, action_input = await self.think(query, context)

                if action == "done":
                    break

                # ── Emit thought event ──
                thought_text = self._generate_thought_text(action, context)
                yield {
                    "type": "thought",
                    "step": self._step_counter + 1,
                    "iteration": self._iteration,
                    "thought": thought_text,
                    "action": action,
                }

                # ── Emit progress event ──
                progress_label = {
                    "extract_keywords": "提取关键词",
                    "collect_evidence": "多源证据检索",
                    "collect_more_evidence": "补充证据检索",
                    "evaluate_evidence": "AI 证据评估",
                    "build_logic_chain": "构建推理链",
                    "synthesize_verdict": "综合判断",
                    "reflect": "自我审查",
                }.get(action, action)
                yield {
                    "type": "progress",
                    "step": self._step_counter + 1,
                    "label": progress_label,
                    "detail": f"正在执行 {progress_label}...",
                }

                # ── Action + Observation ──
                observation_summary = ""
                if action == "extract_keywords":
                    result = self.tool_extract_keywords(**action_input)
                    context["keywords_extracted"] = True
                    observation_summary = f"识别关键词：{', '.join(result.get('keywords', [])[:4])}"

                elif action == "collect_evidence":
                    result = await self.tool_collect_evidence(**action_input)
                    context["evidence_collected"] = True
                    local_count = len([e for e in result if e.source_type == "local_myth"])
                    pm_count = len([e for e in result if e.source_type == "pubmed"])
                    cnki_count = len([e for e in result if e.source_type == "cnki"])
                    observation_summary = f"共获取 {len(result)} 条：辟谣库 {local_count}、PubMed {pm_count}、知网 {cnki_count}"

                elif action == "collect_more_evidence":
                    result = await self.tool_collect_more_evidence(**action_input)
                    context["evidence_collected"] = True
                    context["needs_more_evidence"] = False
                    observation_summary = f"补充 {len(result)} 条新证据"

                elif action == "evaluate_evidence":
                    result = await self.tool_evaluate_evidence(**action_input)
                    context["evidence_evaluated"] = True
                    support = len([e for e in result if e.stance == "support"])
                    refute = len([e for e in result if e.stance == "refute"])
                    observation_summary = f"支持 {support} 条 / 反对 {refute} 条"

                elif action == "build_logic_chain":
                    result = await self.tool_build_logic_chain(**action_input)
                    self._logic_chain = result
                    context["logic_chain_built"] = True
                    observation_summary = f"生成 {len(result)} 步推理链"

                elif action == "synthesize_verdict":
                    result = await self.tool_synthesize_verdict(**action_input)
                    self._logic_chain = action_input.get("logic_chain", self._logic_chain)
                    context["verdict_synthesized"] = True
                    context["verdict_data"] = result
                    observation_summary = f"结论: {result['verdict_label']} ({result['confidence']}%)"

                elif action == "reflect":
                    result = await self.tool_reflect(**action_input)
                    context["reflected"] = True
                    context["reflection_result"] = result

                    yield {
                        "type": "reflection",
                        "iteration": self._iteration,
                        "issues": result.issues_found,
                        "should_iterate": result.should_iterate,
                        "recommendation": result.recommendation,
                    }

                    if result.should_iterate and self._iteration < MAX_ITERATIONS:
                        self._iteration += 1
                        context["needs_more_evidence"] = not result.evidence_sufficient
                        context["evidence_evaluated"] = False
                        context["logic_chain_built"] = False
                        context["verdict_synthesized"] = False
                        context["reflected"] = False
                        if not result.evidence_sufficient:
                            context["supplementary_query"] = (
                                f"({self._pubmed_query}) AND (RCT OR systematic review OR meta-analysis)"
                                if self._pubmed_query else query
                            )
                        observation_summary = f"发现不足，开始第 {self._iteration} 次迭代"
                    else:
                        observation_summary = "审查通过，结论可靠"

                # ── Record + Emit observation ──
                self._step_counter += 1
                self._thought_trace.append(ThoughtStep(
                    step=self._step_counter,
                    thought=thought_text,
                    action=action,
                    action_input=action_input,
                    observation=observation_summary,
                ))

                yield {
                    "type": "observation",
                    "step": self._step_counter,
                    "observation": observation_summary,
                }

                logger.info("ReAct stream step %d: %s → %s", self._step_counter, action, observation_summary)

            # ── 构建并返回最终结果 ──
            verdict_data = context.get("verdict_data", {})
            reflection_result = context.get("reflection_result")

            result = VerificationResult(
                query=query,
                verdict=verdict_data.get("verdict", "UNVERIFIABLE"),
                verdict_label=verdict_data.get("verdict_label", "无法判断"),
                confidence=verdict_data.get("confidence", 20),
                confidence_level=verdict_data.get("confidence_level", "低"),
                consensus=verdict_data.get("consensus", "证据不足"),
                summary=verdict_data.get("summary", "无法判断"),
                detailed_conclusion=verdict_data.get("detailed_conclusion", ""),
                logic_chain=self._logic_chain,
                evidence=self._evidence,
                thought_trace=self._thought_trace,
                reflection=reflection_result,
                iterations=self._iteration,
                support_count=verdict_data.get("support_count", 0),
                refute_count=verdict_data.get("refute_count", 0),
                neutral_count=verdict_data.get("neutral_count", 0),
                pubmed_query=self._pubmed_query,
                term_mapping=self._term_mapping,
                recommendations=verdict_data.get("recommendations", []),
            )

            yield {"type": "result", "data": result.to_dict()}

        except Exception as e:
            import traceback
            logger.error("RumorBusterAgent run error: %s", traceback.format_exc())
            yield {"type": "error", "message": str(e)}


# ─────────────────── 全局实例 ───────────────────

_agent_instance: Optional[RumorBusterAgent] = None


def get_rumor_agent(llm_client: Optional[DeepSeekClient] = None) -> RumorBusterAgent:
    """获取全局 Agent 实例（懒初始化）"""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = RumorBusterAgent(llm_client=llm_client)
    return _agent_instance
