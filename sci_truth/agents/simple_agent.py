"""
sci_truth.agents.simple_agent — SimpleAgent
=============================================
一次性验证 Agent：提取关键词 → 多源搜索 → 贝叶斯计算 → 结论。
不做循环迭代，适合快速回答。
"""
from typing import Any, Dict, List, Optional, AsyncIterator
import logging

from ..core.agent import BaseAgent
from ..core.llm import BaseLLM
from ..core.message import SystemMessage
from ..models.verification import (
    VerificationResult, ReflectionResult, Verdict,
    VERDICT_LABELS, VERDICT_ICONS,
)
from ..models.evidence import EvidenceItem, LogicStep
from ..tools.registry import ToolRegistry
from ..tools.builtin.pubmed_search import PubMedSearchTool
from ..tools.builtin.cnki_search import CNKISearchTool
from ..tools.builtin.myth_database import MythDatabaseTool
from ..tools.builtin.keyword_extract import KeywordExtractTool
from ..utils.bayesian import BayesianConfidenceCalculator

logger = logging.getLogger("sci_truth.agent.simple")


class SimpleAgent(BaseAgent):
    """一次性的谣言鉴别 Agent

    流程:
      1. 关键词提取 (keyword_extract)
      2. 多源证据检索 (pubmed_search + cnki_search + myth_database)
      3. 贝叶斯置信度计算
      4. 规则引擎判定

    适用场景: 快速验证，不需要多轮推理
    """

    name: str = "simple"
    description: str = "一次性谣言鉴别 Agent"

    def __init__(self, llm: Optional[BaseLLM] = None, tools: Optional[ToolRegistry] = None):
        super().__init__(llm=llm, tools=tools)

        # 注册默认工具
        self.tools.register(KeywordExtractTool(), category="search")
        self.tools.register(MythDatabaseTool(), category="search")
        self.tools.register(PubMedSearchTool(), category="search")
        self.tools.register(CNKISearchTool(), category="search")

        self.bayesian = BayesianConfidenceCalculator()

    # ── 主入口 ──

    async def run(self, query: str, **kwargs) -> Dict[str, Any]:
        await self.on_start(query)

        try:
            result = await self._verify(query)
            result.claim = query
            result.agent_type = self.name
            return await self.on_finish(result.to_dict())
        except Exception as e:
            await self.on_error(e, context="simple_verify")
            return self._error_result(query, str(e)).to_dict()

    async def run_stream(self, query: str, **kwargs) -> AsyncIterator[Dict[str, Any]]:
        yield {"type": "progress", "step": 1, "label": "提取关键词", "detail": f"分析: {query[:40]}"}
        result = await self.run(query, **kwargs)
        yield {"type": "result", "data": result}

    # ── 核心逻辑 ──

    async def _verify(self, query: str) -> VerificationResult:
        # Step 1: 关键词提取
        kw_tool = self.tools.get("keyword_extract")
        kw_result = await kw_tool.execute(claim=query)
        keywords = kw_result.get("keywords", [])
        pubmed_query = kw_result.get("pubmed_query", query)

        # Step 2: 多源并发检索
        import asyncio

        myth_tool = self.tools.get("myth_database")
        pubmed_tool = self.tools.get("pubmed_search")
        cnki_tool = self.tools.get("cnki_search")

        tasks = [
            myth_tool.execute(query=query),
            pubmed_tool.execute(query=pubmed_query, max_results=8, keywords=keywords),
            cnki_tool.execute(query=query, max_results=6),
        ]
        myth_result, pubmed_result, cnki_result = await asyncio.gather(*tasks)

        # Step 3: 合并证据
        evidence = self._merge_evidence(myth_result, pubmed_result, cnki_result)

        # Step 4: 贝叶斯置信度
        confidence, consensus, confidence_level = self.bayesian.calculate(evidence)

        # Step 5: 判定结论
        verdict = self._determine_verdict(evidence, confidence)

        # Step 6: 构建逻辑链
        logic_chain = self._build_logic_chain(query, evidence, keywords, confidence)

        return VerificationResult(
            verdict=verdict,
            confidence=confidence,
            confidence_level=confidence_level,
            summary=self._make_summary(query, verdict, confidence),
            detailed_conclusion=self._build_markdown_conclusion(
                query, verdict, confidence, evidence, logic_chain
            ),
            consensus=consensus,
            evidence=evidence,
            logic_chain=logic_chain,
            thought_trace=[],
            reflection=ReflectionResult(),
            iterations=1,
            recommendations=self._pick_recommendations(evidence)
        )

    # ── 辅助方法 ──

    def _merge_evidence(self, myth: Dict, pubmed: Dict, cnki: Dict) -> List[EvidenceItem]:
        items = []
        idx = 0

        # 辟谣库最高优先级
        for r in myth.get("results", []):
            idx += 1
            items.append(EvidenceItem(
                id=f"myth_{idx}",
                source_type="myth_database",
                source_name="权威辟谣库",
                title=r.get("claim", r.get("title", "")),
                content=r.get("verdict", r.get("content", "")),
                url="",
                stance="refute" if r.get("is_myth", True) else "support",
                strength="高",
            ))

        # PubMed
        for r in pubmed.get("results", []):
            idx += 1
            stance = self._infer_stance_from_title(r.get("title", ""))
            items.append(EvidenceItem(
                id=f"pubmed_{idx}",
                source_type="pubmed",
                source_name="PubMed",
                title=r.get("title", ""),
                content=r.get("content", r.get("abstract", "")),
                url=r.get("url", ""),
                stance=stance,
                strength=self._infer_strength(r),
            ))

        # 知网
        for r in cnki.get("results", []):
            idx += 1
            items.append(EvidenceItem(
                id=f"cnki_{idx}",
                source_type="cnki",
                source_name="知网 CNKI",
                title=r.get("title", ""),
                content=r.get("content", ""),
                url=r.get("url", ""),
                stance="neutral",
                strength="中",
            ))

        return items

    def _determine_verdict(self, evidence: List[EvidenceItem], confidence: int) -> str:
        # 辟谣库命中 → 直接判 FALSE
        for ev in evidence:
            if ev.source_type == "myth_database" and ev.stance == "refute":
                return Verdict.FALSE

        support = sum(1 for e in evidence if e.stance == "support")
        refute = sum(1 for e in evidence if e.stance == "refute")
        neutral = sum(1 for e in evidence if e.stance == "neutral")

        if len(evidence) == 0:
            return Verdict.UNVERIFIABLE
        if support > refute * 2:
            return Verdict.TRUE
        if refute > support * 2:
            return Verdict.FALSE
        if support > 0 or refute > 0:
            return Verdict.PARTIALLY_TRUE
        if neutral >= 1:
            return Verdict.UNVERIFIABLE
        return Verdict.UNVERIFIABLE

    def _infer_stance_from_title(self, title: str) -> str:
        tl = title.lower()
        positive = ["effective", "significant", "improvement", "benefit", "positive"]
        negative = ["no effect", "ineffective", "harmful", "risk", "negative"]
        for w in positive:
            if w in tl:
                return "support"
        for w in negative:
            if w in tl:
                return "refute"
        return "neutral"

    def _infer_strength(self, result: Dict) -> str:
        tl = result.get("title", "").lower()
        high_signals = ["randomized", "meta-analysis", "systematic review", "rct"]
        low_signals = ["case report", "opinion", "letter"]
        for s in high_signals:
            if s in tl:
                return "高"
        for s in low_signals:
            if s in tl:
                return "低"
        return "中"

    def _build_logic_chain(self, query: str, evidence: List[EvidenceItem],
                           keywords: List[str], confidence: int) -> List[LogicStep]:
        return [
            LogicStep(step=1, title="关键词解析",
                      reasoning=f"提取核心关键词: {'、'.join(keywords) if keywords else query}",
                      conclusion=f"确定检索方向为相关学术领域"),
            LogicStep(step=2, title="证据收集",
                      reasoning=f"检索到 {len(evidence)} 条相关证据",
                      conclusion=f"可进行分析评估"),
            LogicStep(step=3, title="综合判定",
                      reasoning=f"基于 {len(evidence)} 条证据的后验置信度为 {confidence}%",
                      conclusion=self._make_summary(query, self._determine_verdict(evidence, confidence), confidence)),
        ]

    def _make_summary(self, query: str, verdict: str, confidence: int) -> str:
        icon = VERDICT_ICONS.get(verdict, "")
        label = VERDICT_LABELS.get(verdict, verdict)
        return f'{icon} 关于「{query}」的说法：**{label}**（置信度 {confidence}%）'

    def _build_markdown_conclusion(
        self, query: str, verdict: str, confidence: int,
        evidence: List[EvidenceItem], logic_chain: List[LogicStep],
    ) -> str:
        lines = [
            f"## 鉴别结论",
            f"",
            self._make_summary(query, verdict, confidence),
            f"",
            f"### 证据分析",
            f"",
            f"共检索到 **{len(evidence)}** 条相关证据，结论为 **{VERDICT_LABELS.get(verdict, verdict)}**。",
        ]

        if confidence >= 70:
            lines.append("该结论有较高置信度，可信度较强。")
        elif confidence >= 40:
            lines.append("该结论置信度为中等，建议参考更多来源。")
        else:
            lines.append("当前证据较少，结论仅供参考。")

        return "\n".join(lines)

    def _pick_recommendations(self, evidence: List[EvidenceItem]) -> List[Dict[str, str]]:
        recs = []
        for ev in evidence[:3]:
            if ev.url:
                recs.append({
                    "title": ev.title,
                    "url": ev.url,
                    "source": ev.source_name,
                    "strength": ev.strength,
                })
        return recs

    def _error_result(self, query: str, error: str) -> VerificationResult:
        return VerificationResult(
            verdict=Verdict.UNVERIFIABLE,
            confidence=0,
            confidence_level="低",
            summary=f"验证出错: {error}",
            detailed_conclusion=f"处理「{query}」时发生错误: {error}",
            consensus="证据不足",
            claim=query,
            agent_type=self.name,
        )


# ── 工厂 ──

_simple_agent: Optional[SimpleAgent] = None


def get_simple_agent(llm_client=None) -> SimpleAgent:
    global _simple_agent
    if _simple_agent is None:
        _simple_agent = SimpleAgent(llm=llm_client)
    return _simple_agent
