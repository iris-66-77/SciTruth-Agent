"""
sci_truth.agents.plan_solve_agent — PlanSolveAgent
=====================================================
Plan-then-Solve 范式: 先规划 → 再执行
用于兼容旧版 plan-execute-aggregate 管线。
"""
from typing import Any, Dict, List, Optional, AsyncIterator
import logging

from ..core.agent import BaseAgent
from ..core.llm import BaseLLM
from ..models.verification import (
    VerificationResult, ReflectionResult, Verdict,
    VERDICT_LABELS,
)
from ..models.evidence import EvidenceItem, LogicStep
from ..tools.registry import ToolRegistry
from ..utils.bayesian import BayesianConfidenceCalculator

logger = logging.getLogger("sci_truth.agent.plan_solve")


class PlanSolveAgent(BaseAgent):
    """Plan-then-Solve Agent — 先规划再执行

    流程:
      1. Plan: 分析 query，生成检索计划
      2. Solve: 按计划执行各步骤
      3. Aggregate: 汇总结果做出判定

    兼容旧版 app/agent/ 下的 planner + executor + aggregator。
    """

    name: str = "plan_solve"
    description: str = "Plan-then-Solve 规划执行 Agent"

    def __init__(self, llm: Optional[BaseLLM] = None, tools: Optional[ToolRegistry] = None):
        super().__init__(llm=llm, tools=tools)
        self.bayesian = BayesianConfidenceCalculator()

    # ── 主入口 ──

    async def run(self, query: str, **kwargs) -> Dict[str, Any]:
        await self.on_start(query)

        try:
            result = await self._plan_solve(query)
            result.claim = query
            result.agent_type = self.name
            return await self.on_finish(result.to_dict())
        except Exception as e:
            await self.on_error(e, context="plan_solve")
            return self._error_result(query, str(e)).to_dict()

    async def run_stream(self, query: str, **kwargs) -> AsyncIterator[Dict[str, Any]]:
        # Plan phase
        yield {"type": "progress", "step": 1, "label": "规划阶段", "detail": "分析说法，制定检索计划"}

        plan = self._plan(query)
        plan_steps = len(plan) + 1  # plan steps + aggregate

        # Solve phase
        all_evidence: List[EvidenceItem] = []
        for i, step in enumerate(plan):
            yield {"type": "progress", "step": i + 2, "label": step["label"], "detail": step["description"]}

            if step["tool"] and self.tools.get(step["tool"]):
                tool = self.tools.get(step["tool"])
                result = await tool.execute(**step.get("params", {}))
                # extract evidence items
                self._collect_evidence(all_evidence, result)

        # Aggregate phase
        yield {"type": "progress", "step": plan_steps + 1, "label": "汇总判定", "detail": "综合所有证据做出结论"}
        result = await self._aggregate(query, all_evidence)
        yield {"type": "result", "data": result.to_dict()}

    # ── Plan ──

    def _plan(self, query: str) -> List[Dict[str, Any]]:
        """生成执行计划"""
        plan = []

        if "keyword_extract" in self.tools:
            plan.append({
                "step": 1,
                "label": "提取关键词",
                "description": f"分析: '{query[:30]}'",
                "tool": "keyword_extract",
                "params": {"claim": query},
            })

        if "myth_database" in self.tools:
            plan.append({
                "step": len(plan) + 1,
                "label": "查询辟谣库",
                "description": "查询权威辟谣数据库",
                "tool": "myth_database",
                "params": {"query": query},
            })

        if "pubmed_search" in self.tools:
            plan.append({
                "step": len(plan) + 1,
                "label": "PubMed 检索",
                "description": "搜索国际学术文献",
                "tool": "pubmed_search",
                "params": {"query": query, "max_results": 8},
            })

        if "cnki_search" in self.tools:
            plan.append({
                "step": len(plan) + 1,
                "label": "知网检索",
                "description": "搜索中文学术文献",
                "tool": "cnki_search",
                "params": {"query": query, "max_results": 6},
            })

        return plan

    # ── Solve ──

    async def _plan_solve(self, query: str) -> VerificationResult:
        plan = self._plan(query)
        all_evidence: List[EvidenceItem] = []

        for step in plan:
            tool = self.tools.get(step["tool"])
            if tool:
                try:
                    result = await tool.execute(**step.get("params", {}))
                    self._collect_evidence(all_evidence, result)
                except Exception as e:
                    logger.warning("步骤 %s 失败: %s", step["tool"], e)

        return await self._aggregate(query, all_evidence)

    # ── Aggregate ──

    async def _aggregate(self, query: str, evidence: List[EvidenceItem]) -> VerificationResult:
        confidence, consensus, level = self.bayesian.calculate(evidence)
        support = sum(1 for e in evidence if e.stance == "support")
        refute = sum(1 for e in evidence if e.stance == "refute")

        for ev in evidence:
            if ev.source_type == "myth_database" and ev.stance == "refute":
                verdict = Verdict.FALSE
                confidence = max(confidence, 90)
                break
        else:
            if support > refute * 2:
                verdict = Verdict.TRUE
            elif refute > support * 2:
                verdict = Verdict.FALSE
            elif support > 0 or refute > 0:
                verdict = Verdict.PARTIALLY_TRUE
            else:
                verdict = Verdict.UNVERIFIABLE

        return VerificationResult(
            verdict=verdict,
            confidence=confidence,
            confidence_level=level,
            summary=f"「{query}」判定为 {VERDICT_LABELS.get(verdict, verdict)}",
            detailed_conclusion=self._build_conclusion(query, verdict, confidence, evidence),
            consensus=consensus,
            evidence=evidence,
            logic_chain=[
                LogicStep(step=1, title="规划检索策略",
                         reasoning=f"针对说法制定 {len(self._plan(query))} 步检索计划",
                         conclusion="开始证据收集"),
                LogicStep(step=2, title="多源证据收集",
                         reasoning=f"从多源收集到 {len(evidence)} 条证据",
                         conclusion=f"支持 {support}，反对 {refute}"),
                LogicStep(step=3, title="综合判定",
                         reasoning=f"贝叶斯后验置信度: {confidence}%",
                         conclusion=VERDICT_LABELS.get(verdict, verdict)),
            ],
            reflection=ReflectionResult(),
            iterations=1,
        )

    # ── 辅助 ──

    def _collect_evidence(self, collection: List[EvidenceItem], result: Any):
        if not isinstance(result, dict):
            return
        for r in result.get("results", []):
            idx = len(collection) + 1
            src = result.get("source", "unknown")
            collection.append(EvidenceItem(
                id=f"{src}_{idx}",
                source_type=src,
                source_name=result.get("source_label", src),
                title=r.get("title", r.get("claim", "")),
                content=r.get("content", ""),
                url=r.get("url", ""),
                stance=self._infer_stance(r),
                strength=self._infer_strength(r),
            ))

    def _infer_stance(self, result: Dict) -> str:
        title = result.get("title", "").lower()
        if any(w in title for w in ["effective", "significant", "improvement", "benefit"]):
            return "support"
        if any(w in title for w in ["no effect", "ineffective", "risk", "harmful"]):
            return "refute"
        return "neutral"

    def _infer_strength(self, result: Dict) -> str:
        title = result.get("title", "").lower()
        if any(w in title for w in ["randomized", "meta-analysis", "systematic review"]):
            return "高"
        if any(w in title for w in ["case report", "opinion"]):
            return "低"
        return "中"

    def _build_conclusion(self, query: str, verdict: str, confidence: int,
                          evidence: List[EvidenceItem]) -> str:
        lines = [f"## 鉴别结论", "",
                 f"**{VERDICT_LABELS.get(verdict, verdict)}** | {confidence}% 置信度", "",
                 f"共收集 {len(evidence)} 条证据。"]
        return "\n".join(lines)

    def _error_result(self, query: str, error: str) -> VerificationResult:
        return VerificationResult(
            verdict=Verdict.UNVERIFIABLE, confidence=0, confidence_level="低",
            summary=f"验证出错: {error}",
            detailed_conclusion=f"处理中发生错误: {error}",
            consensus="证据不足", claim=query, agent_type=self.name,
        )
