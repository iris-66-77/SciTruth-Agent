"""
sci_truth.agents.reflection_agent — ReflectionAgent
======================================================
Reflection 范式: 执行 → 自审查 → 发现问题 → 修改 → 重新执行
- 先运行 ReAct Agent 得到初始结论
- 自我审查结论的推理质量
- 发现不足则补充证据并重新推理
- 最多迭代 N 次
"""
from typing import Any, Dict, List, Optional, AsyncIterator
import logging
import json

from ..core.agent import BaseAgent
from ..core.llm import BaseLLM
from ..models.verification import (
    VerificationResult, ReflectionResult, Verdict,
    VERDICT_LABELS,
)
from ..models.evidence import EvidenceItem
from ..tools.registry import ToolRegistry
from ..utils.bayesian import BayesianConfidenceCalculator
from .react_agent import ReActAgent

logger = logging.getLogger("sci_truth.agent.reflection")


REFLECTION_PROMPT = """你是一个严格的科学审查专家。请审查以下谣言鉴别结论的推理质量。

## 审查要点
1. 是否存在逻辑跳跃？（从前提到结论缺少关键步骤）
2. 证据是否充分？（数量和质量的综合判断）
3. 置信度是否合理？（是否与证据强度匹配）

## 审查格式
以 JSON 输出:
{
  "has_logic_gap": true/false,
  "evidence_sufficient": true/false,
  "confidence_reasonable": true/false,
  "issues": ["问题1", "问题2"],
  "recommendation": "改进建议",
  "should_iterate": true/false
}
"""


class ReflectionAgent(BaseAgent):
    """自审查 Agent — 生成结论后自我反思

    流程:
      1. 用 ReActAgent.run() 生成初始结论
      2. 自我审查 (reflect) 结论质量
      3. 如有问题 → 补充证据 → 重新 ReAct
      4. 直到满意或达到最大迭代次数
    """

    name: str = "reflection"
    description: str = "Reflection 自我审查 Agent"

    DEFAULT_MAX_ITERATIONS = 3

    def __init__(
        self,
        llm: Optional[BaseLLM] = None,
        tools: Optional[ToolRegistry] = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
    ):
        super().__init__(llm=llm, tools=tools)
        self.max_iterations = max_iterations
        self.bayesian = BayesianConfidenceCalculator()

        # 内部使用 ReAct Agent
        self._react = ReActAgent(llm=llm, tools=tools)

    # ── 主入口 ──

    async def run(self, query: str, **kwargs) -> Dict[str, Any]:
        await self.on_start(query)

        try:
            result = await self._reflection_loop(query)
            result.claim = query
            result.agent_type = self.name
            return await self.on_finish(result.to_dict())
        except Exception as e:
            await self.on_error(e, context="reflection_loop")
            return self._error_result(query, str(e)).to_dict()

    async def run_stream(self, query: str, **kwargs) -> AsyncIterator[Dict[str, Any]]:
        iteration = 0

        while iteration < self.max_iterations:
            iteration += 1
            yield {"type": "progress", "step": iteration, "label": f"第 {iteration} 轮推理"}

            # 执行 ReAct 循环
            async for event in self._react.run_stream(query, **kwargs):
                yield event

            if event["type"] != "result":
                continue

            result_data = event["data"]
            result = VerificationResult(**{k: v for k, v in result_data.items() if k not in ("evidence", "logic_chain", "thought_trace", "reflection")})
            result.evidence = [EvidenceItem(**e) if isinstance(e, dict) else e for e in result_data.get("evidence", [])]

            # 反思
            reflection = await self._reflect(query, result, iteration)
            yield {"type": "reflection", **reflection.to_dict()}

            if not reflection.should_iterate:
                result.reflection = reflection
                result.iterations = iteration
                yield {"type": "result", "data": result.to_dict()}
                return

        # 达到最大迭代
        result.reflection = ReflectionResult(
            issues_found=["达到最大迭代次数"],
            should_iterate=False,
            recommendation="建议手动审核",
            iteration=self.max_iterations,
        )
        result.iterations = iteration

    # ── Reflection 循环 ──

    async def _reflection_loop(self, query: str) -> VerificationResult:
        all_evidence: List[EvidenceItem] = []

        for iteration in range(1, self.max_iterations + 1):
            logger.info("Reflection 迭代 %d/%d", iteration, self.max_iterations)

            # 1. ReAct 取得初始结论
            raw = await self._react.run(query)
            result = self._from_dict(raw) if isinstance(raw, dict) else raw

            # 2. 自我审查
            reflection = await self._reflect(query, result, iteration)

            # 3. 是否需要继续？
            if not reflection.should_iterate:
                result.reflection = reflection
                result.iterations = iteration
                return result

            # 4. 收集补充证据的策略 (简化：重新算置信度)
            all_evidence.extend(result.evidence)

        # 达到最大迭代
        # 重新用所有证据算置信度
        confidence, consensus, level = self.bayesian.calculate(all_evidence)
        return VerificationResult(
            verdict=result.verdict,
            confidence=confidence,
            confidence_level=level,
            summary=result.summary,
            detailed_conclusion=result.detailed_conclusion,
            consensus=consensus,
            evidence=all_evidence,
            logic_chain=result.logic_chain,
            thought_trace=result.thought_trace,
            reflection=ReflectionResult(
                issues_found=["达到最大迭代次数"],
                should_iterate=False,
                recommendation="建议手动审核",
                iteration=self.max_iterations,
            ),
            iterations=self.max_iterations,
        )

    # ── 自我审查 ──

    async def _reflect(self, query: str, result: VerificationResult, iteration: int) -> ReflectionResult:
        """审查当前结论的质量"""
        if self.llm:
            return await self._llm_reflect(query, result, iteration)
        return self._rule_based_reflect(query, result, iteration)

    async def _llm_reflect(self, query: str, result: VerificationResult, iteration: int) -> ReflectionResult:
        """LLM 驱动的自我审查"""
        prompt = f"""## 当前结论

说法: {query}
判定: {result.verdict}
置信度: {result.confidence}%
证据数: {len(result.evidence)}

结论: {result.summary}

推理链:
{self._format_chain(result.logic_chain)}

## 审查任务
{REFLECTION_PROMPT}"""

        try:
            response = await self.llm.generate(prompt, temperature=0.1)
            data = json.loads(response.strip().split("```")[0] if "```" in response else response.strip())
            return ReflectionResult(
                issues_found=data.get("issues", []),
                should_iterate=data.get("should_iterate", False),
                recommendation=data.get("recommendation", ""),
                iteration=iteration,
            )
        except Exception as e:
            logger.warning("LLM 反思失败: %s", e)
            return self._rule_based_reflect(query, result, iteration)

    def _rule_based_reflect(self, query: str, result: VerificationResult, iteration: int) -> ReflectionResult:
        """规则引擎审查（无 LLM 时的回退）"""
        issues = []

        # 检查证据数量
        if len(result.evidence) < 2:
            issues.append("证据数量不足（< 2 条）")

        # 检查置信度
        if result.confidence < 30 and iteration < self.max_iterations:
            issues.append("置信度过低")

        # 检查是否有辟谣库命中
        has_myth = any(e.source_type == "myth_database" for e in result.evidence)
        if has_myth:
            return ReflectionResult(
                issues_found=[],
                should_iterate=False,
                recommendation="辟谣库已确认，无需再次推理",
                iteration=iteration,
            )

        should_iterate = len(issues) > 0 and iteration < self.max_iterations
        return ReflectionResult(
            issues_found=issues,
            should_iterate=should_iterate,
            recommendation="需要补充更多证据" if should_iterate else "证据基本充分",
            iteration=iteration,
        )

    # ── 辅助 ──

    def _format_chain(self, chain) -> str:
        if not chain:
            return "(无)"
        lines = []
        for c in chain:
            if isinstance(c, dict):
                lines.append(f"- {c.get('title', '')}: {c.get('conclusion', '')}")
            else:
                lines.append(f"- {c.title}: {c.conclusion}")
        return "\n".join(lines)

    def _from_dict(self, data: Dict) -> VerificationResult:
        return VerificationResult(
            verdict=data.get("verdict", Verdict.UNVERIFIABLE),
            confidence=data.get("confidence", 0),
            confidence_level=data.get("confidence_level", "低"),
            summary=data.get("summary", ""),
            detailed_conclusion=data.get("detailed_conclusion", ""),
            consensus=data.get("consensus", "证据不足"),
            thought_trace=data.get("thought_trace", []),
            iterations=data.get("iterations", 1),
        )

    def _error_result(self, query: str, error: str) -> VerificationResult:
        return VerificationResult(
            verdict=Verdict.UNVERIFIABLE, confidence=0, confidence_level="低",
            summary=f"验证出错: {error}",
            detailed_conclusion=f"处理中发生错误: {error}",
            consensus="证据不足", claim=query, agent_type=self.name,
        )
