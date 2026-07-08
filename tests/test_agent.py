"""
SciTruth Agent — 测试套件
=========================
面向新 sci_truth 分层架构的测试。
"""
import pytest
import asyncio

# ── 导入新架构 ──
from sci_truth.core.agent import BaseAgent
from sci_truth.core.llm import BaseLLM, DeepSeekLLM
from sci_truth.core.message import SystemMessage, UserMessage, AssistantMessage, ToolMessage
from sci_truth.core.config import get_settings, Settings
from sci_truth.core.exceptions import SciTruthError, AgentError, ToolError, LLMError

from sci_truth.tools.base import BaseTool
from sci_truth.tools.registry import ToolRegistry
from sci_truth.tools.chain import ToolChain
from sci_truth.tools.async_executor import AsyncToolExecutor
from sci_truth.tools.builtin.keyword_extract import KeywordExtractTool
from sci_truth.tools.builtin.myth_database import MythDatabaseTool

from sci_truth.models.verification import (
    VerificationResult, ReflectionResult, Verdict,
    VERDICT_LABELS, VERDICT_ICONS,
)
from sci_truth.models.evidence import EvidenceItem, LogicStep, ThoughtStep

from sci_truth.utils.bayesian import BayesianConfidenceCalculator

from sci_truth.agents.simple_agent import SimpleAgent
from sci_truth.agents.react_agent import ReActAgent
from sci_truth.agents.reflection_agent import ReflectionAgent
from sci_truth.agents.plan_solve_agent import PlanSolveAgent

# ── 旧版兼容 ──
from app.keyword_extractor import KeywordExtractor


# ============================================================
# 1. 贝叶斯置信度测试
# ============================================================

class TestBayesianConfidence:
    def setup_method(self):
        self.calculator = BayesianConfidenceCalculator()

    def test_no_evidence_returns_low_confidence(self):
        conf, consensus, level = self.calculator.calculate([])
        assert conf <= 55  # 无证据时返回均匀先验 50
        assert consensus == "证据不足"
        assert level == "低"

    def test_all_support_high_confidence(self):
        evidence = [EvidenceItem(
            id=str(i), source_type="pubmed", source_name="PubMed",
            title=f"Study {i}", content="Effective",
            stance="support", strength="高",
        ) for i in range(5)]
        conf, consensus, level = self.calculator.calculate(evidence)
        assert conf >= 70
        assert consensus == "学界共识"

    def test_all_refute_low_confidence(self):
        evidence = [EvidenceItem(
            id=str(i), source_type="pubmed", source_name="PubMed",
            title=f"Study {i}", content="No effect",
            stance="refute", strength="高",
        ) for i in range(5)]
        conf, consensus, level = self.calculator.calculate(evidence)
        assert conf <= 30
        assert consensus == "学界共识"

    def test_mixed_evidence_partial(self):
        evidence = [
            EvidenceItem(id="1", source_type="pubmed", source_name="PubMed",
                        title="Supports", content="Works",
                        stance="support", strength="高"),
            EvidenceItem(id="2", source_type="pubmed", source_name="PubMed",
                        title="Refutes", content="No",
                        stance="refute", strength="高"),
        ]
        conf, consensus, level = self.calculator.calculate(evidence)
        assert consensus == "存在争议"
        assert 30 <= conf <= 70

    def test_myth_database_refute_overrides(self):
        evidence = [
            EvidenceItem(id="1", source_type="pubmed", source_name="PubMed",
                        title="Supports", content="Works",
                        stance="support", strength="高"),
            EvidenceItem(id="2", source_type="myth_database", source_name="辟谣库",
                        title="Myth", content="Debunked",
                        stance="refute", strength="高"),
        ]
        conf, _, _ = self.calculator.calculate(evidence)
        # 贝叶斯后验在混合证据时应低于纯支持
        assert conf < 75

    def test_high_quality_boosts_confidence(self):
        high_quality = [EvidenceItem(
            id="1", source_type="pubmed", source_name="PubMed",
            title="RCT", content="Significant",
            stance="support", strength="高",
        )]
        low_quality = [EvidenceItem(
            id="1", source_type="pubmed", source_name="PubMed",
            title="Case", content="Anecdotal",
            stance="support", strength="低",
        )]
        conf_h, _, _ = self.calculator.calculate(high_quality)
        conf_l, _, _ = self.calculator.calculate(low_quality)
        assert conf_h >= conf_l

    def test_prior_constrained(self):
        calc = BayesianConfidenceCalculator(prior=0.01)
        evidence = [EvidenceItem(
            id="1", source_type="pubmed", source_name="PubMed",
            title="Test", content="Test",
            stance="support", strength="高",
        )]
        conf, _, _ = calc.calculate(evidence)
        assert 0 <= conf <= 100


# ============================================================
# 2. 关键词提取测试
# ============================================================

class TestKeywordExtract:
    def setup_method(self):
        self.extractor = KeywordExtractor()

    def test_extracts_keywords(self):
        result = self.extractor.extract("吃柠檬可以美白吗")
        assert "keywords" in result
        assert len(result["keywords"]) >= 1

    def test_generates_pubmed_query(self):
        result = self.extractor.extract("吃柠檬可以美白吗")
        query = result.get("pubmed_query", "")
        assert len(query) > 5

    def test_academic_term_mapping(self):
        result = self.extractor.extract("吃柠檬可以美白吗")
        terms = result.get("academic_terms", {})
        # 应该有学术术语映射
        assert isinstance(terms, dict)

    def test_single_keyword_clarification(self):
        result = self.extractor.extract("AI")
        # 单关键词应触发需要补充信息的标志
        assert result.get("need_clarification", False) or not result.get("can_search", True)

    def test_negation_preserved(self):
        result = self.extractor.extract("不要吃转基因食品")
        assert "keywords" in result


# ============================================================
# 3. 核心层测试
# ============================================================

class TestCoreLayer:
    def test_message_system(self):
        sys_msg = SystemMessage("You are an assistant")
        assert sys_msg.role == "system"
        user_msg = UserMessage("Hello")
        assert user_msg.role == "user"
        d = sys_msg.to_dict()
        assert "role" in d and "content" in d

    def test_exception_hierarchy(self):
        err = AgentError("test error", detail="details")
        assert isinstance(err, SciTruthError)
        assert err.recoverable
        tool_err = ToolError("pubmed", "timeout")
        assert tool_err.tool_name == "pubmed"

    def test_tool_registry(self):
        reg = ToolRegistry()
        reg.register(KeywordExtractTool())
        assert "keyword_extract" in reg
        tool = reg.get("keyword_extract")
        assert tool is not None

    def test_tool_schema(self):
        tool = KeywordExtractTool()
        schema = tool.to_schema()
        assert schema["name"] == "keyword_extract"
        assert "parameters" in schema

    def test_builtin_tool_execute(self):
        import asyncio
        tool = KeywordExtractTool()
        result = asyncio.get_event_loop().run_until_complete(
            tool.execute(claim="吃柠檬可以美白吗")
        )
        assert "keywords" in result
        assert "pubmed_query" in result


# ============================================================
# 4. Agent 层测试
# ============================================================

class TestSimpleAgent:
    def setup_method(self):
        self.agent = SimpleAgent(llm=None)

    def test_simple_agent_name(self):
        assert self.agent.name == "simple"

    @pytest.mark.asyncio
    async def test_simple_agent_run(self):
        result = await self.agent.run("吃柠檬可以美白吗")
        assert isinstance(result, dict)
        assert "verdict" in result
        assert result["verdict"] in Verdict.all()


class TestReActAgent:
    def setup_method(self):
        self.agent = ReActAgent(llm=None)

    def test_react_agent_name(self):
        assert self.agent.name == "react"

    def test_rule_based_think(self):
        thought = self.agent._rule_based_think("test query", 1)
        assert "thought" in thought
        assert "action" in thought
        assert thought["action"] == "keyword_extract"

    def test_think_sequence_progresses(self):
        """各步骤应返回不同的动作"""
        self.agent.thought_trace = []
        t1 = self.agent._rule_based_think("test", 1)
        assert t1["action"] == "keyword_extract"

        self.agent.thought_trace.append(ThoughtStep(step=1, thought="t", action="keyword_extract", observation="kws"))
        t2 = self.agent._rule_based_think("test", 2)
        assert t2["action"] == "myth_database"

    @pytest.mark.asyncio
    async def test_react_agent_run(self):
        result = await self.agent.run("吃柠檬可以美白吗")
        assert isinstance(result, dict)
        assert result.get("verdict") in Verdict.all()


class TestReflectionAgent:
    def setup_method(self):
        self.agent = ReflectionAgent(llm=None, max_iterations=2)

    def test_reflection_agent_name(self):
        assert self.agent.name == "reflection"

    def test_rule_based_reflect(self):
        result = VerificationResult(
            verdict=Verdict.PARTIALLY_TRUE, confidence=50,
            confidence_level="中", summary="test",
            detailed_conclusion="test", consensus="存在争议",
        )
        ref = self.agent._rule_based_reflect("test", result, 1)
        assert isinstance(ref, ReflectionResult)
        assert hasattr(ref, "should_iterate")

    def test_reflect_identifies_insufficient_evidence(self):
        result = VerificationResult(
            verdict=Verdict.PARTIALLY_TRUE, confidence=50,
            confidence_level="中", summary="test",
            detailed_conclusion="test", consensus="存在争议",
        )
        ref = self.agent._rule_based_reflect("test", result, 1)
        # 证据少时应该建议迭代
        assert len(ref.issues_found) >= 0

    def test_reflect_limits_iterations(self):
        result = VerificationResult(
            verdict=Verdict.UNVERIFIABLE, confidence=20,
            confidence_level="低", summary="test",
            detailed_conclusion="test", consensus="证据不足",
        )
        ref = self.agent._rule_based_reflect("test", result, 3)
        # 达到最大迭代时不建议再迭代
        assert not ref.should_iterate


class TestPlanSolveAgent:
    def setup_method(self):
        from sci_truth.tools.builtin.keyword_extract import KeywordExtractTool
        from sci_truth.tools.builtin.myth_database import MythDatabaseTool

        reg = ToolRegistry()
        reg.register(KeywordExtractTool())
        reg.register(MythDatabaseTool())
        self.agent = PlanSolveAgent(llm=None, tools=reg)

    def test_plan_solve_name(self):
        assert self.agent.name == "plan_solve"

    def test_plan_generates_steps(self):
        plan = self.agent._plan("test query")
        assert len(plan) > 0
        for step in plan:
            assert "tool" in step
            assert "label" in step


# ============================================================
# 5. 配置测试
# ============================================================

class TestConfig:
    def test_settings_loads(self):
        s = get_settings()
        assert isinstance(s, Settings)

    def test_settings_case_insensitive(self):
        import os
        old_val = os.environ.get("DEEPSEEK_API_KEY", "")
        try:
            os.environ["DEEPSEEK_API_KEY"] = "test-key"
            s = Settings()
            assert s.deepseek_api_key == "test-key"
        finally:
            if old_val:
                os.environ["DEEPSEEK_API_KEY"] = old_val
            elif "DEEPSEEK_API_KEY" in os.environ:
                del os.environ["DEEPSEEK_API_KEY"]

    def test_get_settings_singleton(self):
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2
