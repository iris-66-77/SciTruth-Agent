"""
证据验证编排器 - 封装完整的企业级验证流程

流程: 查询分析 -> 证据收集 -> 证据评估 -> 交叉验证 -> LLM综合分析 -> 报告生成
"""
import asyncio
from typing import Dict, Any, Optional

from .evidence_collector import EvidenceCollector
from .evidence_evaluator import EvidenceEvaluator
from .cross_validator import CrossValidator
from .llm_synthesizer import LLMSynthesizer
from .report_generator import ReportGenerator


class VerificationOrchestrator:
    """
    企业级事实验证编排器

    使用示例:
        orchestrator = VerificationOrchestrator(llm_client=deepseek_client)
        result = await orchestrator.verify("吃柠檬可以美白吗")
    """

    def __init__(self, llm_client: Any):
        self.llm_client = llm_client
        self.collector = EvidenceCollector()
        self.evaluator = EvidenceEvaluator()
        self.validator = CrossValidator()
        self.synthesizer = LLMSynthesizer(llm_client)
        self.report_generator = ReportGenerator()

    async def verify(
        self,
        query: str,
        sources: Optional[list] = None,
        max_per_source: int = 10,
        filter_journals: bool = False,
        use_llm_enhancement: bool = True
    ) -> Dict[str, Any]:
        """
        执行完整的事实验证流程

        Args:
            query: 用户查询
            sources: 证据来源列表
            max_per_source: 每来源最大结果数
            filter_journals: 是否只返回知名期刊
            use_llm_enhancement: 是否使用LLM增强搜索

        Returns:
            完整的验证报告（API响应格式）
        """
        print(f"[VerificationOrchestrator] 开始验证: {query}")

        # Step 1: 收集证据
        print("[VerificationOrchestrator] Step 1: 收集证据...")
        if use_llm_enhancement and self.llm_client:
            evidence_items = await self.collector.collect_with_llm_enhancement(
                query, self.llm_client, sources, max_per_source
            )
        else:
            evidence_items = await self.collector.collect_all(
                query, sources, max_per_source, filter_journals
            )
        print(f"[VerificationOrchestrator] 收集到 {len(evidence_items)} 条证据")

        # Step 2: 评估证据质量
        print("[VerificationOrchestrator] Step 2: 评估证据质量...")
        assessments = self.evaluator.evaluate_batch(evidence_items)
        print(f"[VerificationOrchestrator] 评估完成")

        # Step 3: 交叉验证
        print("[VerificationOrchestrator] Step 3: 交叉验证...")
        validation_results = self.validator.validate(evidence_items, query)
        contradictions = self.validator.detect_contradictions(evidence_items, validation_results)
        validation_summary = self.validator.summarize_validation(validation_results)
        print(f"[VerificationOrchestrator] 验证完成, 矛盾数: {len(contradictions)}")

        # Step 4: 计算共识
        print("[VerificationOrchestrator] Step 4: 计算共识...")
        consensus_info = self.evaluator.calculate_consensus(assessments, query)
        print(f"[VerificationOrchestrator] 共识: {consensus_info.get('consensus_level')}")

        # Step 5: LLM综合分析
        print("[VerificationOrchestrator] Step 5: LLM综合分析...")
        synthesis = await self.synthesizer.synthesize(
            query, evidence_items, assessments, validation_results, consensus_info
        )
        print(f"[VerificationOrchestrator] 分析结论: {synthesis.verdict_label} (置信度: {synthesis.confidence}%)")

        # Step 6: 生成报告
        print("[VerificationOrchestrator] Step 6: 生成报告...")
        report = self.report_generator.generate(
            query, synthesis, evidence_items, assessments,
            validation_results, consensus_info, contradictions
        )

        # 转换为API响应格式
        api_response = self.report_generator.to_api_response(report)

        # 添加额外元数据
        api_response["validation_summary"] = validation_summary
        api_response["evidence_count"] = len(evidence_items)
        api_response["assessments"] = [
            {
                "evidence_id": a.evidence_id,
                "study_type": a.study_type.value,
                "grade": a.grade.value,
                "score": a.overall_score,
                "sample_size": a.sample_size,
                "reasoning": a.reasoning,
            }
            for a in assessments
        ]

        print(f"[VerificationOrchestrator] 验证完成: {query}")
        return api_response

    async def verify_fast(
        self,
        query: str,
        sources: Optional[list] = None
    ) -> Dict[str, Any]:
        """
        快速验证模式（跳过LLM分析，使用规则引擎）
        """
        evidence_items = await self.collector.collect_all(query, sources, max_per_source=5)
        assessments = self.evaluator.evaluate_batch(evidence_items)
        validation_results = self.validator.validate(evidence_items, query)
        consensus_info = self.evaluator.calculate_consensus(assessments, query)

        # 使用回退分析
        synthesis = self.synthesizer._fallback_synthesis(query, evidence_items, assessments, consensus_info)
        contradictions = self.validator.detect_contradictions(evidence_items, validation_results)

        report = self.report_generator.generate(
            query, synthesis, evidence_items, assessments,
            validation_results, consensus_info, contradictions
        )

        return self.report_generator.to_api_response(report)
