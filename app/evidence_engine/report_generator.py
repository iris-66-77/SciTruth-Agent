"""
结构化报告生成器 - 生成企业级专业验证报告
"""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import json


@dataclass
class VerificationReport:
    """验证报告"""
    query: str
    verdict: str
    verdict_label: str
    confidence: float
    summary: str
    detailed_analysis: str
    evidence_table: List[Dict[str, Any]]
    grade_distribution: Dict[str, int]
    consensus_info: Dict[str, Any]
    contradictions: List[Dict[str, Any]]
    key_findings: List[str]
    limitations: List[str]
    recommendations: List[str]
    reasoning_chain: str
    generated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    report_version: str = "2.0"


class ReportGenerator:
    """报告生成器"""

    def generate(
        self,
        query: str,
        synthesis: Any,
        evidence_items: List[Any],
        assessments: List[Any],
        validation_results: List[Any],
        consensus_info: Dict[str, Any],
        contradictions: List[Dict[str, Any]]
    ) -> VerificationReport:
        """生成完整的验证报告"""

        # 构建证据表格
        evidence_table = self._build_evidence_table(evidence_items, assessments, validation_results)

        # 计算等级分布
        grade_dist = self._calculate_grade_distribution(assessments)

        return VerificationReport(
            query=query,
            verdict=getattr(synthesis, 'verdict', 'inconclusive'),
            verdict_label=getattr(synthesis, 'verdict_label', '无法判断'),
            confidence=getattr(synthesis, 'confidence', 50),
            summary=getattr(synthesis, 'summary', ''),
            detailed_analysis=getattr(synthesis, 'detailed_analysis', ''),
            evidence_table=evidence_table,
            grade_distribution=grade_dist,
            consensus_info=consensus_info,
            contradictions=contradictions,
            key_findings=getattr(synthesis, 'key_findings', []),
            limitations=getattr(synthesis, 'limitations', []),
            recommendations=getattr(synthesis, 'recommendations', []),
            reasoning_chain=getattr(synthesis, 'reasoning_chain', ''),
        )

    def _build_evidence_table(
        self,
        evidence_items: List[Any],
        assessments: List[Any],
        validation_results: List[Any]
    ) -> List[Dict[str, Any]]:
        """构建证据表格"""
        # 构建ID映射
        assessment_map = {a.evidence_id: a for a in assessments}
        validation_map = {v.evidence_id: v for v in validation_results}

        table = []
        for item in evidence_items:
            ev_id = getattr(item, 'id', '')
            assessment = assessment_map.get(ev_id)
            validation = validation_map.get(ev_id)

            row = {
                "id": ev_id,
                "source_type": getattr(item, 'source_type', ''),
                "source_name": getattr(item, 'source_name', ''),
                "title": getattr(item, 'title', '')[:150],
                "url": getattr(item, 'url', ''),
                "authors": getattr(item, 'authors', []),
                "journal": getattr(item, 'journal', ''),
            }

            if assessment:
                row.update({
                    "study_type": assessment.study_type.value,
                    "grade": assessment.grade.value,
                    "score": assessment.overall_score,
                    "sample_size": assessment.sample_size,
                    "has_control": assessment.has_control_group,
                    "upgrade_factors": assessment.upgrade_factors,
                    "downgrade_factors": assessment.downgrade_factors,
                })

            if validation:
                row.update({
                    "agreement_level": validation.agreement_level.value,
                    "validation_confidence": validation.confidence,
                    "supporting_count": len(validation.supporting_evidence),
                    "conflicting_count": len(validation.conflicting_evidence),
                })

            table.append(row)

        # 按分数排序
        table.sort(key=lambda x: x.get("score", 0), reverse=True)
        return table

    def _calculate_grade_distribution(self, assessments: List[Any]) -> Dict[str, int]:
        """计算证据等级分布"""
        dist = {"高": 0, "中": 0, "低": 0, "极低": 0}
        for a in assessments:
            g = getattr(a, 'grade', None)
            if g:
                dist[g.value] = dist.get(g.value, 0) + 1
        return dist

    def to_dict(self, report: VerificationReport) -> Dict[str, Any]:
        """将报告转换为字典"""
        return {
            "query": report.query,
            "verdict": report.verdict,
            "verdict_label": report.verdict_label,
            "confidence": report.confidence,
            "summary": report.summary,
            "detailed_analysis": report.detailed_analysis,
            "evidence_table": report.evidence_table,
            "grade_distribution": report.grade_distribution,
            "consensus_info": report.consensus_info,
            "contradictions": report.contradictions,
            "key_findings": report.key_findings,
            "limitations": report.limitations,
            "recommendations": report.recommendations,
            "reasoning_chain": report.reasoning_chain,
            "generated_at": report.generated_at,
            "report_version": report.report_version,
        }

    def to_markdown(self, report: VerificationReport) -> str:
        """生成Markdown格式的报告"""
        lines = []

        lines.append("# 科学事实验证报告")
        lines.append("")
        lines.append(f"**查询**: {report.query}")
        lines.append(f"**验证时间**: {report.generated_at}")
        lines.append(f"**报告版本**: {report.report_version}")
        lines.append("")

        # 结论
        lines.append("## 验证结论")
        lines.append("")
        emoji = {"true": "✅", "false": "❌", "partially_true": "⚠️", "inconclusive": "❓"}
        lines.append(f"### {emoji.get(report.verdict, '❓')} {report.verdict_label}")
        lines.append(f"**置信度**: {report.confidence}%")
        lines.append("")
        lines.append(report.summary)
        lines.append("")

        # 详细分析
        if report.detailed_analysis:
            lines.append("## 详细分析")
            lines.append("")
            lines.append(report.detailed_analysis)
            lines.append("")

        # 关键发现
        if report.key_findings:
            lines.append("## 关键发现")
            lines.append("")
            for finding in report.key_findings:
                lines.append(f"- {finding}")
            lines.append("")

        # 证据表格
        if report.evidence_table:
            lines.append("## 证据列表")
            lines.append("")
            lines.append("| 来源 | 标题 | 类型 | 等级 | 分数 |")
            lines.append("|------|------|------|------|------|")
            for ev in report.evidence_table[:10]:
                source = ev.get('source_name', '')
                title = ev.get('title', '')[:50] + "..." if len(ev.get('title', '')) > 50 else ev.get('title', '')
                study_type = ev.get('study_type', '未知')
                grade = ev.get('grade', '未知')
                score = ev.get('score', 0)
                lines.append(f"| {source} | {title} | {study_type} | {grade} | {score} |")
            lines.append("")

        # 共识信息
        if report.consensus_info:
            lines.append("## 证据共识")
            lines.append("")
            lines.append(f"- 共识等级: {report.consensus_info.get('consensus_level', '未知')}")
            lines.append(f"- 一致性分数: {report.consensus_info.get('agreement_score', 0)}")
            lines.append(f"- 高质量证据: {report.consensus_info.get('high_quality_count', 0)} / {report.consensus_info.get('total_count', 0)}")
            lines.append("")

        # 矛盾
        if report.contradictions:
            lines.append("## 证据矛盾")
            lines.append("")
            for c in report.contradictions:
                lines.append(f"- {c['evidence_1']['title']} vs {c['evidence_2']['title']}")
            lines.append("")

        # 限制
        if report.limitations:
            lines.append("## 分析限制")
            lines.append("")
            for lim in report.limitations:
                lines.append(f"- {lim}")
            lines.append("")

        # 建议
        if report.recommendations:
            lines.append("## 建议")
            lines.append("")
            for rec in report.recommendations:
                lines.append(f"- {rec}")
            lines.append("")

        # 推理链
        if report.reasoning_chain:
            lines.append("## 推理过程")
            lines.append("")
            lines.append(report.reasoning_chain)
            lines.append("")

        return "\n".join(lines)

    def to_api_response(self, report: VerificationReport) -> Dict[str, Any]:
        """生成API响应格式"""
        result = self.to_dict(report)

        # 添加前端友好的字段
        result["answer"] = report.summary
        result["papers"] = []

        for ev in report.evidence_table:
            result["papers"].append({
                "title": ev.get("title", ""),
                "source": ev.get("source_type", ""),
                "url": ev.get("url", ""),
                "authors": ev.get("authors", []),
                "abstract": "",
                "journal": ev.get("journal", ""),
                "strength": ev.get("grade", ""),
                "study_type": ev.get("study_type", ""),
                "score": ev.get("score", 0),
            })

        result["paper_count"] = len(result["papers"])
        result["confidence_label"] = report.verdict_label
        result["overall_credibility"] = "高" if report.confidence >= 80 else "中" if report.confidence >= 50 else "低"
        result["consensus_level"] = report.consensus_info.get("consensus_level", "未知")

        # 正面/反面证据分组
        positive_evidence = []
        negative_evidence = []

        for ev in report.evidence_table:
            # 根据验证结果分类
            val = ev.get("validation_confidence", 0.5)
            if val >= 0.5:
                positive_evidence.append(ev)
            else:
                negative_evidence.append(ev)

        result["正面观点"] = {
            "summary": f"找到{len(positive_evidence)}条支持性证据" if positive_evidence else "未找到正面证据",
            "evidence": positive_evidence[:5],
        }
        result["反面观点/限制条件"] = {
            "summary": f"找到{len(negative_evidence)}条反对性证据" if negative_evidence else "未找到反面证据",
            "evidence": negative_evidence[:5],
        }

        result["综合结论"] = report.summary
        result["置信度评估"] = {
            "整体可信度": result["overall_credibility"],
            "共识程度": result["consensus_level"],
            "推理说明": report.reasoning_chain,
        }
        result["推荐阅读"] = [
            {
                "title": ev.get("title", ""),
                "link": ev.get("url", ""),
                "relevance": f"{ev.get('source_name', '')} | 等级: {ev.get('grade', '')} | 分数: {ev.get('score', 0)}",
            }
            for ev in report.evidence_table[:5] if ev.get("url")
        ]

        return result
