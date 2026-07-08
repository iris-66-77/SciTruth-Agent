"""
Agent 汇总器 - 多角度事实分析模式

⚠️ DEPRECATED: 此模块属于旧 Plan-then-Execute 管线，已被 ReAct + Reflection Agent 取代。
"""
import logging
import warnings

logger = logging.getLogger("scitruth.agent.legacy")

warnings.warn(
    "app.agent.aggregator is deprecated. Use app.cbc_agent.rumor_agent.RumorBusterAgent instead.",
    DeprecationWarning,
    stacklevel=2,
)
from typing import Dict, List, Any, Optional
from enum import Enum
import re


class EvidenceStrength(Enum):
    """证据强度"""
    HIGH = "高"       # RCT、Meta-analysis、权威机构
    MEDIUM = "中"     # 观察性研究、综述
    LOW = "低"        # 病例报告、专家意见


class ConsensusLevel(Enum):
    """共识程度"""
    CONSENSUS = "学界共识"
    CONTROVERSIAL = "存在争议"
    INSUFFICIENT = "证据不足"


class MultiAngleResult:
    """多角度分析结果"""
    
    def __init__(
        self,
        query: str,
        positive_view: Dict[str, Any],
        negative_view: Dict[str, Any],
        conclusion: str,
        confidence: Dict[str, Any],
        recommendations: List[Dict[str, Any]]
    ):
        self.query = query
        self.positive_view = positive_view  # 正面观点
        self.negative_view = negative_view  # 反面观点/限制条件
        self.conclusion = conclusion  # 综合结论
        self.confidence = confidence  # 置信度评估
        self.recommendations = recommendations  # 推荐阅读
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "正面观点": self.positive_view,
            "反面观点/限制条件": self.negative_view,
            "综合结论": self.conclusion,
            "置信度评估": self.confidence,
            "推荐阅读": self.recommendations
        }


def analyze_multi_angle(
    query: str,
    search_results: Dict[str, Any],
    query_type: str
) -> MultiAngleResult:
    """
    多角度事实分析
    
    Args:
        query: 原始查询
        search_results: 搜索结果
        query_type: 查询类型
        
    Returns:
        MultiAngleResult 多角度分析结果
    """
    # 1. 收集所有证据
    all_evidence = _collect_evidence(search_results)
    
    # 2. 分类证据为正面和反面
    positive_evidence, negative_evidence = _classify_evidence(query, all_evidence)
    
    # 3. 生成正面观点总结
    positive_view = _generate_view_summary(positive_evidence, "正面")
    
    # 4. 生成反面观点总结
    negative_view = _generate_view_summary(negative_evidence, "反面")
    
    # 5. 生成综合结论
    conclusion = _generate_conclusion(query, positive_evidence, negative_evidence)
    
    # 6. 评估置信度
    confidence = _evaluate_confidence(positive_evidence, negative_evidence)
    
    # 7. 推荐阅读
    recommendations = _generate_recommendations(all_evidence)
    
    return MultiAngleResult(
        query=query,
        positive_view=positive_view,
        negative_view=negative_view,
        conclusion=conclusion,
        confidence=confidence,
        recommendations=recommendations
    )


def _collect_evidence(search_results: Dict[str, Any]) -> List[Dict[str, Any]]:
    """收集所有证据"""
    evidence = []
    
    # 本地谣言库
    local_myths = search_results.get("sources", {}).get("local_myth", {})
    if local_myths and not local_myths.get("error"):
        myth_data = local_myths.get("data", [])
        for myth in myth_data:
            evidence.append({
                "type": "local_myth",
                "claim": myth.get("claim"),
                "truth": myth.get("truth"),
                "explanation": myth.get("explanation"),
                "source": myth.get("source"),
                "strength": EvidenceStrength.HIGH.value,  # 权威辟谣视为高强度
                "side": "negative" if not myth.get("truth") else "positive"
            })
    
    # PubMed 论文
    pubmed_data = search_results.get("sources", {}).get("pubmed", {})
    if pubmed_data and not pubmed_data.get("error"):
        papers = pubmed_data.get("data", [])
        for paper in papers:
            strength = _evaluate_paper_strength(paper)
            evidence.append({
                "type": "pubmed",
                "title": paper.get("title"),
                "authors": paper.get("authors", [])[:3],
                "abstract": paper.get("abstract", "")[:500] if paper.get("abstract") else "",
                "pmid": paper.get("pmid"),
                "url": paper.get("url"),
                "strength": strength,
                "side": _infer_paper_side(paper)  # 推断论文立场
            })
    
    # Wikipedia
    wiki_data = search_results.get("sources", {}).get("wikipedia", {})
    if wiki_data and not wiki_data.get("error"):
        articles = wiki_data.get("data", [])
        for article in articles:
            evidence.append({
                "type": "wikipedia",
                "title": article.get("title"),
                "extract": article.get("extract", "")[:500] if article.get("extract") else "",
                "url": article.get("url"),
                "strength": EvidenceStrength.MEDIUM.value,
                "side": "neutral"  # Wikipedia 通常中立
            })
    
    return evidence


def _classify_evidence(query: str, evidence: List[Dict[str, Any]]) -> tuple:
    """将证据分类为正面和反面"""
    positive = []
    negative = []
    
    for ev in evidence:
        side = ev.get("side", "neutral")
        
        if side == "positive":
            positive.append(ev)
        elif side == "negative":
            negative.append(ev)
        else:
            # 对于中立证据，根据内容推断
            if ev.get("type") == "pubmed":
                # 分析摘要关键词
                abstract = ev.get("abstract", "").lower()
                title = ev.get("title", "").lower()
                
                # 检查是否支持
                support_keywords = ["effective", "beneficial", "improve", "reduce", "prevent", "治疗有效", "改善", "降低"]
                oppose_keywords = ["no effect", "ineffective", "fail", "insufficient", "无效", "不足", "缺乏证据"]
                
                has_support = any(kw in abstract or kw in title for kw in support_keywords)
                has_oppose = any(kw in abstract or kw in title for kw in oppose_keywords)
                
                if has_support and not has_oppose:
                    positive.append(ev)
                elif has_oppose and not has_support:
                    negative.append(ev)
                else:
                    # 无法判断，放入正面（作为参考）
                    positive.append(ev)
            else:
                positive.append(ev)
    
    return positive, negative


def _generate_view_summary(evidence: List[Dict[str, Any]], view_type: str) -> Dict[str, Any]:
    """生成观点总结"""
    if not evidence:
        return {
            "summary": f"未找到{view_type}观点的相关证据",
            "evidence": []
        }
    
    # 生成总结
    summary_parts = []
    for ev in evidence[:3]:
        if ev.get("type") == "local_myth":
            summary_parts.append(ev.get("explanation", ""))
        elif ev.get("type") == "pubmed":
            title = ev.get("title", "")
            summary_parts.append(f"研究《{title[:50]}...》提供了相关证据")
        elif ev.get("type") == "wikipedia":
            summary_parts.append(f"百科条目《{ev.get('title')}》提供了背景信息")
    
    summary = "; ".join(summary_parts[:2]) if summary_parts else "基于现有证据"
    if len(summary) > 100:
        summary = summary[:100] + "..."
    
    # 格式化证据列表
    formatted_evidence = []
    for ev in evidence[:5]:
        formatted = {
            "strength": ev.get("strength", EvidenceStrength.LOW.value)
        }
        
        if ev.get("type") == "local_myth":
            formatted["claim"] = ev.get("claim", "")
            formatted["source"] = ev.get("source", "")
            formatted["explanation"] = ev.get("explanation", "")
        elif ev.get("type") == "pubmed":
            formatted["claim"] = ev.get("title", "")
            formatted["source"] = ev.get("url", "")
            formatted["authors"] = ev.get("authors", [])
            if ev.get("pmid"):
                formatted["source"] += f" (PMID: {ev.get('pmid')})"
        elif ev.get("type") == "wikipedia":
            formatted["claim"] = ev.get("title", "")
            formatted["source"] = ev.get("url", "")
            formatted["extract"] = ev.get("extract", "")[:200]
        
        formatted_evidence.append(formatted)
    
    return {
        "summary": summary,
        "evidence": formatted_evidence
    }


def _generate_conclusion(query: str, positive: List[Dict[str, Any]], negative: List[Dict[str, Any]]) -> str:
    """生成综合结论"""
    # 检查是否有权威辟谣
    for ev in negative:
        if ev.get("type") == "local_myth" and ev.get("strength") == EvidenceStrength.HIGH.value:
            return f"该说法已被权威机构辟谣：{ev.get('explanation', '')}"
    
    # 分析证据平衡
    pos_count = len(positive)
    neg_count = len(negative)
    
    pos_strength = sum(1 for ev in positive if ev.get("strength") == EvidenceStrength.HIGH.value)
    neg_strength = sum(1 for ev in negative if ev.get("strength") == EvidenceStrength.HIGH.value)
    
    if pos_count == 0 and neg_count == 0:
        return "目前缺乏足够的科学证据来支持或反驳该说法。建议查阅更多专业文献或咨询相关领域专家。"
    
    if neg_strength > pos_strength:
        return f"现有证据倾向于不支持该说法。反面证据强度较高，包括{neg_count}项研究/报告。建议谨慎对待该说法。"
    
    if pos_strength > neg_strength:
        return f"现有证据支持该说法的部分内容。正面证据强度较高，包括{pos_count}项研究/报告。但仍需注意研究局限性。"
    
    if pos_count > neg_count:
        return f"现有证据略微支持该说法，但证据强度有限。正面证据{pos_count}项，反面证据{neg_count}项。建议进一步查阅高质量研究。"
    
    if neg_count > pos_count:
        return f"现有证据略微不支持该说法，但证据强度有限。反面证据{neg_count}项，正面证据{pos_count}项。建议进一步验证。"
    
    return "现有证据对该说法的支持和反对程度相当，学界可能存在争议。建议查阅更多文献以形成完整判断。"


def _evaluate_confidence(positive: List[Dict[str, Any]], negative: List[Dict[str, Any]]) -> Dict[str, Any]:
    """评估置信度"""
    # 计算整体可信度
    total_evidence = len(positive) + len(negative)
    high_strength = sum(1 for ev in positive + negative if ev.get("strength") == EvidenceStrength.HIGH.value)
    
    if high_strength >= 2:
        overall_credibility = "高"
    elif total_evidence >= 3:
        overall_credibility = "中"
    else:
        overall_credibility = "低"
    
    # 判断共识程度
    has_authoritative = any(ev.get("type") == "local_myth" for ev in negative)
    if has_authoritative:
        consensus = "学界共识"
    elif len(positive) > 0 and len(negative) > 0:
        consensus = "存在争议"
    elif total_evidence >= 3:
        consensus = "学界共识"
    else:
        consensus = "证据不足"
    
    # 推理说明
    reasoning_parts = []
    if has_authoritative:
        reasoning_parts.append("权威机构已明确表态")
    if high_strength > 0:
        reasoning_parts.append(f"有{high_strength}项高强度证据")
    if total_evidence > 0:
        reasoning_parts.append(f"共检索到{total_evidence}项相关证据")
    
    reasoning = "，".join(reasoning_parts) if reasoning_parts else "证据数量有限"
    
    return {
        "整体可信度": overall_credibility,
        "共识程度": consensus,
        "推理说明": reasoning
    }


def _generate_recommendations(evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """生成推荐阅读"""
    recommendations = []
    
    # 优先推荐 PubMed 论文
    pubmed_evidence = [ev for ev in evidence if ev.get("type") == "pubmed"]
    for ev in pubmed_evidence[:3]:
        recommendations.append({
            "title": ev.get("title", ""),
            "link": ev.get("url", ""),
            "relevance": f"证据强度：{ev.get('strength', '低')}"
        })
    
    # 补充 Wikipedia
    wiki_evidence = [ev for ev in evidence if ev.get("type") == "wikipedia"]
    for ev in wiki_evidence[:1]:
        recommendations.append({
            "title": ev.get("title", ""),
            "link": ev.get("url", ""),
            "relevance": "提供背景知识"
        })
    
    return recommendations


def _evaluate_paper_strength(paper: Dict[str, Any]) -> str:
    """评估论文证据强度"""
    title = paper.get("title", "").lower()
    abstract = paper.get("abstract", "").lower() if paper.get("abstract") else ""
    
    # 高强度：RCT、Meta-analysis
    if "randomized" in title or "rct" in title or "meta-analysis" in title:
        return EvidenceStrength.HIGH.value
    
    if "systematic review" in title or "系统综述" in title:
        return EvidenceStrength.HIGH.value
    
    # 中强度：观察性研究、综述
    if "review" in title or "综述" in title or "observational" in title:
        return EvidenceStrength.MEDIUM.value
    
    # 默认中强度
    return EvidenceStrength.MEDIUM.value


def _infer_paper_side(paper: Dict[str, Any]) -> str:
    """推断论文立场"""
    abstract = paper.get("abstract", "").lower() if paper.get("abstract") else ""
    title = paper.get("title", "").lower()
    
    # 检查关键词
    positive_keywords = ["effective", "beneficial", "improve", "successful", "positive"]
    negative_keywords = ["no effect", "ineffective", "fail", "negative", "insufficient"]
    
    has_positive = any(kw in abstract or kw in title for kw in positive_keywords)
    has_negative = any(kw in abstract or kw in title for kw in negative_keywords)
    
    if has_positive and not has_negative:
        return "positive"
    elif has_negative and not has_positive:
        return "negative"
    
    return "neutral"


# 保留旧的 aggregate_results 函数以兼容旧代码
def aggregate_results(
    query: str,
    search_results: Dict[str, Any],
    query_type: str
) -> Dict[str, Any]:
    """
    兼容旧版本的汇总函数
    """
    multi_angle_result = analyze_multi_angle(query, search_results, query_type)
    
    # 转换为旧格式
    confidence_data = multi_angle_result.confidence
    overall = confidence_data.get("整体可信度", "低")
    
    # 根据共识程度推断 verdict
    consensus = confidence_data.get("共识程度", "证据不足")
    if consensus == "学界共识":
        # 检查是否有权威辟谣
        if multi_angle_result.negative_view.get("evidence"):
            first_ev = multi_angle_result.negative_view["evidence"][0]
            if first_ev.get("strength") == "高":
                verdict = "false"
            else:
                verdict = "true"
        else:
            verdict = "true"
    elif consensus == "存在争议":
        verdict = "partially_true"
    else:
        verdict = "inconclusive"
    
    # 计算置信度数值
    confidence_map = {"高": 90, "中": 70, "低": 30}
    confidence_value = confidence_map.get(overall, 30)
    
    return {
        "verdict": verdict,
        "confidence": confidence_value,
        "summary": multi_angle_result.conclusion,
        "evidence": multi_angle_result.positive_view.get("evidence", []) + multi_angle_result.negative_view.get("evidence", []),
        "sources": [ev.get("source", "") for ev in multi_angle_result.positive_view.get("evidence", [])],
        "multi_angle_result": multi_angle_result.to_dict()  # 包含完整的多角度结果
    }


if __name__ == "__main__":
    # 测试
    test_results = {
        "query_type": "health_claim",
        "sources": {
            "local_myth": {
                "data": [
                    {
                        "claim": "维生素C预防新冠",
                        "truth": False,
                        "explanation": "WHO明确表示无证据表明维生素C可以预防或治疗新冠肺炎",
                        "source": "https://www.who.int"
                    }
                ]
            },
            "pubmed": {
                "data": [
                    {
                        "title": "Vitamin C and COVID-19: A systematic review",
                        "authors": ["Smith", "Johnson"],
                        "abstract": "Background: Vitamin C has been proposed...",
                        "pmid": "12345678",
                        "url": "https://pubmed.ncbi.nlm.nih.gov/12345678/"
                    }
                ]
            },
            "wikipedia": {
                "data": []
            }
        }
    }
    
    result = analyze_multi_angle("维生素C预防新冠", test_results, "health_claim")
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))