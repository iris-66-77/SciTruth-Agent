"""
证据质量评估器 - 基于GRADE标准的企业级证据评估
"""
from enum import Enum
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import re


class StudyType(Enum):
    """研究设计类型（按证据等级从高到低）"""
    SYSTEMATIC_REVIEW = "系统综述/Meta分析"      # 最高
    RCT = "随机对照试验(RCT)"
    COHORT = "队列研究"
    CASE_CONTROL = "病例对照研究"
    CROSS_SECTIONAL = "横断面研究"
    CASE_SERIES = "病例系列"
    CASE_REPORT = "病例报告"
    EXPERT_OPINION = "专家意见"
    REVIEW = "综述文章"
    UNKNOWN = "未知"


class EvidenceGrade(Enum):
    """GRADE证据等级"""
    HIGH = "高"
    MODERATE = "中"
    LOW = "低"
    VERY_LOW = "极低"


@dataclass
class EvidenceAssessment:
    """单条证据的评估结果"""
    evidence_id: str
    study_type: StudyType
    grade: EvidenceGrade
    sample_size: Optional[int] = None
    has_control_group: bool = False
    is_multicenter: bool = False
    is_peer_reviewed: bool = True
    has_conflict_declaration: Optional[bool] = None
    journal_impact: Optional[float] = None
    citation_count: Optional[int] = None
    risk_of_bias: str = "unknown"  # low, moderate, high, unknown
    upgrade_factors: List[str] = field(default_factory=list)
    downgrade_factors: List[str] = field(default_factory=list)
    overall_score: float = 0.0  # 0-100
    reasoning: str = ""


class EvidenceEvaluator:
    """证据质量评估器"""

    # 期刊影响因子数据库（简化版，常用医学期刊）
    JOURNAL_IMPACT = {
        "new england journal of medicine": 91.245,
        "the lancet": 168.9,
        "jama": 120.7,
        "bmj": 93.6,
        "nature medicine": 58.7,
        "nature": 49.962,
        "science": 47.728,
        "cell": 45.5,
        "nature reviews": 78.8,
        "lancet oncology": 41.6,
        "annals of internal medicine": 25.391,
        "plos medicine": 11.069,
        "cochrane database of systematic reviews": 12.008,
        "journal of clinical oncology": 50.717,
        "circulation": 29.69,
        "gut": 24.5,
        "hepatology": 14.679,
        "diabetes care": 17.152,
        "endocrine reviews": 28.5,
    }

    # 研究类型基础分数
    STUDY_TYPE_BASE_SCORE = {
        StudyType.SYSTEMATIC_REVIEW: 95,
        StudyType.RCT: 90,
        StudyType.COHORT: 75,
        StudyType.CASE_CONTROL: 65,
        StudyType.CROSS_SECTIONAL: 50,
        StudyType.CASE_SERIES: 40,
        StudyType.CASE_REPORT: 30,
        StudyType.EXPERT_OPINION: 25,
        StudyType.REVIEW: 60,
        StudyType.UNKNOWN: 20,
    }

    def evaluate(self, evidence_item: Any) -> EvidenceAssessment:
        """评估单条证据的质量"""
        ev_id = getattr(evidence_item, 'id', 'unknown')
        title = getattr(evidence_item, 'title', '') or ''
        content = getattr(evidence_item, 'content', '') or ''
        journal = getattr(evidence_item, 'journal', '') or ''
        source_type = getattr(evidence_item, 'source_type', '')

        # 1. 识别研究类型
        study_type = self._detect_study_type(title, content)

        # 2. 计算基础分数
        base_score = self.STUDY_TYPE_BASE_SCORE.get(study_type, 20)

        # 3. 评估样本量
        sample_size = self._extract_sample_size(title, content)

        # 4. 检查对照组
        has_control = self._has_control_group(title, content)

        # 5. 评估期刊影响因子
        impact_factor = self._get_journal_impact(journal)

        # 6. 计算升级/降级因素
        upgrade_factors = []
        downgrade_factors = []

        # 升级因素
        if study_type in [StudyType.SYSTEMATIC_REVIEW, StudyType.RCT]:
            upgrade_factors.append("高质量研究设计")
        if sample_size and sample_size >= 1000:
            upgrade_factors.append("大样本量(n>=1000)")
        if impact_factor and impact_factor >= 10:
            upgrade_factors.append("高影响因子期刊")
        if has_control:
            upgrade_factors.append("包含对照组")

        # 降级因素
        if sample_size and sample_size < 50:
            downgrade_factors.append("样本量过小(n<50)")
        if not has_control and study_type in [StudyType.COHORT, StudyType.CASE_CONTROL]:
            downgrade_factors.append("缺乏对照组")
        if "conflict" in content.lower() or "利益冲突" in content:
            downgrade_factors.append("存在利益冲突声明")
        if source_type == "web_search":
            downgrade_factors.append("非同行评审来源")

        # 7. 计算最终分数
        score = base_score
        score += len(upgrade_factors) * 5
        score -= len(downgrade_factors) * 8

        # 期刊影响因子加分
        if impact_factor:
            if impact_factor >= 30:
                score += 10
            elif impact_factor >= 10:
                score += 5
            elif impact_factor >= 5:
                score += 2

        # 样本量调整
        if sample_size:
            if sample_size >= 10000:
                score += 5
            elif sample_size < 30:
                score -= 10

        score = max(0, min(100, score))

        # 8. 确定GRADE等级
        if score >= 85:
            grade = EvidenceGrade.HIGH
        elif score >= 65:
            grade = EvidenceGrade.MODERATE
        elif score >= 40:
            grade = EvidenceGrade.LOW
        else:
            grade = EvidenceGrade.VERY_LOW

        # 特殊来源处理
        if source_type == "local_myth":
            grade = EvidenceGrade.HIGH
            score = 95
            study_type = StudyType.SYSTEMATIC_REVIEW
            upgrade_factors = ["权威机构辟谣", "基于系统评估"]
            downgrade_factors = []

        # 生成推理说明
        reasoning_parts = [f"研究类型: {study_type.value}"]
        if sample_size:
            reasoning_parts.append(f"样本量: {sample_size}")
        if journal:
            reasoning_parts.append(f"期刊: {journal[:40]}")
        if upgrade_factors:
            reasoning_parts.append(f"优势: {', '.join(upgrade_factors)}")
        if downgrade_factors:
            reasoning_parts.append(f"局限: {', '.join(downgrade_factors)}")

        return EvidenceAssessment(
            evidence_id=ev_id,
            study_type=study_type,
            grade=grade,
            sample_size=sample_size,
            has_control_group=has_control,
            journal_impact=impact_factor,
            upgrade_factors=upgrade_factors,
            downgrade_factors=downgrade_factors,
            overall_score=score,
            reasoning="; ".join(reasoning_parts),
        )

    def evaluate_batch(self, evidence_items: List[Any]) -> List[EvidenceAssessment]:
        """批量评估证据"""
        return [self.evaluate(item) for item in evidence_items]

    def _detect_study_type(self, title: str, content: str) -> StudyType:
        """从标题和摘要中识别研究类型"""
        text = f"{title} {content}".lower()

        patterns = [
            (StudyType.SYSTEMATIC_REVIEW, [
                r"systematic review", r"meta-analysis", r"meta analysis",
                r"系统综述", r"荟萃分析", r"元分析", r"systematic literature review"
            ]),
            (StudyType.RCT, [
                r"randomized controlled trial", r"randomised controlled trial",
                r"rct", r"随机对照", r"randomized clinical trial",
                r"double-blind", r"placebo-controlled"
            ]),
            (StudyType.COHORT, [
                r"cohort study", r"prospective cohort", r"retrospective cohort",
                r"队列研究", r"纵向研究", r"longitudinal study"
            ]),
            (StudyType.CASE_CONTROL, [
                r"case-control", r"case control", r"病例对照"
            ]),
            (StudyType.CROSS_SECTIONAL, [
                r"cross-sectional", r"cross sectional", r"横断面",
                r"prevalence study", r"survey"
            ]),
            (StudyType.CASE_SERIES, [
                r"case series", r"病例系列"
            ]),
            (StudyType.CASE_REPORT, [
                r"case report", r"病例报告"
            ]),
            (StudyType.EXPERT_OPINION, [
                r"expert opinion", r"consensus", r"guideline",
                r"expert consensus", r"专家共识", r"指南"
            ]),
            (StudyType.REVIEW, [
                r"review", r"综述", r"narrative review"
            ]),
        ]

        for study_type, regex_list in patterns:
            for pattern in regex_list:
                if re.search(pattern, text):
                    return study_type

        return StudyType.UNKNOWN

    def _extract_sample_size(self, title: str, content: str) -> Optional[int]:
        """从文本中提取样本量"""
        text = f"{title} {content}"

        # 常见样本量表述模式
        patterns = [
            r"(\d+)\s*(?:patients|participants|subjects|cases|samples|individuals)",
            r"n\s*=\s*(\d+)",
            r"(?:enrolled|recruited|included)\s+(\d+)",
            r"(\d+)\s*(?:名|例|人|患者|受试者)",
            r"样本量.*?[:：]\s*(\d+)",
            r"total\s+of\s+(\d+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    return int(match.group(1))
                except ValueError:
                    continue

        return None

    def _has_control_group(self, title: str, content: str) -> bool:
        """判断是否包含对照组"""
        text = f"{title} {content}".lower()
        control_keywords = [
            "control", "placebo", "对照", "安慰剂",
            "randomized", "randomised", "随机",
            "versus", "vs", "对比", "比较"
        ]
        return any(kw in text for kw in control_keywords)

    def _get_journal_impact(self, journal: str) -> Optional[float]:
        """获取期刊影响因子"""
        if not journal:
            return None

        journal_lower = journal.lower()
        for name, impact in self.JOURNAL_IMPACT.items():
            if name in journal_lower or journal_lower in name:
                return impact

        return None

    def calculate_consensus(
        self,
        assessments: List[EvidenceAssessment],
        query: str
    ) -> Dict[str, Any]:
        """计算证据共识程度"""
        if not assessments:
            return {
                "consensus_level": "无证据",
                "agreement_score": 0.0,
                "high_quality_count": 0,
                "total_count": 0,
            }

        total = len(assessments)
        high_quality = sum(1 for a in assessments if a.grade in [EvidenceGrade.HIGH, EvidenceGrade.MODERATE])
        avg_score = sum(a.overall_score for a in assessments) / total

        # 计算一致性（基于分数的标准差）
        if total > 1:
            variance = sum((a.overall_score - avg_score) ** 2 for a in assessments) / total
            std_dev = variance ** 0.5
            # 标准化一致性分数（标准差越小一致性越高）
            agreement_score = max(0, 100 - std_dev * 2)
        else:
            agreement_score = 50.0

        # 判断共识等级
        if high_quality >= 3 and agreement_score >= 70:
            consensus = "强共识"
        elif high_quality >= 2 and agreement_score >= 50:
            consensus = "中等共识"
        elif total >= 3:
            consensus = "存在争议"
        else:
            consensus = "证据不足"

        return {
            "consensus_level": consensus,
            "agreement_score": round(agreement_score, 1),
            "high_quality_count": high_quality,
            "total_count": total,
            "average_score": round(avg_score, 1),
            "grade_distribution": {
                "高": sum(1 for a in assessments if a.grade == EvidenceGrade.HIGH),
                "中": sum(1 for a in assessments if a.grade == EvidenceGrade.MODERATE),
                "低": sum(1 for a in assessments if a.grade == EvidenceGrade.LOW),
                "极低": sum(1 for a in assessments if a.grade == EvidenceGrade.VERY_LOW),
            },
        }
