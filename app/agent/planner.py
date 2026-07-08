"""
Agent 规划器 - 判断场景并生成检索计划

⚠️ DEPRECATED: 此模块属于旧 Plan-then-Execute 管线，已被 ReAct + Reflection Agent 取代。
    保留仅用于向后兼容，新代码请使用 app.cbc_agent.rumor_agent.RumorBusterAgent。
"""
import logging
import warnings
from typing import Dict, List, Any
from enum import Enum

logger = logging.getLogger("scitruth.agent.legacy")

warnings.warn(
    "app.agent.planner is deprecated. Use app.cbc_agent.rumor_agent.RumorBusterAgent instead.",
    DeprecationWarning,
    stacklevel=2,
)
import re


class QueryType(Enum):
    """查询类型"""
    HEALTH_CLAIM = "health_claim"       # 健康声明验证
    SCIENTIFIC_FACT = "scientific_fact" # 科学事实查询
    MEDICAL_INFO = "medical_info"       # 医学信息
    GENERAL_QUESTION = "general_question" # 一般问题
    UNKNOWN = "unknown"


class SearchPlan:
    """检索计划"""
    def __init__(self, query_type: QueryType, sources: List[str], keywords: List[str]):
        self.query_type = query_type
        self.sources = sources  # ["pubmed", "wikipedia", "local_myth"]
        self.keywords = keywords
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_type": self.query_type.value,
            "sources": self.sources,
            "keywords": self.keywords
        }


# 关键词规则库
HEALTH_KEYWORDS = [
    "预防", "治疗", "治愈", "有效", "功效", "作用", "吃", "喝", "服用",
    "维生素", "中药", "西药", "保健品", "偏方", "秘方",
    "新冠", "病毒", "细菌", "感染", "疫苗", "口罩",
    "癌症", "肿瘤", "糖尿病", "高血压", "心脏病",
    "美白", "皮肤", "护肤", "化妆品", "成分"
]

SCIENTIFIC_KEYWORDS = [
    "原理", "机制", "研究", "实验", "发现", "证明",
    "理论", "假说", "科学", "物理", "化学", "生物",
    "基因", "细胞", "分子", "原子"
]

MEDICAL_KEYWORDS = [
    "症状", "诊断", "病因", "病理", "药物", "手术",
    "医院", "医生", "临床", "患者", "病例",
    "副作用", "禁忌", "剂量", "用法"
]

CLAIM_INDICATORS = [
    "真的吗", "假的吗", "是不是", "对不对", "正确吗",
    "传言", "谣言", "听说", "据说", "网上说",
    "朋友圈", "微信群", "抖音说"
]

# 常见食物/成分词库
INGREDIENT_KEYWORDS = [
    "柠檬", "蜂蜜", "苹果", "香蕉", "橙子", "西瓜",
    "烟酰胺", "维生素C", "维生素E", "玻尿酸", "胶原蛋白",
    "绿茶", "咖啡", "牛奶", "鸡蛋", "大蒜", "生姜"
]


def analyze_query(query: str) -> SearchPlan:
    """
    分析用户查询，生成检索计划
    
    Args:
        query: 用户输入
        
    Returns:
        SearchPlan 检索计划
    """
    query_lower = query.lower()
    keywords = _extract_keywords(query)
    
    # 判断是否为声明验证类问题
    if _is_claim_verification(query):
        return SearchPlan(
            query_type=QueryType.HEALTH_CLAIM,
            sources=["local_myth", "pubmed", "wikipedia"],
            keywords=keywords
        )
    
    # 判断是否为健康相关（包含健康关键词或成分关键词）
    if _has_keywords(query, HEALTH_KEYWORDS) or _has_keywords(query, INGREDIENT_KEYWORDS):
        return SearchPlan(
            query_type=QueryType.HEALTH_CLAIM,
            sources=["local_myth", "pubmed", "wikipedia"],
            keywords=keywords
        )
    
    # 判断是否为医学信息查询
    if _has_keywords(query, MEDICAL_KEYWORDS):
        return SearchPlan(
            query_type=QueryType.MEDICAL_INFO,
            sources=["pubmed", "wikipedia"],
            keywords=keywords
        )
    
    # 判断是否为科学事实
    if _has_keywords(query, SCIENTIFIC_KEYWORDS):
        return SearchPlan(
            query_type=QueryType.SCIENTIFIC_FACT,
            sources=["wikipedia", "pubmed"],
            keywords=keywords
        )
    
    # 默认为一般问题
    return SearchPlan(
        query_type=QueryType.GENERAL_QUESTION,
        sources=["wikipedia"],
        keywords=keywords
    )


def _is_claim_verification(query: str) -> bool:
    """判断是否为声明验证类问题"""
    for indicator in CLAIM_INDICATORS:
        if indicator in query:
            return True
    return False


def _has_keywords(query: str, keyword_list: List[str]) -> bool:
    """检查查询是否包含关键词列表中的词"""
    for keyword in keyword_list:
        if keyword in query:
            return True
    return False


def _extract_keywords(query: str) -> List[str]:
    """提取查询中的关键词，支持中文分词"""
    # 移除常见停用词
    stopwords = {"的", "是", "有", "在", "和", "了", "吗", "呢", "吧", "啊", "我", "你", "他", "可以", "能", "会", "不"}
    
    keywords = []
    
    # 首先检查是否有已知的多词关键词
    known_phrases = [
        "维生素C", "维生素E", "烟酰胺", "玻尿酸", "胶原蛋白",
        "新冠病毒", "随机对照试验", "meta分析", "系统综述"
    ]
    
    remaining_query = query
    
    # 提取已知短语
    for phrase in known_phrases:
        if phrase in query:
            keywords.append(phrase)
            remaining_query = remaining_query.replace(phrase, "")
    
    # 使用简单分词（按空格和标点）
    words = re.split(r'[\s，。！？、；：""''（）【】\[\]]+', remaining_query)
    
    for word in words:
        word = word.strip()
        if len(word) >= 2 and word not in stopwords and word not in keywords:
            keywords.append(word)
    
    # 确保至少有一个关键词
    if not keywords and query.strip():
        keywords.append(query.strip())
    
    return keywords[:10]


if __name__ == "__main__":
    # 测试
    test_queries = [
        "维生素C真的能预防新冠吗？",
        "新冠病毒的传播机制是什么？",
        "高血压患者应该注意什么？",
        "量子力学的基本原理",
        "听说5G会传播病毒，是真的吗？",
        "吃柠檬可以美白",
        "烟酰胺可以美白"
    ]
    
    for q in test_queries:
        plan = analyze_query(q)
        print(f"Query: {q}")
        print(f"Type: {plan.query_type.value}")
        print(f"Sources: {plan.sources}")
        print(f"Keywords: {plan.keywords}")
        print("-" * 50)