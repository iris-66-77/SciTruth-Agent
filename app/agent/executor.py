"""
Agent 执行器 - 并发调用多个工具

⚠️ DEPRECATED: 此模块属于旧 Plan-then-Execute 管线，已被 ReAct + Reflection Agent 取代。
"""
import logging
import warnings

logger = logging.getLogger("scitruth.agent.legacy")

warnings.warn(
    "app.agent.executor is deprecated. Use app.cbc_agent.rumor_agent.RumorBusterAgent instead.",
    DeprecationWarning,
    stacklevel=2,
)
import asyncio
from typing import Dict, List, Any, Callable
from concurrent.futures import ThreadPoolExecutor
import sys
import os
import re

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 导入自定义关键词提取器
from app.keyword_extractor import KeywordExtractor

# 导入 System Prompt 管理器（禁止泛化扩词约束）
from app.agent.system_prompt import SYSTEM_PROMPT_MANAGER

# 导入 Rerank 模块
from app.reranker import merge_and_rerank, get_reranker

from app.tools.pubmed import search as pubmed_search
from app.tools.wikipedia import search as wikipedia_search
from app.tools.local_myth import search as local_myth_search

# 初始化关键词提取器
KEYWORD_EXTRACTOR = KeywordExtractor()

# 获取 System Prompt
SYSTEM_PROMPT = SYSTEM_PROMPT_MANAGER.get_system_prompt()

# 注意：由于启用了禁止泛化扩词约束，这里保留最小化的同义词映射
# 仅用于检索时的英文翻译，不用于自动扩展关键词
MINIMAL_SYNONYMS = {
    "美白": ["skin whitening", "skin lightening", "melanin reduction"],
    "柠檬": ["lemon", "citrus limon"],
    "维生素C": ["vitamin C", "ascorbic acid"],
    "烟酰胺": ["niacinamide", "vitamin B3"],
    "新冠": ["COVID-19", "coronavirus"],
}

# 重排序配置
RERANK_TOP_N = 3

# 停用词列表（过滤无意义词）
STOPWORDS = {"的", "是", "有", "在", "和", "了", "吗", "呢", "吧", "啊", "我", "你", "他", 
             "她", "它", "这", "那", "可以", "能", "会", "不", "要", "去", "来", "着", 
             "吃", "喝", "用", "做", "说", "想", "看", "听", "知道", "觉得", "认为",
             "什么", "怎么", "为什么", "哪里", "什么时候", "多少", "谁", "能美白"}

# 不相关关键词（需要过滤的内容）
IRRELEVANT_KEYWORDS = [
    # 迷因/搞笑
    "迷因", "meme", "搞笑", "搞笑视频", "表情包", "笑话", "梗", "段子",
    
    # 影视娱乐
    "电影", "电视剧", "电视剧集", "剧集", "電視劇", "電視",
    "综艺", "综艺节目", "真人秀", "选秀",
    "动漫", "动画", "卡通", "漫画",
    "音乐", "歌曲", "歌手", "专辑", "演唱会",
    "偶像", "明星", "艺人", "演员", "组合", "女团", "男团",
    
    # 食物（非相关的）
    "生鱼片", "sashimi", "寿司", "刺身",
    
    # 游戏
    "游戏", "网游", "手游", "电竞", "玩家",
    
    # 其他
    "娱乐", "节目", "频道", "直播", "主播"
]


def generate_search_queries(user_query: str) -> List[str]:
    """
    生成多维度检索词（遵循禁止泛化扩词约束）
    
    根据 System Prompt 约束：
    - 禁止泛化扩词：严格使用用户输入中的原始词汇
    - 禁止添加同义词：不得自行添加同义词或相关词
    - 禁止补充上下文：不得自行补充用户未提及的语境
    
    Args:
        user_query: 用户输入的查询
        
    Returns:
        检索词列表
    """
    # 使用关键词提取器提取关键词（优先使用）
    extracted = KEYWORD_EXTRACTOR.extract(user_query)
    keywords = extracted.get("keywords", [])
    
    queries = []
    
    # 如果有关键词，生成检索词
    if keywords:
        # 添加关键词组合
        queries.append(" ".join(keywords))
        
        # 添加单独的关键词
        for kw in keywords:
            queries.append(kw)
        
        # 如果有多个关键词，生成两两组合
        if len(keywords) >= 2:
            for i in range(len(keywords)):
                for j in range(i + 1, len(keywords)):
                    queries.append(f"{keywords[i]} {keywords[j]}")
        
        # 添加英文翻译（仅用于检索）
        english_parts = []
        for kw in keywords:
            if kw in MINIMAL_SYNONYMS:
                english_parts.extend(MINIMAL_SYNONYMS[kw])
        
        if english_parts:
            queries.append(" ".join(english_parts))
    else:
        # 如果没有提取到关键词，使用原始查询
        queries.append(user_query)
    
    # 去重并限制数量
    unique_queries = list(dict.fromkeys(queries))[:10]
    
    return unique_queries


def _extract_core_keywords(query: str) -> List[str]:
    """提取核心关键词（使用 jieba 分词）"""
    # 首先检查已知短语
    known_phrases = [
        "维生素C", "维生素E", "烟酰胺", "玻尿酸", "胶原蛋白",
        "新冠病毒", "随机对照试验", "meta分析", "系统综述"
    ]
    
    keywords = []
    remaining_query = query
    
    # 提取已知短语
    for phrase in known_phrases:
        if phrase in query:
            keywords.append(phrase)
            remaining_query = remaining_query.replace(phrase, "")
    
    # 使用 jieba 分词（如果可用）
    if JIEBA_AVAILABLE:
        words = jieba.lcut(remaining_query)
    else:
        # 回退到简单分词
        separators = r'[\s，。！？、；：""''（）【】\[\]\(\)\{\}<>《》]'
        words = re.split(separators, remaining_query)
    
    for word in words:
        word = word.strip()
        # 至少2个字符，不是停用词，不是已有的关键词
        if len(word) >= 2 and word not in STOPWORDS and word not in keywords:
            keywords.append(word)
    
    # 确保重要词被保留
    important_words = ["美白", "皮肤", "维生素", "预防", "治疗", "功效", 
                       "柠檬", "蜂蜜", "烟酰胺", "玻尿酸", "胶原蛋白"]
    for word in important_words:
        if word in query and word not in keywords:
            keywords.append(word)
    
    return keywords


def _generate_english_queries(chinese_keywords: List[str]) -> List[str]:
    """生成英文检索词"""
    english_queries = []
    english_words = []
    
    # 将中文词转换为英文
    for kw in chinese_keywords:
        if kw in SYNONYMS:
            # 取第一个英文同义词
            for syn in SYNONYMS[kw]:
                if syn.isascii():
                    english_words.append(syn)
                    break
    
    # 生成组合
    if len(english_words) >= 2:
        english_queries.append(" ".join(english_words))
        
        # 两两组合
        for i in range(len(english_words)):
            for j in range(i + 1, len(english_words)):
                english_queries.append(f"{english_words[i]} {english_words[j]}")
    
    # 单独的英文词
    for word in english_words[:3]:
        english_queries.append(word)
    
    return english_queries


def filter_irrelevant_results(results: List[Dict[str, Any]], user_query: str) -> List[Dict[str, Any]]:
    """
    过滤不相关的搜索结果（使用 jieba 词性标注判断相关性）
    
    Args:
        results: 原始搜索结果
        user_query: 用户查询
        
    Returns:
        过滤后的结果
    """
    filtered = []
    
    # 使用关键词提取器分析用户查询
    extracted = KEYWORD_EXTRACTOR.extract(user_query)
    
    for result in results:
        title = result.get("title", "")
        abstract = result.get("abstract", "") if result.get("abstract") else ""
        extract = result.get("extract", "") if result.get("extract") else ""
        claim = result.get("claim", "") if result.get("claim") else ""
        
        content = f"{title} {abstract} {extract} {claim}"
        content_lower = content.lower()
        
        # 检查是否包含不相关关键词
        contains_irrelevant = False
        for irrelevant in IRRELEVANT_KEYWORDS:
            if irrelevant.lower() in content_lower:
                contains_irrelevant = True
                break
        
        if contains_irrelevant:
            continue
        
        # 使用关键词提取器判断相关性
        if KEYWORD_EXTRACTOR.is_relevant(title, content, extracted):
            filtered.append(result)
    
    return filtered


class ToolExecutor:
    """工具执行器"""
    
    def __init__(self, max_workers: int = 3):
        self.max_workers = max_workers
        self.tools = {
            "pubmed": pubmed_search,
            "wikipedia": wikipedia_search,
            "local_myth": local_myth_search
        }
    
    async def execute(self, sources: List[str], keywords: List[str]) -> Dict[str, List[Dict[str, Any]]]:
        """
        并发执行多个工具查询
        
        Args:
            sources: 要调用的工具列表
            keywords: 搜索关键词
            
        Returns:
            各工具的查询结果
        """
        # 生成多维度检索词
        queries = generate_search_queries(" ".join(keywords))
        
        # 创建异步任务
        tasks = []
        source_names = []
        
        for source in sources:
            if source in self.tools:
                task = self._call_tool(source, queries, keywords)
                tasks.append(task)
                source_names.append(source)
        
        # 并发执行
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 整理结果
        output = {}
        for name, result in zip(source_names, results):
            if isinstance(result, Exception):
                output[name] = {"error": str(result), "data": []}
            else:
                output[name] = result
        
        return output
    
    async def _call_tool(self, tool_name: str, queries: List[str], keywords: List[str]) -> List[Dict[str, Any]]:
        """
        调用单个工具，支持多种查询方式
        
        Args:
            tool_name: 工具名称
            queries: 检索词列表
            keywords: 原始关键词列表
            
        Returns:
            查询结果列表
        """
        tool = self.tools[tool_name]
        
        # 对于 PubMed，尝试多种查询方式
        if tool_name == "pubmed":
            results = await self._search_pubmed_with_multiple_queries(queries)
            return results
        
        # 对于 Wikipedia，使用主要查询词
        if tool_name == "wikipedia":
            # 使用第一个查询词
            main_query = queries[0] if queries else " ".join(keywords)
            results = await self._search_wikipedia_with_filter(main_query, keywords)
            return results
        
        # 对于本地谣言库，使用原始关键词
        if tool_name == "local_myth":
            results = await self._search_local_myth_with_keywords(keywords)
            return results
        
        # 默认处理
        if asyncio.iscoroutinefunction(tool):
            return await tool(" ".join(keywords))
        else:
            loop = asyncio.get_event_loop()
            with ThreadPoolExecutor(max_workers=1) as executor:
                result = await loop.run_in_executor(executor, tool, " ".join(keywords))
                return result
    
    async def _search_pubmed_with_multiple_queries(self, queries: List[str]) -> List[Dict[str, Any]]:
        """使用多个检索词搜索 PubMed"""
        all_results = []
        seen_pmids = set()
        
        for query in queries[:5]:  # 最多尝试5个查询
            results = await pubmed_search(query, max_results=5)
            
            for result in results:
                pmid = result.get("pmid", "")
                if pmid and pmid not in seen_pmids:
                    seen_pmids.add(pmid)
                    all_results.append(result)
        
        return all_results[:10]  # 最多返回10条
    
    async def _search_wikipedia_with_filter(self, query: str, keywords: List[str]) -> List[Dict[str, Any]]:
        """搜索 Wikipedia 并过滤不相关结果"""
        results = await wikipedia_search(query, max_results=15)
        
        # 过滤不相关结果
        filtered = filter_irrelevant_results(results, query)
        
        return filtered[:10]  # 最多返回10条
    
    async def _search_local_myth_with_keywords(self, keywords: List[str]) -> List[Dict[str, Any]]:
        """使用多个关键词搜索本地谣言库"""
        all_results = []
        seen_claims = set()
        
        for kw in keywords[:3]:
            results = local_myth_search(kw)
            
            for result in results:
                claim = result.get("claim", "")
                if claim and claim not in seen_claims:
                    seen_claims.add(claim)
                    all_results.append(result)
        
        return all_results
    
    def execute_sync(self, sources: List[str], keywords: List[str]) -> Dict[str, List[Dict[str, Any]]]:
        """
        同步版本的执行方法
        
        Args:
            sources: 要调用的工具列表
            keywords: 搜索关键词
            
        Returns:
            各工具的查询结果
        """
        return asyncio.run(self.execute(sources, keywords))


class SearchResult:
    """搜索结果封装"""
    
    def __init__(self, source: str, data: List[Dict[str, Any]], error: str = None):
        self.source = source
        self.data = data
        self.error = error
        self.count = len(data) if data else 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "data": self.data,
            "error": self.error,
            "count": self.count
        }


async def execute_search(plan, query: str = "") -> Dict[str, Any]:
    """
    根据检索计划执行搜索，并对结果进行重排序
    
    Args:
        plan: SearchPlan 对象
        query: 用户原始查询（用于重排序）
        
    Returns:
        搜索结果（包含重排序后的结果）
    """
    executor = ToolExecutor()
    results = await executor.execute(plan.sources, plan.keywords)
    
    # 封装结果
    output = {
        "query_type": plan.query_type.value,
        "keywords": plan.keywords,
        "sources": {}
    }
    
    for source, data in results.items():
        if isinstance(data, dict):
            if "error" in data:
                output["sources"][source] = SearchResult(source, [], data["error"]).to_dict()
            elif "data" in data:
                output["sources"][source] = SearchResult(source, data["data"]).to_dict()
            else:
                output["sources"][source] = SearchResult(source, data).to_dict()
        else:
            output["sources"][source] = SearchResult(source, data).to_dict()
    
    # 执行重排序：合并所有数据源并返回 Top N
    if query:
        reranked_results = merge_and_rerank(query, output["sources"], top_n=RERANK_TOP_N)
        output["reranked_results"] = reranked_results
        output["rerank_enabled"] = get_reranker().is_available()
    else:
        output["reranked_results"] = []
        output["rerank_enabled"] = False
    
    return output


if __name__ == "__main__":
    from planner import analyze_query
    
    async def test():
        query = "吃柠檬能美白吗"
        plan = analyze_query(query)
        print(f"Query: {query}")
        print(f"Plan: {plan.to_dict()}")
        
        # 测试关键词生成
        queries = generate_search_queries(query)
        print(f"\nGenerated queries: {queries}")
        
        results = await execute_search(plan)
        for source, data in results["sources"].items():
            print(f"\n{source}: {data['count']} results")
            if data.get("data"):
                for item in data["data"][:3]:
                    title = item.get("title") or item.get("claim", "")
                    print(f"  - {title[:60]}...")
    
    asyncio.run(test())