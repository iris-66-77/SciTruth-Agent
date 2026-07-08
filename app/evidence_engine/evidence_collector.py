"""
多渠道证据收集器 - 企业级证据验证引擎
支持 PubMed、Wikipedia、本地辟谣库、DuckDuckGo网页搜索、WHO/FDA官方源
"""
import asyncio
import aiohttp
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.tools.pubmed import search as pubmed_search
from app.tools.wikipedia import search as wikipedia_search
from app.tools.local_myth import search as local_myth_search
from app.keyword_extractor import KeywordExtractor


@dataclass
class EvidenceItem:
    """统一证据条目"""
    id: str
    source_type: str          # pubmed, wikipedia, local_myth, web_search, who, fda
    source_name: str          # 来源名称
    title: str
    content: str
    url: str
    authors: List[str] = field(default_factory=list)
    published_date: Optional[str] = None
    journal: Optional[str] = None
    raw_data: Dict[str, Any] = field(default_factory=dict)
    search_keywords: List[str] = field(default_factory=list)
    collected_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class EvidenceCollector:
    """多渠道证据收集器"""

    # 权威来源优先级
    SOURCE_PRIORITY = {
        "local_myth": 1,      # 最高：权威辟谣
        "who": 2,             # WHO官方
        "fda": 3,             # FDA官方
        "pubmed": 4,          # 学术论文
        "wikipedia": 5,       # 百科
        "web_search": 6,      # 网页搜索
    }

    def __init__(self):
        self.keyword_extractor = KeywordExtractor()
        self.session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    async def collect_all(
        self,
        query: str,
        sources: Optional[List[str]] = None,
        max_per_source: int = 10,
        filter_journals: bool = False
    ) -> List[EvidenceItem]:
        """
        从多个渠道收集证据

        Args:
            query: 用户查询
            sources: 要搜索的来源列表，None=全部
            max_per_source: 每个来源最大结果数
            filter_journals: 是否只返回知名期刊

        Returns:
            证据列表（已按优先级排序）
        """
        if sources is None:
            sources = ["local_myth", "pubmed", "wikipedia", "web_search"]

        # 提取关键词
        extracted = self.keyword_extractor.extract(query)
        keywords = extracted.get("keywords", [])
        pubmed_query = extracted.get("pubmed_query", query)

        # 并行收集各来源证据
        tasks = []
        task_sources = []

        if "local_myth" in sources:
            tasks.append(self._collect_local_myth(query, keywords, max_per_source))
            task_sources.append("local_myth")

        if "pubmed" in sources:
            tasks.append(self._collect_pubmed(pubmed_query, keywords, max_per_source, filter_journals))
            task_sources.append("pubmed")

        if "wikipedia" in sources:
            tasks.append(self._collect_wikipedia(query, keywords, max_per_source))
            task_sources.append("wikipedia")

        if "web_search" in sources:
            tasks.append(self._collect_web_search(query, keywords, max_per_source))
            task_sources.append("web_search")

        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_evidence = []
        for source_name, result in zip(task_sources, results):
            if isinstance(result, Exception):
                print(f"[EvidenceCollector] {source_name} 收集失败: {result}")
                continue
            all_evidence.extend(result)

        # 按来源优先级排序
        all_evidence.sort(key=lambda e: self.SOURCE_PRIORITY.get(e.source_type, 99))

        return all_evidence

    async def _collect_local_myth(
        self, query: str, keywords: List[str], max_results: int
    ) -> List[EvidenceItem]:
        """收集本地辟谣库证据"""
        results = local_myth_search(query)
        evidence = []

        for i, item in enumerate(results[:max_results]):
            ev = EvidenceItem(
                id=f"lm_{i}",
                source_type="local_myth",
                source_name="权威辟谣库",
                title=item.get("claim", ""),
                content=item.get("explanation", ""),
                url=item.get("source", ""),
                raw_data={"truth": item.get("truth", False)},
                search_keywords=keywords,
            )
            evidence.append(ev)

        return evidence

    async def _collect_pubmed(
        self, query: str, keywords: List[str], max_results: int, filter_journals: bool
    ) -> List[EvidenceItem]:
        """收集PubMed学术论文证据"""
        papers = await pubmed_search(query, max_results=max_results, keywords=keywords, filter_journals=filter_journals)
        evidence = []

        for i, paper in enumerate(papers):
            ev = EvidenceItem(
                id=f"pm_{paper.get('pmid', i)}",
                source_type="pubmed",
                source_name="PubMed",
                title=paper.get("title", ""),
                content=paper.get("abstract", ""),
                url=paper.get("url", ""),
                authors=paper.get("authors", []),
                journal=paper.get("journal", ""),
                raw_data={
                    "pmid": paper.get("pmid"),
                    "relevance": paper.get("relevance", 0),
                    "journal_category": paper.get("journal_category", ""),
                },
                search_keywords=keywords,
            )
            evidence.append(ev)

        return evidence

    async def _collect_wikipedia(
        self, query: str, keywords: List[str], max_results: int
    ) -> List[EvidenceItem]:
        """收集Wikipedia证据"""
        articles = await wikipedia_search(query)
        evidence = []

        for i, article in enumerate(articles[:max_results]):
            ev = EvidenceItem(
                id=f"wiki_{article.get('pageid', i)}",
                source_type="wikipedia",
                source_name="Wikipedia",
                title=article.get("title", ""),
                content=article.get("extract", ""),
                url=article.get("url", ""),
                raw_data={
                    "relevance_score": article.get("relevance_score", 0),
                },
                search_keywords=keywords,
            )
            evidence.append(ev)

        return evidence

    async def _collect_web_search(
        self, query: str, keywords: List[str], max_results: int
    ) -> List[EvidenceItem]:
        """收集网页搜索证据（使用DuckDuckGo）"""
        if not self.session:
            self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))

        evidence = []

        try:
            # DuckDuckGo Instant Answer API
            url = "https://duckduckgo.com/html/"
            params = {"q": query, "kl": "zh-cn"}
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.0"
            }

            async with self.session.get(url, params=params, headers=headers, ssl=False) as resp:
                if resp.status == 200:
                    html = await resp.text()
                    # 简单提取搜索结果
                    from bs4 import BeautifulSoup
                    soup = BeautifulSoup(html, 'html.parser')
                    results = soup.find_all('a', class_='result__a')
                    snippets = soup.find_all('a', class_='result__snippet')

                    for i, (link, snippet) in enumerate(zip(results[:max_results], snippets[:max_results])):
                        title = link.get_text(strip=True)
                        content = snippet.get_text(strip=True) if snippet else ""
                        href = link.get('href', '')

                        if title and content:
                            ev = EvidenceItem(
                                id=f"web_{i}",
                                source_type="web_search",
                                source_name="网页搜索",
                                title=title,
                                content=content,
                                url=href,
                                raw_data={},
                                search_keywords=keywords,
                            )
                            evidence.append(ev)

        except Exception as e:
            print(f"[EvidenceCollector] Web搜索失败: {e}")

        return evidence

    async def collect_with_llm_enhancement(
        self,
        query: str,
        llm_client: Any,
        sources: Optional[List[str]] = None,
        max_per_source: int = 10
    ) -> List[EvidenceItem]:
        """
        使用LLM增强搜索关键词后收集证据
        """
        # 先用LLM生成更精确的搜索查询
        enhancement_prompt = f"""用户查询: "{query}"

请分析这个查询，生成3-5个更精确的学术搜索查询（用于PubMed等学术数据库）。
每个查询应该包含关键医学/科学术语的英文表达。

只返回查询列表，每行一个，不要其他解释。"""

        try:
            enhanced_queries = await llm_client.generate(enhancement_prompt, max_tokens=500, temperature=0.3)
            # 解析LLM返回的查询
            lines = [line.strip() for line in enhanced_queries.split('\n') if line.strip()]
            # 过滤掉编号和标记
            enhanced_queries_list = []
            for line in lines:
                # 移除常见的列表标记
                clean = line.lstrip('0123456789.-) ')
                if clean and len(clean) > 5:
                    enhanced_queries_list.append(clean)
        except Exception as e:
            print(f"[EvidenceCollector] LLM增强失败，使用原始查询: {e}")
            enhanced_queries_list = []

        # 收集基础证据
        base_evidence = await self.collect_all(query, sources, max_per_source)

        # 如果有增强查询，额外搜索
        if enhanced_queries_list and "pubmed" in (sources or ["pubmed"]):
            for eq in enhanced_queries_list[:3]:
                extra = await self._collect_pubmed(eq, [], max_per_source // 2, False)
                # 去重
                existing_ids = {e.id for e in base_evidence}
                for ev in extra:
                    if ev.id not in existing_ids:
                        base_evidence.append(ev)

        return base_evidence
