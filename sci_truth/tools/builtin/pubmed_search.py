"""
sci_truth.tools.builtin.pubmed_search — PubMed 学术检索工具（自含版）
=============================================================
完全自包含，不依赖 app 模块。超时 8 秒，重试 1 次。
"""
from typing import Any, Dict, List
import asyncio
import logging
import aiohttp
from xml.etree import ElementTree

from ..base import BaseTool

logger = logging.getLogger("sci_truth.tool.pubmed")

# ── 常量 ──
SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
TIMEOUT_SEC = 8       # 总超时（原30秒 → 8秒）
MAX_RETRIES = 1        # 重试次数（原3次 → 1次）


class PubMedSearchTool(BaseTool):
    """PubMed 生物医学文献数据库检索（快速版）"""

    name: str = "pubmed_search"
    description: str = (
        "搜索 PubMed 学术文献数据库，获取生物医学领域的同行评审论文。"
        "\n\n参数: query (str); max_results (int), 默认10; keywords (list)"
    )

    async def execute(self, **kwargs) -> Dict[str, Any]:
        query = kwargs.get("query", "") or kwargs.get("claim", "") or kwargs.get("text", "")
        max_results = int(kwargs.get("max_results", 8))
        keywords = kwargs.get("keywords", None)

        if not query:
            return {"source": "pubmed", "source_label": "PubMed",
                    "count": 0, "results": [], "error": "未提供查询"}

        try:
            results = await self._search(query, max_results, keywords)
            logger.info("[PubMed] '%s' → %d 条", query[:50], len(results))
            return {
                "source": "pubmed", "source_label": "PubMed",
                "count": len(results), "results": results,
            }
        except Exception as e:
            logger.error("[PubMed] 失败: %s", e)
            return {"source": "pubmed", "source_label": "PubMed",
                    "count": 0, "results": [], "error": str(e)}

    # ── 内部搜索（自含，无 app 依赖）──

    async def _search(self, query: str, max_results: int,
                      keywords: list = None) -> List[Dict[str, Any]]:
        """带短超时的搜索，失败时快速返回空列表。"""
        timeout = aiohttp.ClientTimeout(total=TIMEOUT_SEC)

        for attempt in range(MAX_RETRIES + 1):
            try:
                connector = aiohttp.TCPConnector(ssl=False, limit=10)
                async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
                    # Step 1: esearch 获取 PMIDs
                    search_params = {"db": "pubmed", "term": query,
                                     "retmax": max_results * 2, "retmode": "json"}
                    async with session.get(SEARCH_URL, params=search_params) as resp:
                        if resp.status != 200:
                            return []
                        search_data = await resp.json()

                    id_list = search_data.get("esearchresult", {}).get("idlist", [])
                    if not id_list:
                        return []

                    # Step 2: efetch 获取详情
                    fetch_params = {"db": "pubmed", "id": ",".join(id_list),
                                    "retmode": "xml"}
                    async with session.get(FETCH_URL, params=fetch_params) as resp:
                        if resp.status != 200:
                            return []
                        xml_text = await resp.text()

                    papers = self._parse_xml(xml_text)
                    # 关键词过滤
                    if keywords and papers:
                        papers = self._filter_by_keywords(papers, keywords)
                    return papers[:max_results]

            except (asyncio.TimeoutError, aiohttp.ClientError) as e:
                logger.debug("[PubMed] 尝试 %d/%d: %s", attempt + 1, MAX_RETRIES + 1, e)
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(1)
                else:
                    return []

        return []

    @staticmethod
    def _parse_xml(xml_text: str) -> List[Dict[str, Any]]:
        """解析 PubMed efetch XML → 论文列表。"""
        papers = []
        try:
            root = ElementTree.fromstring(xml_text)
            for article in root.findall(".//PubmedArticle"):
                try:
                    title_el = article.find(".//ArticleTitle")
                    title = (title_el.text or "").strip()

                    pmid_el = article.find(".//PMID")
                    pmid = (pmid_el.text or "").strip()

                    journal_el = article.find(".//Journal/Title")
                    journal = (journal_el.text or "").strip()

                    abstract_parts = []
                    for abs_text in article.findall(".//Abstract/AbstractText"):
                        if abs_text.text:
                            abstract_parts.append(abs_text.text.strip())
                    abstract = " ".join(abstract_parts)

                    authors = []
                    for author in article.findall(".//Author"):
                        ln = author.find("LastName")
                        fn = author.find("ForeName")
                        if ln is not None:
                            name = ln.text or ""
                            if fn is not None and fn.text:
                                name += " " + fn.text
                            authors.append(name.strip())

                    if title or pmid:
                        papers.append({
                            "title": title,
                            "abstract": abstract,
                            "pmid": pmid,
                            "journal": journal,
                            "authors": authors,
                            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
                        })
                except Exception:
                    continue
        except Exception as e:
            logger.debug("[PubMed] XML 解析错误: %s", e)

        return papers

    @staticmethod
    def _filter_by_keywords(papers: List[Dict], keywords: List[str]) -> List[Dict]:
        """用 jieba 分词做简单的关键词匹配过滤（替代旧的 KeywordExtractor）。"""
        if not keywords:
            return papers

        # 构建关键词集合（含单字）
        kw_set = set()
        for kw in keywords:
            kw_set.add(kw.lower())
            for ch in kw:
                if len(ch) >= 2:
                    kw_set.add(ch.lower())

        scored = []
        for p in papers:
            text = ((p.get("title") or "") + " " + (p.get("abstract") or "")).lower()
            hits = sum(1 for kw in kw_set if kw in text)
            if hits > 0:
                p["_relevance"] = hits
                scored.append(p)

        scored.sort(key=lambda x: x.pop("_relevance", 0), reverse=True)
        return scored
