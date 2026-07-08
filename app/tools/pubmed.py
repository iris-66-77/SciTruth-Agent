"""
PubMed API 工具封装 - 带有重试机制、超时设置和相关性过滤
"""
import asyncio
import aiohttp
from typing import List, Dict, Any
from xml.etree import ElementTree

# 导入关键词提取器用于相关性评分
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.keyword_extractor import KeywordExtractor


class PubMedSearcher:
    # 知名期刊列表（用于筛选顶级期刊论文）
    PRESTIGIOUS_JOURNALS = {
        "nature": ["Nature", "Nature Medicine", "Nature Biotechnology", "Nature Communications"],
        "lancet": ["The Lancet", "Lancet", "Lancet Oncology", "Lancet Neurology", "Lancet Infectious Diseases"],
        "nejm": ["The New England Journal of Medicine", "New England Journal of Medicine", "NEJM"],
        "jama": ["JAMA", "JAMA Internal Medicine", "JAMA Pediatrics"],
        "bmj": ["BMJ", "British Medical Journal"],
        "cell": ["Cell", "Cell Reports", "Cell Stem Cell"],
        "science": ["Science", "Science Advances"],
        "cell research": ["Cell Research"],
        "nature genetics": ["Nature Genetics"],
        "nature medicine": ["Nature Medicine"],
        "nature neuroscience": ["Nature Neuroscience"],
        "nature cell biology": ["Nature Cell Biology"],
        "nature immunology": ["Nature Immunology"],
        "nature biotechnology": ["Nature Biotechnology"],
        "nature methods": ["Nature Methods"],
        "nature reviews": ["Nature Reviews", "Nature Reviews Genetics", "Nature Reviews Immunology"],
        "proceedings of the national academy of sciences": ["Proceedings of the National Academy of Sciences", "PNAS"],
        "journal of the american medical association": ["Journal of the American Medical Association"],
        "annals of internal medicine": ["Annals of Internal Medicine"],
        "plos medicine": ["PLOS Medicine"],
        "plos biology": ["PLOS Biology"],
        "cell metabolism": ["Cell Metabolism"],
        "cell host & microbe": ["Cell Host & Microbe"],
        "cell reports medicine": ["Cell Reports Medicine"],
        "science translational medicine": ["Science Translational Medicine"],
        "nature translational medicine": ["Nature Translational Medicine"],
        "the lancet digital health": ["The Lancet Digital Health"],
        "the lancet planet health": ["The Lancet Planetary Health"],
        "the lancet regional health": ["The Lancet Regional Health"],
        "nature sustainability": ["Nature Sustainability"],
        "nature climate change": ["Nature Climate Change"],
        "nature energy": ["Nature Energy"],
        "nature materials": ["Nature Materials"],
        "nature physics": ["Nature Physics"],
        "nature chemistry": ["Nature Chemistry"],
        "nature nanotechnology": ["Nature Nanotechnology"],
        "nature photonics": ["Nature Photonics"],
        "nature electronics": ["Nature Electronics"],
        "nature machine intelligence": ["Nature Machine Intelligence"],
        "nature human behaviour": ["Nature Human Behaviour"],
        "nature ageing": ["Nature Ageing"],
        "nature mental health": ["Nature Mental Health"],
        "nature food": ["Nature Food"],
        "nature water": ["Nature Water"],
        "nature reviews drug discovery": ["Nature Reviews Drug Discovery"],
        "nature reviews cancer": ["Nature Reviews Cancer"],
        "nature reviews cardiology": ["Nature Reviews Cardiology"],
        "nature reviews endocrinology": ["Nature Reviews Endocrinology"],
        "nature reviews gastroenterology & hepatology": ["Nature Reviews Gastroenterology & Hepatology"],
        "nature reviews genetics": ["Nature Reviews Genetics"],
        "nature reviews immunology": ["Nature Reviews Immunology"],
        "nature reviews materials": ["Nature Reviews Materials"],
        "nature reviews microbiology": ["Nature Reviews Microbiology"],
        "nature reviews molecular cell biology": ["Nature Reviews Molecular Cell Biology"],
        "nature reviews neuroscience": ["Nature Reviews Neuroscience"],
        "nature reviews pharmacology": ["Nature Reviews Pharmacology"],
        "nature reviews physics": ["Nature Reviews Physics"],
        "nature reviews psychology": ["Nature Reviews Psychology"],
        "nature reviews Rheumatology": ["Nature Reviews Rheumatology"],
        "nature reviews urology": ["Nature Reviews Urology"],
        "nature reviews disease primers": ["Nature Reviews Disease Primers"],
    }

    def __init__(self):
        self.search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        self.fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        self.timeout = aiohttp.ClientTimeout(total=30)  # 30秒超时
        self.retries = 3  # 重试3次
        self.relevance_threshold = 0.05  # 相关性阈值（0-1）- 降低阈值以允许更多结果
        self.keyword_extractor = KeywordExtractor()

    async def search(self, query: str, max_results: int = 10, keywords: list = None, filter_journals: bool = False) -> List[Dict[str, Any]]:
        """带重试机制和相关性过滤的搜索
        
        Args:
            query: 搜索关键词
            max_results: 最大返回结果数
            keywords: 用户原始关键词（用于相关性过滤）
            filter_journals: 是否只返回知名期刊论文
        
        Returns:
            论文列表
        """
        results = await self._search_with_retry(query, max_results)
        
        # 如果提供了关键词，进行相关性过滤
        if keywords and results:
            results = self._filter_by_relevance(results, keywords)
        
        # 如果需要筛选知名期刊
        if filter_journals and results:
            results = self._filter_by_journal(results)
        
        return results
    
    def _filter_by_journal(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """筛选来自知名期刊的论文"""
        prestigious_results = []
        
        for paper in results:
            journal = paper.get("journal", "").lower()
            
            # 检查是否属于知名期刊（精确匹配）
            is_prestigious = False
            journal_category = ""
            matched_journal = ""
            
            for category, journals in self.PRESTIGIOUS_JOURNALS.items():
                for journal_name in journals:
                    journal_name_lower = journal_name.lower()
                    # 使用精确匹配或包含匹配
                    if journal_name_lower == journal or journal_name_lower in journal or journal in journal_name_lower:
                        is_prestigious = True
                        journal_category = category.capitalize()
                        matched_journal = journal_name
                        break
                if is_prestigious:
                    break
            
            if is_prestigious:
                paper["journal_category"] = journal_category
                paper["matched_journal"] = matched_journal
                prestigious_results.append(paper)
        
        print(f"[DEBUG] 期刊筛选: {len(results)} -> {len(prestigious_results)} 篇")
        
        return prestigious_results

    async def _search_with_retry(self, query: str, max_results: int, retry_count: int = 0) -> List[Dict[str, Any]]:
        """内部搜索方法，带重试机制"""
        try:
            # 禁用 SSL 验证（用于网络问题排查）
            connector = aiohttp.TCPConnector(ssl=False)

            async with aiohttp.ClientSession(connector=connector, timeout=self.timeout) as session:
                # 搜索获取 PMIDs
                search_params = {
                    "db": "pubmed",
                    "term": query,
                    "retmax": max_results * 2,  # 获取双倍结果用于过滤
                    "retmode": "json"
                }

                async with session.get(self.search_url, params=search_params) as resp:
                    if resp.status != 200:
                        raise Exception(f"HTTP {resp.status}")
                    search_data = await resp.json()

                id_list = search_data.get("esearchresult", {}).get("idlist", [])

                if not id_list:
                    return []

                # 获取论文详情
                fetch_params = {
                    "db": "pubmed",
                    "id": ",".join(id_list),
                    "retmode": "xml"
                }

                async with session.get(self.fetch_url, params=fetch_params) as resp:
                    if resp.status != 200:
                        raise Exception(f"HTTP {resp.status}")
                    xml_data = await resp.text()

                return self._parse_pubmed_xml(xml_data)

        except asyncio.TimeoutError:
            if retry_count < self.retries:
                print(f"PubMed 连接超时，重试第 {retry_count + 1} 次...")
                await asyncio.sleep(2 ** retry_count)  # 指数退避
                return await self._search_with_retry(query, max_results, retry_count + 1)
            else:
                print("PubMed 连接失败：已达到最大重试次数")
                return []

        except Exception as e:
            if retry_count < self.retries:
                print(f"PubMed 搜索错误: {e}，重试第 {retry_count + 1} 次...")
                await asyncio.sleep(2 ** retry_count)
                return await self._search_with_retry(query, max_results, retry_count + 1)
            else:
                print(f"PubMed 搜索失败：{e}")
                return []

    def _parse_pubmed_xml(self, xml_data: str) -> List[Dict[str, Any]]:
        """解析 PubMed XML 响应"""
        papers = []
        try:
            root = ElementTree.fromstring(xml_data)

            for article in root.findall(".//PubmedArticle"):
                try:
                    # 提取标题
                    title_elem = article.find(".//ArticleTitle")
                    title = title_elem.text if title_elem is not None else ""

                    # 提取作者
                    authors = []
                    for author in article.findall(".//Author"):
                        lastname = author.find("LastName")
                        forename = author.find("ForeName")
                        if lastname is not None:
                            name = lastname.text
                            if forename is not None:
                                name = f"{name} {forename.text}"
                            authors.append(name)

                    # 提取摘要
                    abstract_elem = article.find(".//Abstract/AbstractText")
                    abstract = abstract_elem.text if abstract_elem is not None else ""

                    # 提取 PMID
                    pmid_elem = article.find(".//PMID")
                    pmid = pmid_elem.text if pmid_elem is not None else ""

                    # 提取期刊名称
                    journal_elem = article.find(".//Journal/Title")
                    journal = journal_elem.text if journal_elem is not None else ""

                    papers.append({
                        "title": title,
                        "authors": authors,
                        "abstract": abstract,
                        "pmid": pmid,
                        "journal": journal,
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                    })
                except Exception:
                    continue
        except Exception as e:
            print(f"解析 XML 失败: {e}")

        return papers

    def _filter_by_relevance(self, results: List[Dict[str, Any]], keywords: list) -> List[Dict[str, Any]]:
        """根据相关性评分过滤结果"""
        scored_results = []
        
        # 皮肤相关术语（用于过滤非皮肤美白的结果）
        skin_terms = {"skin", "cutaneous", "dermatolog", "melan", "pigment", "whiten", "lighten"}
        # 需要排除的术语
        exclude_terms = {"gingival", "gum", "periodontal", "oral mucosa", "tooth", "dental"}
        
        for paper in results:
            title = paper.get("title", "") or ""
            abstract = paper.get("abstract", "") or ""
            title_lower = title.lower()
            abstract_lower = abstract.lower()
            
            # 检查是否包含排除术语（牙龈、牙齿等）
            has_exclude = any(term in title_lower or term in abstract_lower for term in exclude_terms)
            if has_exclude:
                continue
            
            # 检查是否包含皮肤相关术语
            has_skin = any(term in title_lower or term in abstract_lower for term in skin_terms)
            
            # 计算相关性评分
            relevance = self.keyword_extractor.calculate_relevance(title, abstract, keywords)
            paper["relevance"] = relevance
            
            # 如果包含皮肤相关术语，相关性加分
            if has_skin:
                relevance *= 1.5
                paper["relevance"] = relevance
            
            # 只保留高于阈值的结果
            if relevance >= self.relevance_threshold:
                scored_results.append(paper)
        
        # 按相关性排序
        scored_results.sort(key=lambda x: x.get("relevance", 0), reverse=True)
        
        print(f"[DEBUG] 相关性过滤: {len(results)} -> {len(scored_results)} 篇 (阈值: {self.relevance_threshold})")
        
        return scored_results


# 全局搜索器实例
_searcher = PubMedSearcher()


async def search(query: str, max_results: int = 10, keywords: list = None, filter_journals: bool = False) -> List[Dict[str, Any]]:
    """
    搜索 PubMed 论文（对外接口）

    Args:
        query: 搜索关键词
        max_results: 最大返回结果数
        keywords: 用户原始关键词（用于相关性过滤）
        filter_journals: 是否只返回知名期刊论文（Nature、Lancet、NEJM等）

    Returns:
        论文列表，每篇包含 title, authors, abstract, pmid, url, relevance, journal
    """
    return await _searcher.search(query, max_results, keywords, filter_journals)


if __name__ == "__main__":
    import asyncio
    
    # 测试相关性过滤
    async def test():
        # 测试普通搜索
        print("=== 测试普通搜索 ===")
        results = await search("citrus AND skin whitening", max_results=5)
        for paper in results:
            print(f"Title: {paper['title'][:60]}...")
            print(f"PMID: {paper['pmid']}")
            print("-" * 50)
        
        # 测试带关键词的相关性过滤
        print("\n=== 测试带相关性过滤的搜索 ===")
        results = await search("citrus OR lemon", max_results=10, keywords=["柠檬", "美白"])
        for paper in results[:5]:
            print(f"Title: {paper['title'][:60]}...")
            print(f"PMID: {paper['pmid']}")
            print(f"相关性: {paper.get('relevance', 0):.2f}")
            print("-" * 50)
    
    asyncio.run(test())
