"""
SciTruth Agent 学术分析器 - 使用学术术语映射和相关性过滤，支持知网检索
"""
import asyncio
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.keyword_extractor import KeywordExtractor
from app.tools.pubmed import search as pubmed_search
from app.tools.cnki import search as cnki_search, get_urls as cnki_get_urls
from app.tools.local_myth import search as local_myth_search

# 初始化关键词提取器
KEYWORD_EXTRACTOR = KeywordExtractor()


class AcademicAnalyzer:
    """学术分析器 - 使用学术术语映射进行精确检索，支持中英文数据库"""
    
    def __init__(self):
        self.min_results_threshold = 2
    
    async def search_pubmed(self, user_query: str, filter_journals: bool = False) -> list:
        """搜索 PubMed 学术论文（带学术术语映射）
        
        Args:
            user_query: 用户查询
            filter_journals: 是否只返回知名期刊论文（Nature、Lancet等）
        """
        print(f"[DEBUG] 搜索 PubMed: {user_query} (期刊筛选: {filter_journals})")
        
        extracted = KEYWORD_EXTRACTOR.extract(user_query)
        keywords = extracted.get("keywords", [])
        pubmed_query = extracted.get("pubmed_query", user_query)
        
        all_results = []
        seen_pmids = set()
        
        print(f"[DEBUG] 使用学术查询式: {pubmed_query}")
        
        results = await pubmed_search(pubmed_query, max_results=20, keywords=keywords, filter_journals=filter_journals)
        query_stats = [{"query": pubmed_query, "count": len(results)}]
        
        for result in results:
            pmid = result.get("pmid", "")
            if pmid and pmid not in seen_pmids:
                seen_pmids.add(pmid)
                result["query_source"] = pubmed_query
                all_results.append(result)
        
        if not all_results and keywords:
            raw_query = " ".join(keywords)
            print(f"[DEBUG] 学术查询式无结果，尝试原始关键词: {raw_query}")
            results = await pubmed_search(raw_query, max_results=10, keywords=keywords)
            query_stats.append({"query": raw_query, "count": len(results)})
            
            for result in results:
                pmid = result.get("pmid", "")
                if pmid and pmid not in seen_pmids:
                    seen_pmids.add(pmid)
                    result["query_source"] = raw_query
                    all_results.append(result)
        
        print(f"[DEBUG] PubMed 检索统计: {query_stats}")
        print(f"[DEBUG] 最终结果数: {len(all_results)}")
        
        return all_results[:15]
    
    async def search_cnki(self, user_query: str) -> list:
        """搜索知网（CNKI）学术论文"""
        print(f"[DEBUG] 搜索知网: {user_query}")
        
        try:
            results = await cnki_search(user_query, max_results=10)
            print(f"[DEBUG] 知网检索结果: {len(results)} 篇")
            
            # 添加来源标识
            for result in results:
                result["source_type"] = "cnki"
            
            return results
        except Exception as e:
            print(f"[DEBUG] 知网检索失败: {e}")
            return []
    
    def get_cnki_urls(self, user_query: str) -> dict:
        """获取中文数据库搜索URL"""
        return cnki_get_urls(user_query)
    
    async def search_local_myth(self, user_query: str) -> list:
        """搜索本地谣言库"""
        extracted = KEYWORD_EXTRACTOR.extract(user_query)
        keywords = extracted.get("keywords", [])
        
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
    
    async def analyze(self, user_query: str, filter_journals: bool = False) -> dict:
        """
        分析用户查询，使用学术术语映射
        
        Args:
            user_query: 用户查询
            filter_journals: 是否只返回知名期刊论文（Nature、Lancet、NEJM等）
        
        Returns:
            分析结果，包含：
            - success: 是否成功
            - message: 友好提示（如果结果不足）
            - pubmed_results: PubMed 论文列表
            - cnki_results: 知网论文列表
            - cnki_urls: 中文数据库搜索URL
            - local_results: 本地谣言库结果
            - keyword_suggestion: 关键词建议
            - term_mapping: 术语映射信息
            - pubmed_query: 使用的 PubMed 查询式
        """
        extracted = KEYWORD_EXTRACTOR.extract(user_query)
        if extracted.get("need_clarification", False):
            return {
                "success": False,
                "message": extracted.get("clarification_question", "请提供更多信息。"),
                "pubmed_results": [],
                "cnki_results": [],
                "cnki_urls": {},
                "local_results": [],
                "keyword_suggestion": "",
                "term_mapping": {},
                "pubmed_query": ""
            }
        
        keywords = extracted.get("keywords", [])
        term_mapping = extracted.get("academic_terms", {})
        pubmed_query = extracted.get("pubmed_query", "")
        
        # 先查本地谣言库
        local_results = await self.search_local_myth(user_query)
        
        # 并发搜索 PubMed 和知网
        pubmed_results, cnki_results = await asyncio.gather(
            self.search_pubmed(user_query, filter_journals),
            self.search_cnki(user_query)
        )
        
        # 获取知网等中文数据库的搜索URL
        cnki_urls = self.get_cnki_urls(user_query)
        
        # 计算总结果数
        total_found = len(pubmed_results) + len(cnki_results)
        
        if total_found == 0:
            suggestion = self._generate_keyword_suggestion(keywords)
            return {
                "success": False,
                "message": f"未找到相关学术文献。建议尝试：{suggestion}",
                "pubmed_results": [],
                "cnki_results": [],
                "cnki_urls": cnki_urls,
                "local_results": local_results,
                "keyword_suggestion": suggestion,
                "term_mapping": term_mapping,
                "pubmed_query": pubmed_query,
                "total_found": 0
            }
        elif total_found < self.min_results_threshold:
            suggestion = self._generate_keyword_suggestion(keywords)
            return {
                "success": False,
                "message": f"仅找到 {total_found} 篇相关文献。建议尝试：{suggestion}",
                "pubmed_results": pubmed_results,
                "cnki_results": cnki_results,
                "cnki_urls": cnki_urls,
                "local_results": local_results,
                "keyword_suggestion": suggestion,
                "term_mapping": term_mapping,
                "pubmed_query": pubmed_query,
                "total_found": total_found
            }
        
        return {
            "success": True,
            "message": "",
            "pubmed_results": pubmed_results,
            "cnki_results": cnki_results,
            "cnki_urls": cnki_urls,
            "local_results": local_results,
            "keyword_suggestion": "",
            "term_mapping": term_mapping,
            "pubmed_query": pubmed_query,
            "total_found": total_found
        }
    
    def _generate_keyword_suggestion(self, keywords: list) -> str:
        """生成关键词建议"""
        if not keywords:
            return "使用更具体的关键词，如'柠檬 维生素C 皮肤'"
        
        suggestions = []
        
        for kw in keywords:
            if kw in KEYWORD_EXTRACTOR.ACADEMIC_MAPPING:
                terms = KEYWORD_EXTRACTOR.ACADEMIC_MAPPING[kw]
                suggestions.append(f"'{kw}' 的学术术语: {', '.join(terms[:3])}")
        
        if len(keywords) >= 2:
            suggestions.append(f"尝试组合关键词: {' '.join(keywords)}")
        
        english_terms = []
        for kw in keywords:
            if kw in KEYWORD_EXTRACTOR.SYNONYMS:
                english_terms.extend(KEYWORD_EXTRACTOR.SYNONYMS[kw])
        if english_terms:
            suggestions.append(f"尝试英文关键词: {' '.join(english_terms[:3])}")
        
        suggestions.append("尝试在知网搜索中文文献")
        
        return "; ".join(suggestions) if suggestions else "使用更具体的关键词"


# 全局分析器实例
analyzer = AcademicAnalyzer()


async def analyze_query(user_query: str) -> dict:
    """对外接口：分析用户查询"""
    return await analyzer.analyze(user_query)


if __name__ == "__main__":
    async def test():
        test_queries = [
            "数字化转型 企业绩效",
            "吃柠檬能美白吗",
            "烟酰胺美白效果"
        ]
        
        for query in test_queries:
            print(f"\n=== 查询: {query} ===")
            result = await analyze_query(query)
            
            print(f"术语映射: {result.get('term_mapping', {})}")
            print(f"PubMed查询式: {result.get('pubmed_query', '')}")
            
            if result["success"]:
                print("[OK] 分析成功")
                
                if result["pubmed_results"]:
                    print(f"PubMed 结果: {len(result['pubmed_results'])} 篇")
                    for i, paper in enumerate(result["pubmed_results"][:2], 1):
                        title = paper.get('title', '') or ''
                        relevance = paper.get('relevance', 0)
                        print(f"  {i}. {title[:60]}... (相关性: {relevance:.2f})")
                
                if result["cnki_results"]:
                    print(f"\n知网结果: {len(result['cnki_results'])} 篇")
                    for i, paper in enumerate(result["cnki_results"][:2], 1):
                        title = paper.get('title', '') or ''
                        print(f"  {i}. {title[:60]}...")
                
                if result["local_results"]:
                    print(f"\n本地谣言库: {len(result['local_results'])} 条")
                    for item in result["local_results"]:
                        print(f"  - {item.get('claim', '')}")
            else:
                print(f"[FAIL] {result['message']}")
                if result["pubmed_results"]:
                    print(f"PubMed: {len(result['pubmed_results'])} 篇")
                if result["cnki_results"]:
                    print(f"知网: {len(result['cnki_results'])} 篇")
    
    asyncio.run(test())
