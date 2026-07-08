"""
RAG Multi-Source Retriever Module
"""
import asyncio
import aiohttp
from typing import List, Dict, Any
from xml.etree import ElementTree
import json


class MultiSourceRetriever:
    """
    Multi-source information retriever for RAG
    Sources: PubMed, Wikipedia, DuckDuckGo Search
    """
    
    def __init__(self):
        self.pubmed_search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        self.pubmed_fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        self.wikipedia_api_url = "https://en.wikipedia.org/w/api.php"
        self.duckduckgo_api_url = "https://api.duckduckgo.com/"
    
    async def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Concurrent search across multiple sources
        
        Args:
            query: Search query string
            top_k: Maximum number of results to return
            
        Returns:
            List of search results sorted by relevance
        """
        # Concurrent API calls
        tasks = [
            self._search_pubmed(query, top_k),
            self._search_wikipedia(query, top_k),
            self._search_duckduckgo(query, top_k)
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Merge and deduplicate results
        merged = self._merge_results(results, top_k)
        
        return merged
    
    async def _search_pubmed(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Search PubMed for academic papers"""
        try:
            async with aiohttp.ClientSession() as session:
                # Search for PMIDs
                search_params = {
                    "db": "pubmed",
                    "term": query,
                    "retmax": top_k,
                    "retmode": "json"
                }
                
                async with session.get(self.pubmed_search_url, params=search_params) as resp:
                    search_data = await resp.json()
                
                id_list = search_data.get("esearchresult", {}).get("idlist", [])
                
                if not id_list:
                    return []
                
                # Fetch detailed information
                fetch_params = {
                    "db": "pubmed",
                    "id": ",".join(id_list),
                    "retmode": "xml"
                }
                
                async with session.get(self.pubmed_fetch_url, params=fetch_params) as resp:
                    xml_data = await resp.text()
                
                return self._parse_pubmed_xml(xml_data)
        except Exception as e:
            return []
    
    def _parse_pubmed_xml(self, xml_data: str) -> List[Dict[str, Any]]:
        """Parse PubMed XML response"""
        papers = []
        try:
            root = ElementTree.fromstring(xml_data)
            
            for article in root.findall(".//PubmedArticle"):
                title_elem = article.find(".//ArticleTitle")
                title = title_elem.text if title_elem is not None else ""
                
                authors = []
                for author in article.findall(".//Author"):
                    lastname = author.find("LastName")
                    forename = author.find("ForeName")
                    if lastname is not None:
                        name = lastname.text
                        if forename is not None:
                            name = f"{name} {forename.text}"
                        authors.append(name)
                
                abstract_elem = article.find(".//Abstract/AbstractText")
                abstract = abstract_elem.text if abstract_elem is not None else ""
                
                pmid_elem = article.find(".//PMID")
                pmid = pmid_elem.text if pmid_elem is not None else ""
                
                papers.append({
                    "source": "pubmed",
                    "type": "academic",
                    "title": title,
                    "content": abstract,
                    "authors": authors,
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    "score": 1.0  # Base score
                })
        except Exception:
            pass
        
        return papers
    
    async def _search_wikipedia(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Search Wikipedia for articles"""
        try:
            async with aiohttp.ClientSession() as session:
                # Search for pages
                search_params = {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": top_k,
                    "format": "json"
                }
                
                async with session.get(self.wikipedia_api_url, params=search_params) as resp:
                    search_data = await resp.json()
                
                search_results = search_data.get("query", {}).get("search", [])
                
                if not search_results:
                    return []
                
                page_ids = [str(r["pageid"]) for r in search_results]
                
                # Get extracts
                extract_params = {
                    "action": "query",
                    "prop": "extracts",
                    "exintro": 1,
                    "explaintext": 1,
                    "pageids": "|".join(page_ids),
                    "format": "json"
                }
                
                async with session.get(self.wikipedia_api_url, params=extract_params) as resp:
                    extract_data = await resp.json()
                
                pages = extract_data.get("query", {}).get("pages", {})
                
                results = []
                for search_result in search_results:
                    page_id = str(search_result["pageid"])
                    page_info = pages.get(page_id, {})
                    
                    results.append({
                        "source": "wikipedia",
                        "type": "encyclopedia",
                        "title": search_result.get("title", ""),
                        "content": page_info.get("extract", ""),
                        "url": f"https://en.wikipedia.org/?curid={page_id}",
                        "score": 0.9  # Base score
                    })
                
                return results
        except Exception as e:
            return []
    
    async def _search_duckduckgo(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Search DuckDuckGo for web results"""
        try:
            async with aiohttp.ClientSession() as session:
                params = {
                    "q": query,
                    "format": "json",
                    "no_html": 1,
                    "no_redirect": 1
                }
                
                async with session.get(self.duckduckgo_api_url, params=params) as resp:
                    data = await resp.json()
                
                results = []
                
                # Parse Instant Answer
                if "AbstractText" in data and data["AbstractText"]:
                    results.append({
                        "source": "duckduckgo",
                        "type": "summary",
                        "title": data.get("AbstractSource", ""),
                        "content": data["AbstractText"],
                        "url": data.get("AbstractURL", ""),
                        "score": 0.85  # Base score
                    })
                
                # Parse related topics
                related_topics = data.get("RelatedTopics", [])
                for topic in related_topics[:top_k]:
                    if isinstance(topic, dict):
                        text = topic.get("Text", "")
                        url = topic.get("FirstURL", "")
                        if text and url:
                            results.append({
                                "source": "duckduckgo",
                                "type": "web",
                                "title": topic.get("Name", "") or text[:50],
                                "content": text,
                                "url": url,
                                "score": 0.7  # Base score
                            })
                
                return results
        except Exception as e:
            return []
    
    def _merge_results(self, results_list: List[List[Dict[str, Any]]], top_k: int) -> List[Dict[str, Any]]:
        """
        Merge results from multiple sources, deduplicate, and sort by relevance
        
        Args:
            results_list: List of result lists from each source
            top_k: Maximum results to return
            
        Returns:
            Merged and sorted results
        """
        all_results = []
        
        for results in results_list:
            if isinstance(results, list):
                all_results.extend(results)
        
        # Deduplicate by URL
        seen_urls = set()
        unique_results = []
        
        for result in all_results:
            url = result.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                unique_results.append(result)
            elif not url:
                # Handle results without URL
                unique_results.append(result)
        
        # Sort by score (higher first)
        unique_results.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        # Limit to top_k
        return unique_results[:top_k]


class RAGEngine:
    """
    RAG Engine that wraps the retriever
    """
    
    def __init__(self):
        self.retriever = MultiSourceRetriever()
    
    async def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve relevant information for a query
        
        Args:
            query: User query
            top_k: Maximum number of results
            
        Returns:
            List of retrieved documents
        """
        return await self.retriever.search(query, top_k)
    
    def format_results(self, results: List[Dict[str, Any]]) -> str:
        """
        Format retrieved results into a context string for LLM
        
        Args:
            results: List of search results
            
        Returns:
            Formatted context string
        """
        if not results:
            return "No relevant information found."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            source_type = {
                "academic": "学术论文",
                "encyclopedia": "百科全书",
                "summary": "摘要",
                "web": "网页"
            }.get(result.get("type"), "其他")
            
            part = f"【来源 {i} - {source_type}】\n"
            part += f"标题: {result.get('title', '')}\n"
            part += f"内容: {result.get('content', '')[:500]}...\n"
            part += f"链接: {result.get('url', '')}\n"
            
            if result.get('authors'):
                part += f"作者: {', '.join(result.get('authors', [])[:3])}\n"
            
            context_parts.append(part)
        
        return "\n\n".join(context_parts)


# Example usage
if __name__ == "__main__":
    import asyncio
    
    async def test():
        rag = RAGEngine()
        results = await rag.retrieve("COVID-19 vaccine effectiveness", top_k=3)
        
        print("=== Retrieved Results ===")
        for i, result in enumerate(results, 1):
            print(f"\nResult {i}:")
            print(f"Source: {result.get('source')}")
            print(f"Type: {result.get('type')}")
            print(f"Title: {result.get('title')}")
            print(f"Content: {result.get('content', '')[:200]}...")
            print(f"URL: {result.get('url')}")
        
        print("\n=== Formatted Context ===")
        print(rag.format_results(results))
    
    asyncio.run(test())