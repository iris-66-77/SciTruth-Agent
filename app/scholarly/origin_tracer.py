"""
Scholarly Origin Tracer - Academic Knowledge Tracing Module
"""
from typing import Dict, Any, List, Optional
from datetime import datetime
import re


class ScholarlyOriginTracer:
    """
    Traces the academic origin of a claim/statement
    Provides scholarly citations without copyright infringement
    """
    
    def trace_origin(self, claim: str, search_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Trace the academic origin of a claim
        
        Args:
            claim: The claim to trace
            search_results: List of papers from PubMed/Wikipedia/etc
            
        Returns:
            Structured origin tracing result
        """
        # Filter and sort papers by publication date
        papers = self._filter_academic_sources(search_results)
        
        if not papers:
            return self._no_results_response(claim)
        
        # Find earliest paper
        earliest_paper = self._find_earliest_paper(papers)
        
        # Find key papers
        key_papers = self._identify_key_papers(papers, claim)
        
        # Build research evolution timeline
        evolution = self._build_evolution_timeline(papers)
        
        return {
            "claim": claim,
            "earliest_paper": self._format_paper_metadata(earliest_paper, is_earliest=True),
            "key_papers": key_papers[:5],
            "research_evolution": evolution,
            "total_papers_found": len(papers),
            "search_hint": self._generate_search_hint(claim, earliest_paper),
            "copyright_notice": "本结果仅提供元数据和摘要片段，不提供全文。请通过正规渠道获取论文。"
        }
    
    def _filter_academic_sources(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter to keep only academic sources"""
        academic_sources = []
        
        for result in results:
            source_type = result.get("type", "")
            
            # Keep PubMed papers
            if source_type == "pubmed":
                academic_sources.append(result)
            
            # Keep Wikipedia with citations
            elif source_type == "wikipedia":
                # Wikipedia articles often cite academic papers
                if result.get("extract"):
                    academic_sources.append({
                        "type": "wikipedia_reference",
                        "title": result.get("title"),
                        "extract": result.get("extract"),
                        "url": result.get("url"),
                        "is_secondary": True  # Mark as secondary source
                    })
        
        return academic_sources
    
    def _find_earliest_paper(self, papers: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Find the earliest published paper"""
        earliest = None
        earliest_year = datetime.now().year
        
        for paper in papers:
            pub_date = paper.get("publication_date", "")
            
            try:
                # Extract year
                if pub_date:
                    if pub_date.isdigit() and len(pub_date) == 4:
                        year = int(pub_date)
                    else:
                        year = datetime.strptime(pub_date[:10], "%Y-%m-%d").year
                    
                    if year < earliest_year:
                        earliest_year = year
                        earliest = paper
            except:
                continue
        
        # If no date found, return first paper
        if earliest is None and papers:
            earliest = papers[0]
        
        return earliest
    
    def _identify_key_papers(self, papers: List[Dict[str, Any]], claim: str) -> List[Dict[str, Any]]:
        """Identify key papers that are most relevant"""
        key_papers = []
        
        for paper in papers:
            if paper.get("type") == "pubmed":
                title = paper.get("title", "")
                abstract = paper.get("abstract", "")
                
                # Calculate relevance score
                relevance = self._calculate_relevance(title, abstract, claim)
                
                key_papers.append({
                    "title": title,
                    "authors": paper.get("authors", [])[:5],
                    "journal": paper.get("journal", ""),
                    "year": paper.get("publication_date", ""),
                    "doi": paper.get("doi", ""),
                    "pmid": paper.get("pmid", ""),
                    "abstract_preview": (abstract[:200] + "...") if abstract and len(abstract) > 200 else abstract,
                    "relevance_score": relevance,
                    "reason": self._infer_paper_role(title, abstract, claim),
                    "search_hint": f"可在PubMed搜索PMID: {paper.get('pmid', '')}或标题"
                })
        
        # Sort by relevance
        key_papers.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
        
        return key_papers
    
    def _calculate_relevance(self, title: str, abstract: str, claim: str) -> int:
        """Calculate relevance score between paper and claim"""
        score = 0
        
        # Extract keywords from claim
        claim_keywords = self._extract_keywords(claim)
        
        # Check title matches
        title_lower = title.lower()
        for keyword in claim_keywords:
            if keyword in title_lower:
                score += 20
        
        # Check abstract matches
        abstract_lower = abstract.lower() if abstract else ""
        for keyword in claim_keywords:
            if keyword in abstract_lower:
                score += 10
        
        return score
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract meaningful keywords from text"""
        # Remove common words
        stop_words = ["the", "a", "an", "is", "are", "was", "were", "be", "been", 
                      "being", "have", "has", "had", "do", "does", "did", "will",
                      "would", "could", "should", "may", "might", "must", "shall",
                      "can", "need", "dare", "ought", "used", "to", "of", "in",
                      "for", "on", "with", "at", "by", "from", "as", "into",
                      "through", "during", "before", "after", "above", "below",
                      "between", "under", "again", "further", "then", "once"]
        
        # Extract words
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        
        # Filter
        keywords = [w for w in words if w not in stop_words]
        
        return keywords[:10]
    
    def _infer_paper_role(self, title: str, abstract: str, claim: str) -> str:
        """Infer the role of this paper in the research"""
        title_lower = title.lower()
        abstract_lower = (abstract or "").lower()
        
        # Check for specific indicators
        if "first" in title_lower or "novel" in title_lower or "initial" in title_lower:
            return "首次提出该概念/假说"
        
        if "review" in title_lower or "systematic" in title_lower:
            return "系统性综述，总结现有研究"
        
        if "meta-analysis" in title_lower:
            return "荟萃分析，综合多项研究结果"
        
        if "randomized" in title_lower or "rct" in title_lower:
            return "随机对照试验，提供高质量证据"
        
        if "replication" in title_lower or "confirm" in title_lower:
            return "验证性研究，确认先前发现"
        
        if "contradict" in abstract_lower or "refute" in abstract_lower or "challenge" in abstract_lower:
            return "提出质疑或反驳"
        
        if "update" in title_lower or "latest" in title_lower or "recent" in title_lower:
            return "最新研究进展"
        
        return "相关研究"
    
    def _build_evolution_timeline(self, papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Build research evolution timeline"""
        timeline = []
        
        # Sort papers by year
        sorted_papers = sorted(
            papers,
            key=lambda x: self._extract_year(x.get("publication_date", "")),
            reverse=False
        )
        
        for paper in sorted_papers[:10]:
            year = self._extract_year(paper.get("publication_date", ""))
            
            if year:
                timeline.append({
                    "year": year,
                    "finding": self._extract_key_finding(paper),
                    "paper": paper.get("title", ""),
                    "journal": paper.get("journal", ""),
                    "type": paper.get("type", "")
                })
        
        return timeline
    
    def _extract_year(self, pub_date: str) -> Optional[int]:
        """Extract year from publication date"""
        try:
            if pub_date:
                if pub_date.isdigit() and len(pub_date) == 4:
                    return int(pub_date)
                else:
                    return datetime.strptime(pub_date[:10], "%Y-%m-%d").year
        except:
            pass
        return None
    
    def _extract_key_finding(self, paper: Dict[str, Any]) -> str:
        """Extract key finding from paper"""
        abstract = paper.get("abstract", "")
        
        if not abstract:
            return "研究内容见原文摘要"
        
        # Try to find conclusion section
        keywords = ["conclusion", "conclusions", "result", "results", "finding", "findings"]
        
        for keyword in keywords:
            idx = abstract.lower().find(keyword)
            if idx != -1:
                # Extract sentence after keyword
                finding = abstract[idx:idx+150].strip()
                return finding[:100] + "..."
        
        # Default: first 100 chars
        return abstract[:100] + "..."
    
    def _format_paper_metadata(self, paper: Dict[str, Any], is_earliest: bool = False) -> Dict[str, Any]:
        """Format paper metadata for output"""
        if not paper:
            return {}
        
        return {
            "title": paper.get("title", ""),
            "authors": paper.get("authors", [])[:5],
            "journal": paper.get("journal", ""),
            "year": paper.get("publication_date", ""),
            "doi": paper.get("doi", ""),
            "pmid": paper.get("pmid", ""),
            "abstract_preview": (paper.get("abstract", "")[:200] + "...") if paper.get("abstract") else "",
            "url": paper.get("url", ""),
            "is_earliest_source": is_earliest,
            "search_hint": self._generate_paper_search_hint(paper)
        }
    
    def _generate_paper_search_hint(self, paper: Dict[str, Any]) -> str:
        """Generate search hint for paper"""
        hints = []
        
        pmid = paper.get("pmid", "")
        if pmid:
            hints.append(f"PubMed ID: {pmid}")
        
        doi = paper.get("doi", "")
        if doi:
            hints.append(f"DOI: {doi}")
        
        title = paper.get("title", "")
        if title:
            hints.append(f"标题: {title[:50]}...")
        
        if hints:
            return "可通过以下方式检索: " + ", ".join(hints)
        
        return "可在Google Scholar/PubMed/知网搜索标题"
    
    def _generate_search_hint(self, claim: str, earliest_paper: Dict[str, Any]) -> str:
        """Generate overall search hint"""
        return f"""
建议检索方式：
1. PubMed: 搜索关键词 "{claim[:30]}"
2. Google Scholar: 搜索标题或DOI
3. 知网/万方: 搜索中文相关研究
4. 官方机构网站: WHO/CDC/NIH等

注意：本工具仅提供元数据，不提供全文下载。
"""
    
    def _no_results_response(self, claim: str) -> Dict[str, Any]:
        """Return response when no academic sources found"""
        return {
            "claim": claim,
            "earliest_paper": None,
            "key_papers": [],
            "research_evolution": [],
            "total_papers_found": 0,
            "search_hint": f"""
未找到直接相关的学术论文。

建议：
1. 在PubMed搜索: https://pubmed.ncbi.nlm.nih.gov/
2. 在Google Scholar搜索: https://scholar.google.com/
3. 检查是否为社交媒体谣言而非学术声明

注意：本工具仅追溯学术来源，不验证社交媒体传言。
""",
            "copyright_notice": "本结果仅提供元数据和摘要片段，不提供全文。请通过正规渠道获取论文。"
        }


class KnowledgeStorage:
    """
    Stores and retrieves scholarly knowledge
    """
    
    def __init__(self):
        self.knowledge_base = {}
    
    def store(self, claim: str, tracing_result: Dict[str, Any]) -> str:
        """
        Store traced knowledge
        
        Args:
            claim: The claim
            tracing_result: Tracing result
            
        Returns:
            Knowledge ID
        """
        import uuid
        knowledge_id = str(uuid.uuid4())
        
        self.knowledge_base[knowledge_id] = {
            "claim": claim,
            "tracing_result": tracing_result,
            "stored_at": datetime.now().isoformat(),
            "access_count": 0
        }
        
        return knowledge_id
    
    def retrieve(self, knowledge_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve stored knowledge"""
        if knowledge_id in self.knowledge_base:
            self.knowledge_base[knowledge_id]["access_count"] += 1
            return self.knowledge_base[knowledge_id]
        return None
    
    def search_by_claim(self, claim_keywords: str) -> List[Dict[str, Any]]:
        """Search stored knowledge by claim keywords"""
        results = []
        
        for kid, knowledge in self.knowledge_base.items():
            if claim_keywords.lower() in knowledge["claim"].lower():
                results.append({
                    "knowledge_id": kid,
                    "claim": knowledge["claim"],
                    "stored_at": knowledge["stored_at"]
                })
        
        return results
    
    def list_all(self) -> List[Dict[str, Any]]:
        """List all stored knowledge"""
        return [
            {
                "knowledge_id": kid,
                "claim": k["claim"],
                "stored_at": k["stored_at"],
                "access_count": k["access_count"]
            }
            for kid, k in self.knowledge_base.items()
        ]


# Global instances
origin_tracer = ScholarlyOriginTracer()
knowledge_storage = KnowledgeStorage()


# Example usage
if __name__ == "__main__":
    # Test tracing
    test_claim = "维生素C能预防新冠"
    test_papers = [
        {
            "type": "pubmed",
            "title": "Vitamin C and COVID-19: A systematic review",
            "authors": ["Smith", "Johnson"],
            "journal": "Nutrients",
            "publication_date": "2021",
            "abstract": "Background: Vitamin C has been proposed as a preventive measure...",
            "pmid": "12345678",
            "doi": "10.1234/test"
        }
    ]
    
    tracer = ScholarlyOriginTracer()
    result = tracer.trace_origin(test_claim, test_papers)
    print("Tracing Result:", result)