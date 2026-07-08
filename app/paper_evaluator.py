"""
Paper Evaluator - Academic Paper Analysis and Evaluation Module
"""
from typing import Dict, Any, List
from datetime import datetime


class PaperEvaluator:
    """
    Evaluates academic papers for evidence quality
    """
    
    # High-impact journals
    HIGH_IMPACT_JOURNALS = [
        "new england journal of medicine",
        "nejm",
        "lancet",
        "journal of the american medical association",
        "jama",
        "nature",
        "science",
        "cell",
        "the new england journal of medicine"
    ]
    
    # Study type weights
    STUDY_TYPE_WEIGHTS = {
        "rct": 100,           # Randomized Controlled Trial
        "randomized": 100,
        "randomized controlled trial": 100,
        "meta-analysis": 90,
        "meta analysis": 90,
        "systematic review": 85,
        "review": 70,
        "observational": 60,
        "cohort": 65,
        "case-control": 55,
        "case control": 55,
        "cross-sectional": 50,
        "case report": 30,
        "editorial": 20,
        "commentary": 20,
        "letter": 15
    }
    
    def evaluate(self, paper: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate a single paper's evidence level
        
        Args:
            paper: Paper dictionary with title, abstract, journal, publication_date, etc.
            
        Returns:
            Evaluation result with score, level, and reasoning
        """
        score = 50  # Base score
        reasoning = []
        
        # 1. Journal impact factor evaluation
        journal = paper.get("journal", "").lower()
        is_high_impact = any(j in journal for j in self.HIGH_IMPACT_JOURNALS)
        
        if is_high_impact:
            score += 20
            reasoning.append("发表于高影响力期刊（+20分）")
        else:
            reasoning.append("非高影响力期刊（基础分）")
        
        # 2. Study type evaluation
        abstract = (paper.get("abstract", "") + " " + paper.get("title", "")).lower()
        study_type = self._detect_study_type(abstract)
        type_score = self.STUDY_TYPE_WEIGHTS.get(study_type, 50)
        type_contribution = min(type_score // 10, 20)
        score += type_contribution
        reasoning.append(f"研究类型: {study_type}（+{type_contribution}分）")
        
        # 3. Publication date evaluation
        pub_date = paper.get("publication_date", "")
        try:
            if pub_date:
                if pub_date.isdigit() and len(pub_date) == 4:
                    year = int(pub_date)
                else:
                    year = datetime.strptime(pub_date[:10], "%Y-%m-%d").year
                
                current_year = datetime.now().year
                years_old = current_year - year
                
                if years_old <= 3:
                    score += 10
                    reasoning.append(f"发表于{year}年，较新（+10分）")
                elif years_old <= 5:
                    score += 5
                    reasoning.append(f"发表于{year}年，较新（+5分）")
                else:
                    reasoning.append(f"发表于{year}年，时间较久")
        except:
            reasoning.append("发表时间未知")
        
        # 4. Abstract quality evaluation
        abstract_text = paper.get("abstract", "")
        if len(abstract_text) > 200:
            score += 10
            reasoning.append("摘要内容完整（+10分）")
        elif len(abstract_text) > 100:
            score += 5
            reasoning.append("摘要内容较完整（+5分）")
        else:
            reasoning.append("摘要内容简短")
        
        # 5. Author count bonus
        authors = paper.get("authors", [])
        if len(authors) >= 5:
            score += 5
            reasoning.append("多作者合作研究（+5分）")
        
        # Ensure score is within bounds
        score = max(0, min(100, score))
        
        # Determine level
        if score >= 80:
            level = "高"
        elif score >= 60:
            level = "中"
        else:
            level = "低"
        
        return {
            "score": score,
            "level": level,
            "reasoning": reasoning,
            "study_type": study_type,
            "is_high_impact": is_high_impact
        }
    
    def _detect_study_type(self, text: str) -> str:
        """Detect study type from text"""
        text = text.lower()
        
        # Order matters - more specific terms first
        for study_type in self.STUDY_TYPE_WEIGHTS:
            if study_type in text:
                return study_type
        
        # Default to observational if methods section mentions data collection
        if "we conducted" in text or "data were collected" in text or "patients were" in text:
            return "observational"
        
        return "other"


class LiteratureReviewGenerator:
    """
    Generates literature reviews from collected papers
    """
    
    def generate_review(self, papers: List[Dict[str, Any]], topic: str) -> str:
        """
        Generate a literature review based on collected papers
        
        Args:
            papers: List of paper dictionaries
            topic: Research topic
            
        Returns:
            Markdown-formatted literature review
        """
        if not papers:
            return "未找到相关论文，无法生成综述。"
        
        # Group papers by theme
        themes = self._cluster_papers(papers)
        
        # Generate review sections
        sections = []
        
        # Introduction
        sections.append(f"# {topic} 研究综述\n")
        sections.append(f"本综述基于 {len(papers)} 篇相关研究文献，系统梳理该领域的研究现状与发展趋势。\n")
        
        # Background
        sections.append("## 一、研究背景与意义")
        sections.append(f"{topic} 作为当前研究热点领域，近年来受到广泛关注。以下从多个维度对相关研究进行综述分析。\n")
        
        # Thematic sections
        for theme, theme_papers in themes.items():
            sections.append(f"## 二、{theme}")
            sections.append(self._generate_theme_section(theme_papers))
        
        # Summary section
        sections.append("## 三、研究总结")
        sections.append(self._generate_summary(papers))
        
        # Recommendations
        sections.append("## 四、未来研究方向与建议")
        sections.append(self._generate_recommendations(papers))
        
        # References
        sections.append("## 五、参考文献")
        sections.append(self._generate_references(papers))
        
        return "\n".join(sections)
    
    def _cluster_papers(self, papers: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """Cluster papers into themes"""
        themes = {
            "研究方法与设计": [],
            "主要研究发现": [],
            "研究局限性": [],
            "未来研究方向": []
        }
        
        # Simple keyword-based clustering
        for paper in papers:
            abstract = paper.get("abstract", "") + " " + paper.get("title", "")
            abstract_lower = abstract.lower()
            
            if "method" in abstract_lower or "study design" in abstract_lower or "approach" in abstract_lower:
                themes["研究方法与设计"].append(paper)
            elif "found" in abstract_lower or "result" in abstract_lower or "conclusion" in abstract_lower:
                themes["主要研究发现"].append(paper)
            elif "limitation" in abstract_lower or "limitations" in abstract_lower or "shortcoming" in abstract_lower:
                themes["研究局限性"].append(paper)
            else:
                themes["未来研究方向"].append(paper)
        
        # Remove empty themes
        return {k: v for k, v in themes.items() if v}
    
    def _generate_theme_section(self, papers: List[Dict[str, Any]]) -> str:
        """Generate content for a theme section"""
        lines = []
        
        for i, paper in enumerate(papers[:5], 1):
            title = paper.get("title", "无标题")
            authors = ", ".join(paper.get("authors", [])[:3])
            journal = paper.get("journal", "")
            
            lines.append(f"{i}. **{title}**")
            if authors:
                lines.append(f"   - 作者: {authors}")
            if journal:
                lines.append(f"   - 期刊: {journal}")
            if paper.get("abstract"):
                lines.append(f"   - 摘要: {paper['abstract'][:200]}...")
            lines.append("")
        
        return "\n".join(lines)
    
    def _generate_summary(self, papers: List[Dict[str, Any]]) -> str:
        """Generate summary section"""
        summaries = []
        
        # Count study types
        study_types = {}
        for paper in papers:
            evaluator = PaperEvaluator()
            eval_result = evaluator.evaluate(paper)
            study_type = eval_result["study_type"]
            study_types[study_type] = study_types.get(study_type, 0) + 1
        
        summaries.append(f"本次综述共纳入 {len(papers)} 篇研究文献。")
        
        if study_types:
            summaries.append("研究类型分布：")
            for study_type, count in study_types.items():
                summaries.append(f"- {study_type}: {count} 篇")
        
        high_quality = sum(1 for p in papers if PaperEvaluator().evaluate(p)["level"] == "高")
        summaries.append(f"其中高质量证据（高等级）论文 {high_quality} 篇。")
        
        return "\n".join(summaries)
    
    def _generate_recommendations(self, papers: List[Dict[str, Any]]) -> str:
        """Generate recommendations"""
        return """
基于以上综述分析，提出以下研究建议：

1. **加强高质量研究设计**：建议未来研究采用更严格的随机对照试验设计，提高证据等级。

2. **关注研究空白**：当前研究在某些领域仍存在不足，建议填补这些研究空白。

3. **多中心合作研究**：鼓励开展多中心、大样本量的合作研究，提高研究结果的可靠性。

4. **长期随访研究**：建议增加长期随访研究，观察干预措施的长期效果。
"""
    
    def _generate_references(self, papers: List[Dict[str, Any]]) -> str:
        """Generate reference list"""
        lines = []
        
        for i, paper in enumerate(papers[:10], 1):
            title = paper.get("title", "无标题")
            authors = ", ".join(paper.get("authors", [])[:3])
            journal = paper.get("journal", "")
            year = paper.get("publication_date", "")
            
            ref = f"{i}. {authors}. {title}. {journal}. {year}."
            if paper.get("url"):
                ref += f" Available at: {paper['url']}"
            
            lines.append(ref)
        
        return "\n".join(lines)


class AbstractGenerator:
    """
    Generates structured abstracts from paper information
    """
    
    def generate(self, title: str, abstract: str) -> str:
        """
        Generate structured Chinese abstract
        
        Args:
            title: Paper title
            abstract: Original abstract text
            
        Returns:
            Structured abstract in Markdown format
        """
        if not abstract:
            return "缺少摘要内容，无法生成结构化摘要。"
        
        sections = []
        
        # Title
        sections.append(f"# {title}\n")
        
        # Background
        sections.append("## 一、研究背景")
        sections.append(self._extract_background(abstract))
        
        # Methods
        sections.append("## 二、研究方法")
        sections.append(self._extract_methods(abstract))
        
        # Results
        sections.append("## 三、研究结果")
        sections.append(self._extract_results(abstract))
        
        # Conclusions
        sections.append("## 四、研究结论")
        sections.append(self._extract_conclusions(abstract))
        
        # Limitations
        sections.append("## 五、研究局限性")
        sections.append(self._extract_limitations(abstract))
        
        return "\n".join(sections)
    
    def _extract_background(self, abstract: str) -> str:
        """Extract background information"""
        keywords = ["background", "introduction", "objective", "purpose", "aim", "goal"]
        
        for keyword in keywords:
            idx = abstract.lower().find(keyword)
            if idx != -1:
                # Find next section marker
                next_section = abstract.lower().find("methods", idx)
                if next_section == -1:
                    next_section = abstract.lower().find("results", idx)
                if next_section == -1:
                    next_section = abstract.lower().find("conclusion", idx)
                if next_section == -1:
                    next_section = len(abstract)
                
                return abstract[idx:next_section].strip()[:500]
        
        # Default: first 200 chars
        return abstract[:200] + "..."
    
    def _extract_methods(self, abstract: str) -> str:
        """Extract methods information"""
        keywords = ["methods", "materials and methods", "we conducted", "study design", "approach"]
        
        for keyword in keywords:
            idx = abstract.lower().find(keyword)
            if idx != -1:
                next_section = abstract.lower().find("results", idx)
                if next_section == -1:
                    next_section = abstract.lower().find("conclusion", idx)
                if next_section == -1:
                    next_section = len(abstract)
                
                return abstract[idx:next_section].strip()[:500]
        
        return "未明确描述研究方法。"
    
    def _extract_results(self, abstract: str) -> str:
        """Extract results information"""
        keywords = ["results", "findings", "we found", "conclusions", "in conclusion"]
        
        for keyword in keywords:
            idx = abstract.lower().find(keyword)
            if idx != -1:
                next_section = abstract.lower().find("conclusion", idx)
                if next_section == -1:
                    next_section = len(abstract)
                
                return abstract[idx:next_section].strip()[:500]
        
        return "未明确描述研究结果。"
    
    def _extract_conclusions(self, abstract: str) -> str:
        """Extract conclusions"""
        keywords = ["conclusions", "in conclusion", "our findings suggest", "we conclude"]
        
        for keyword in keywords:
            idx = abstract.lower().find(keyword)
            if idx != -1:
                return abstract[idx:].strip()[:500]
        
        # Try to find final sentences
        sentences = abstract.split(".")
        if len(sentences) >= 2:
            return sentences[-2].strip() + "."
        
        return "未明确给出结论。"
    
    def _extract_limitations(self, abstract: str) -> str:
        """Extract limitations"""
        keywords = ["limitations", "limitation", "shortcomings", "drawbacks"]
        
        for keyword in keywords:
            idx = abstract.lower().find(keyword)
            if idx != -1:
                return abstract[idx:].strip()[:300]
        
        return "本文未明确提及研究局限性。"


class PaperComparer:
    """
    Compares two papers and generates comparison table
    """
    
    def compare(self, paper1: Dict[str, Any], paper2: Dict[str, Any]) -> str:
        """
        Compare two papers
        
        Args:
            paper1: First paper
            paper2: Second paper
            
        Returns:
            Markdown comparison table
        """
        evaluator = PaperEvaluator()
        eval1 = evaluator.evaluate(paper1)
        eval2 = evaluator.evaluate(paper2)
        
        table = []
        table.append("| 比较维度 | 论文一 | 论文二 |")
        table.append("|----------|--------|--------|")
        
        # Basic info
        table.append(f"| **标题** | {paper1.get('title', '-')[:50]}... | {paper2.get('title', '-')[:50]}... |")
        table.append(f"| **期刊** | {paper1.get('journal', '-')[:30]} | {paper2.get('journal', '-')[:30]} |")
        table.append(f"| **发表年份** | {paper1.get('publication_date', '-')} | {paper2.get('publication_date', '-')} |")
        
        # Study info
        table.append(f"| **研究类型** | {eval1.get('study_type', '-')} | {eval2.get('study_type', '-')} |")
        
        # Sample size extraction
        sample1 = self._extract_sample_size(paper1)
        sample2 = self._extract_sample_size(paper2)
        table.append(f"| **样本量** | {sample1} | {sample2} |")
        
        # Evidence evaluation
        table.append(f"| **证据等级** | {eval1.get('level', '-')} | {eval2.get('level', '-')} |")
        table.append(f"| **证据分数** | {eval1.get('score', 0)} | {eval2.get('score', 0)} |")
        
        # Main findings
        finding1 = paper1.get("abstract", "")[:100] + "..." if paper1.get("abstract") else "-"
        finding2 = paper2.get("abstract", "")[:100] + "..." if paper2.get("abstract") else "-"
        table.append(f"| **主要发现** | {finding1} | {finding2} |")
        
        # Limitations
        limit1 = self._extract_limitations(paper1)[:50] + "..." if self._extract_limitations(paper1) else "-"
        limit2 = self._extract_limitations(paper2)[:50] + "..." if self._extract_limitations(paper2) else "-"
        table.append(f"| **局限性** | {limit1} | {limit2} |")
        
        table.append("\n## 评估对比总结")
        if eval1["score"] > eval2["score"]:
            table.append("**论文一**的证据等级更高，建议优先引用。")
        elif eval2["score"] > eval1["score"]:
            table.append("**论文二**的证据等级更高，建议优先引用。")
        else:
            table.append("两篇论文证据等级相当，可根据研究侧重点选择引用。")
        
        return "\n".join(table)
    
    def _extract_sample_size(self, paper: Dict[str, Any]) -> str:
        """Extract sample size from abstract"""
        text = paper.get("abstract", "") + " " + paper.get("title", "")
        
        # Look for sample size patterns
        import re
        patterns = [
            r"sample size (\d+)",
            r"(\d+) patients",
            r"(\d+) participants",
            r"(\d+) subjects",
            r"n\s*=\s*(\d+)"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        
        return "-"
    
    def _extract_limitations(self, paper: Dict[str, Any]) -> str:
        """Extract limitations from abstract"""
        text = paper.get("abstract", "")
        keywords = ["limitation", "limitations"]
        
        for keyword in keywords:
            idx = text.lower().find(keyword)
            if idx != -1:
                return text[idx:idx+100]
        
        return "-"


# Global instances
paper_evaluator = PaperEvaluator()
literature_review_generator = LiteratureReviewGenerator()
abstract_generator = AbstractGenerator()
paper_comparer = PaperComparer()


# Example usage
if __name__ == "__main__":
    # Test paper evaluation
    test_paper = {
        "title": "Randomized Controlled Trial of COVID-19 Vaccine Efficacy",
        "abstract": "Background: COVID-19 vaccines have been developed rapidly. Methods: We conducted a randomized controlled trial with 10,000 participants... Results: Vaccine efficacy was 95%...",
        "journal": "New England Journal of Medicine",
        "publication_date": "2023",
        "authors": ["Smith", "Johnson", "Williams"]
    }
    
    evaluator = PaperEvaluator()
    result = evaluator.evaluate(test_paper)
    print("Evaluation Result:", result)
    
    # Test abstract generator
    generator = AbstractGenerator()
    abstract = generator.generate("Test Paper", "Background: This is a test. Methods: We did something. Results: It worked. Conclusion: Good.")
    print("\nGenerated Abstract:", abstract)
    
    # Test paper comparer
    comparer = PaperComparer()
    paper2 = {
        "title": "Observational Study of Treatment Outcomes",
        "abstract": "We observed 500 patients... Results were positive...",
        "journal": "General Medical Journal",
        "publication_date": "2022"
    }
    comparison = comparer.compare(test_paper, paper2)
    print("\nComparison:\n", comparison)