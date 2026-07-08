"""
Paper Summarizer Module - 多篇论文智能总结
"""
import asyncio
from typing import List, Dict
from app.llm.deepseek import DeepSeekClient


class PaperSummarizer:
    def __init__(self, llm_client: DeepSeekClient = None):
        self.llm = llm_client

    def set_llm_client(self, client: DeepSeekClient):
        """Set the LLM client"""
        self.llm = client

    async def summarize(self, papers: List[Dict], user_query: str) -> Dict:
        """
        对多篇论文进行智能总结
        
        papers: 论文列表，每条包含 title, abstract, source, year
        user_query: 用户原始问题
        """
        if not self.llm:
            return {"success": False, "error": "LLM client not initialized"}
        
        if not papers:
            return {"success": False, "error": "未找到相关论文"}
        
        # 限制最多总结10篇，避免超出 token 限制
        papers_to_summarize = papers[:10]
        
        # 构建论文摘要文本
        papers_text = []
        for i, paper in enumerate(papers_to_summarize, 1):
            abstract = paper.get('abstract', '无摘要')
            if len(abstract) > 500:
                abstract = abstract[:500] + "..."
            
            papers_text.append(f"""
--- 论文{i} ---
标题：{paper.get('title', '无标题')}
年份：{paper.get('year', '未知')}
来源：{paper.get('source', '未知')}
摘要：{abstract}
""")
        
        # 构建系统提示词
        system_prompt = """你是一个学术文献分析助手。请基于提供的论文摘要，对用户问题进行客观分析。

输出格式（严格按以下结构）：
### 共识性结论
（列出至少2篇论文共同支持的观点，每条标注支持的论文编号）

### 争议性观点
（列出论文之间的分歧，如有）

### 研究空白
（目前研究中缺乏或不足的方面）

### 综合结论
（基于现有证据的整体判断，100字以内）"""

        user_prompt = f"""
用户问题：{user_query}

检索到的相关论文摘要：
{''.join(papers_text)}

请进行分析总结。如果论文数量不足（<3篇），请说明"证据有限"。
"""
        
        # 调用大模型生成总结
        try:
            summary_text = await self.llm.generate(user_prompt, max_tokens=2048)
            return {
                "success": True,
                "summary": summary_text,
                "paper_count": len(papers_to_summarize),
                "all_papers": papers_to_summarize
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "paper_count": len(papers_to_summarize)
            }


# Singleton instance
_summarizer = None


def get_paper_summarizer(llm_client: DeepSeekClient = None) -> PaperSummarizer:
    """
    Get or create PaperSummarizer instance
    
    Args:
        llm_client: DeepSeekClient instance
        
    Returns:
        PaperSummarizer instance
    """
    global _summarizer
    
    if _summarizer is None:
        _summarizer = PaperSummarizer(llm_client=llm_client)
    elif llm_client:
        _summarizer.set_llm_client(llm_client)
    
    return _summarizer


# Example usage
if __name__ == "__main__":
    import asyncio
    
    async def test():
        client = DeepSeekClient(api_key="sk-6034fbb5f1a84b31889ae2aa63e4a961")
        summarizer = PaperSummarizer(llm_client=client)
        
        test_papers = [
            {
                "title": "Vitamin C and COVID-19: A Randomized Controlled Trial",
                "abstract": "This study investigated the effect of vitamin C supplementation on COVID-19 outcomes. Results showed that high-dose vitamin C reduced ICU stay by 2 days on average.",
                "source": "PubMed",
                "year": "2023"
            },
            {
                "title": "Vitamin C as Adjunctive Therapy for Severe COVID-19",
                "abstract": "Our meta-analysis of 12 RCTs found that vitamin C administration was associated with lower mortality rates in severe COVID-19 patients.",
                "source": "PubMed",
                "year": "2022"
            },
            {
                "title": "Effect of Vitamin C on Viral Infections",
                "abstract": "While some studies suggest benefits, our large-scale trial found no significant effect of vitamin C on COVID-19 recovery time in non-severe cases.",
                "source": "PubMed",
                "year": "2023"
            }
        ]
        
        result = await summarizer.summarize(test_papers, "维生素C对新冠有效果吗？")
        print("Summary:", result)
    
    asyncio.run(test())