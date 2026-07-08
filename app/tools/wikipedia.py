import re
import jieba.posseg as pseg
import aiohttp
from typing import List, Dict


class WikipediaSearcher:
    """Wikipedia 实体优先搜索器"""
    
    # 需要过滤的 Wikipedia 页面标题关键词（文化娱乐类）
    FILTER_TITLES = [
        "回文", "豆腐", "生鱼片", "花枝娘", "迷因", "meme",
        "搞笑", "娱乐", "动漫", "歌曲", "电影", "电视剧"
    ]
    
    def extract_entities(self, text: str) -> List[str]:
        """提取实体名词（名词、动名词、专有名词）"""
        words = pseg.lcut(text)
        entities = []
        
        for word, flag in words:
            # 保留名词类
            if flag.startswith('n') or flag == 'vn':
                if len(word) >= 2 and word not in ["可以", "能够", "可能"]:
                    entities.append(word)
        
        # 去重并保持顺序
        seen = set()
        unique = []
        for e in entities:
            if e not in seen:
                seen.add(e)
                unique.append(e)
        
        return unique[:3]  # 最多3个实体
    
    async def search_by_entity(self, entity: str) -> List[Dict]:
        """用单个实体搜索 Wikipedia"""
        url = "https://zh.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": entity,
            "format": "json",
            "srlimit": 3,
            "srprop": "snippet",
            "srwhat": "title"  # 优先匹配标题
        }
        
        headers = {
            "User-Agent": "SciTruthAgent/1.0 (https://github.com/example/scitruth)"
        }
        
        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.get(url, params=params) as resp:
                data = await resp.json()
        
        results = data.get("query", {}).get("search", [])
        
        # 过滤无关标题
        filtered = []
        for r in results:
            title = r.get("title", "")
            # 跳过文化娱乐类
            skip = False
            for bad in self.FILTER_TITLES:
                if bad == title or bad in title:
                    skip = True
                    break
            if not skip:
                filtered.append(r)
        
        return filtered
    
    async def search(self, user_query: str) -> List[Dict]:
        """主搜索函数"""
        # 1. 提取实体
        entities = self.extract_entities(user_query)
        
        if not entities:
            return []
        
        # 2. 对每个实体单独搜索
        all_results = []
        for entity in entities:
            results = await self.search_by_entity(entity)
            for r in results:
                r["entity"] = entity  # 标记是哪个实体搜到的
                all_results.append(r)
        
        # 3. 去重（按标题）
        seen_titles = set()
        unique_results = []
        for r in all_results:
            title = r.get("title", "")
            if title not in seen_titles:
                seen_titles.add(title)
                unique_results.append(r)
        
        # 4. 计算相关性分数
        for r in unique_results:
            score = 0
            title = r.get("title", "")
            snippet = r.get("snippet", "")
            combined = f"{title}{snippet}"
            
            # 匹配实体越多分数越高
            for entity in entities:
                if entity in combined:
                    score += 10
            
            # 如果标题完全匹配实体，高分
            for entity in entities:
                if title == entity:
                    score += 50
            
            r["relevance_score"] = score
        
        # 5. 按分数排序
        unique_results.sort(key=lambda x: x["relevance_score"], reverse=True)
        
        # 添加完整信息（extract 和 url）
        final_results = []
        for r in unique_results[:3]:
            page_id = r.get("pageid")
            title = r.get("title", "")
            final_results.append({
                "title": title,
                "extract": r.get("snippet", ""),
                "pageid": page_id,
                "url": f"https://zh.wikipedia.org/wiki/{title.replace(' ', '_')}",
                "relevance_score": r.get("relevance_score", 0)
            })
        
        return final_results


# 全局实例
searcher = WikipediaSearcher()


async def search(user_query: str) -> List[Dict]:
    """对外接口"""
    return await searcher.search(user_query)


if __name__ == "__main__":
    import asyncio
    
    # 测试搜索
    test_queries = [
        "吃柠檬美白",
        "维生素C美白",
        "柠檬",
        "烟酰胺 美白"
    ]
    
    async def test():
        for query in test_queries:
            print(f"\n=== 测试查询: {query} ===")
            results = await search(query)
            print(f"结果数量: {len(results)}")
            for i, paper in enumerate(results, 1):
                print(f"{i}. [{paper['relevance_score']}] {paper['title']}")
                print(f"   URL: {paper['url']}")
    
    asyncio.run(test())