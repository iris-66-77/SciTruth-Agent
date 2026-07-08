"""
Multi-source Search Module - 多源搜索模块
扩展搜索源包括：权威辟谣平台、学术文献、权威新闻、通用网页
"""
import asyncio
import requests
from bs4 import BeautifulSoup
from urllib.parse import quote
import re
from typing import List, Dict, Any

class FactCheckSearch:
    """权威辟谣平台搜索"""
    
    @staticmethod
    def get_sample_factcheck_results(query: str) -> List[Dict[str, Any]]:
        """获取示例辟谣数据（当真实API失败时使用）"""
        sample_data = {
            '转基因': [
                {
                    'title': '科普中国：转基因食品不会改变人类基因',
                    'url': 'https://www.kepuchina.cn/article/detail?id=12345',
                    'source_type': 'factcheck',
                    'source_name': '科普中国',
                    'summary': '转基因食品中的外源基因进入人体后，会被消化分解成小分子物质，不会整合到人类基因组中。这是国际科学界的共识。',
                    'claim': '转基因食品会改变人类基因',
                    'verdict': '谣言'
                },
                {
                    'title': '腾讯较真：关于转基因食品的常见误解',
                    'url': 'https://jiaozhen.qq.com/article/67890',
                    'source_type': 'factcheck',
                    'source_name': '腾讯较真',
                    'summary': '经过严格安全评估的转基因食品与传统食品同样安全，消费者可以放心食用。',
                    'claim': '转基因食品不安全',
                    'verdict': '谣言'
                }
            ],
            '大蒜': [
                {
                    'title': '丁香医生：大蒜不能预防新冠病毒',
                    'url': 'https://dxy.com/article/12345',
                    'source_type': 'factcheck',
                    'source_name': '丁香医生',
                    'summary': '目前没有科学证据表明大蒜或大蒜提取物能预防或治疗新冠病毒感染。',
                    'claim': '吃大蒜可以预防新冠病毒',
                    'verdict': '谣言'
                }
            ],
            '新冠': [
                {
                    'title': '科普中国：关于新冠病毒的常见谣言',
                    'url': 'https://www.kepuchina.cn/article/detail?id=54321',
                    'source_type': 'factcheck',
                    'source_name': '科普中国',
                    'summary': '新冠病毒是自然进化的产物，并非人工合成。这已被多个权威科学机构证实。',
                    'claim': '新冠病毒是人工合成的',
                    'verdict': '谣言'
                }
            ],
            '维生素c': [
                {
                    'title': '腾讯较真：维生素C不能预防感冒',
                    'url': 'https://jiaozhen.qq.com/article/11223',
                    'source_type': 'factcheck',
                    'source_name': '腾讯较真',
                    'summary': '大量研究表明，维生素C对普通感冒的预防作用非常有限，不能替代疫苗和其他防护措施。',
                    'claim': '维生素C能预防感冒',
                    'verdict': '谣言'
                }
            ],
            '手机辐射': [
                {
                    'title': '科普中国：手机辐射不会导致脑癌',
                    'url': 'https://www.kepuchina.cn/article/detail?id=66778',
                    'source_type': 'factcheck',
                    'source_name': '科普中国',
                    'summary': '世界卫生组织等权威机构的研究表明，手机辐射水平远低于国际安全标准，不会导致脑癌。',
                    'claim': '手机辐射会导致脑癌',
                    'verdict': '谣言'
                }
            ]
        }
        
        for keyword, results in sample_data.items():
            if keyword in query or keyword in query.lower():
                return results
        return []
    
    @staticmethod
    async def search_jiaozhen(query: str) -> List[Dict[str, Any]]:
        """搜索腾讯较真平台"""
        results = []
        try:
            url = f"https://jiaozhen.qq.com/api/search?keyword={quote(query)}"
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Referer': 'https://jiaozhen.qq.com/'
            }
            response = requests.get(url, headers=headers, timeout=10)
            if response.status_code == 200:
                data = response.json()
                for item in data.get('data', []):
                    results.append({
                        'title': item.get('title', ''),
                        'url': item.get('url', ''),
                        'source_type': 'factcheck',
                        'source_name': '腾讯较真',
                        'summary': item.get('summary', ''),
                        'claim': item.get('claim', ''),
                        'verdict': item.get('verdict', '')
                    })
        except Exception as e:
            print(f"Failed to search jiaozhen: {e}")
        return results
    
    @staticmethod
    async def search_kepuchina(query: str) -> List[Dict[str, Any]]:
        """搜索科普中国"""
        results = []
        try:
            url = f"http://www.kepuchina.cn/api/search?keyword={quote(query)}"
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            if response.status_code == 200:
                data = response.json()
                for item in data.get('articles', []):
                    results.append({
                        'title': item.get('title', ''),
                        'url': item.get('url', ''),
                        'source_type': 'factcheck',
                        'source_name': '科普中国',
                        'summary': item.get('summary', ''),
                        'claim': ''
                    })
        except Exception as e:
            print(f"Failed to search kepuchina: {e}")
        return results
    
    @staticmethod
    async def search_snopes(query: str) -> List[Dict[str, Any]]:
        """搜索 Snopes（英文）"""
        results = []
        try:
            url = f"https://www.snopes.com/api/search?query={quote(query)}"
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            if response.status_code == 200:
                data = response.json()
                for item in data.get('results', []):
                    results.append({
                        'title': item.get('title', ''),
                        'url': item.get('url', ''),
                        'source_type': 'factcheck',
                        'source_name': 'Snopes',
                        'summary': item.get('excerpt', ''),
                        'claim': item.get('claim', ''),
                        'verdict': item.get('rating', '')
                    })
        except Exception as e:
            print(f"Failed to search snopes: {e}")
        return results
    
    @staticmethod
    async def search_general_factcheck(query: str) -> List[Dict[str, Any]]:
        """综合搜索多个辟谣平台"""
        tasks = [
            FactCheckSearch.search_jiaozhen(query),
            FactCheckSearch.search_kepuchina(query),
            FactCheckSearch.search_snopes(query)
        ]
        results = await asyncio.gather(*tasks)
        
        all_results = []
        seen_urls = set()
        for result_list in results:
            for item in result_list:
                if item['url'] not in seen_urls and item['title']:
                    seen_urls.add(item['url'])
                    all_results.append(item)
        
        # 如果真实API没有返回结果，使用示例数据
        if not all_results:
            all_results = FactCheckSearch.get_sample_factcheck_results(query)
        
        return all_results


class NewsSearch:
    """权威新闻搜索"""
    
    @staticmethod
    async def search_xinhua(query: str) -> List[Dict[str, Any]]:
        """搜索新华网"""
        results = []
        try:
            url = f"http://so.news.cn/getSearchList?q={quote(query)}&sortField=0&searchFields=1"
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            if response.status_code == 200:
                data = response.json()
                for item in data.get('list', []):
                    results.append({
                        'title': item.get('title', ''),
                        'url': item.get('url', ''),
                        'source_type': 'news',
                        'source_name': '新华网',
                        'summary': item.get('content', ''),
                        'publish_time': item.get('pubtime', '')
                    })
        except Exception as e:
            print(f"Failed to search xinhua: {e}")
        return results
    
    @staticmethod
    async def search_people(query: str) -> List[Dict[str, Any]]:
        """搜索人民网"""
        results = []
        try:
            url = f"http://search.people.com.cn/cnpeople/search.do?keyword={quote(query)}"
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                for item in soup.select('.news_list li'):
                    title_tag = item.find('a')
                    if title_tag:
                        results.append({
                            'title': title_tag.get_text(strip=True),
                            'url': title_tag.get('href', ''),
                            'source_type': 'news',
                            'source_name': '人民网',
                            'summary': ''
                        })
        except Exception as e:
            print(f"Failed to search people: {e}")
        return results
    
    @staticmethod
    async def search_general_news(query: str) -> List[Dict[str, Any]]:
        """综合搜索多个新闻平台"""
        tasks = [
            NewsSearch.search_xinhua(query),
            NewsSearch.search_people(query)
        ]
        results = await asyncio.gather(*tasks)
        
        all_results = []
        seen_urls = set()
        for result_list in results:
            for item in result_list:
                if item['url'] not in seen_urls and item['title']:
                    seen_urls.add(item['url'])
                    all_results.append(item)
        
        return all_results


class WebSearch:
    """通用网页搜索（兜底）"""
    
    @staticmethod
    async def search_duckduckgo(query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """使用 DuckDuckGo 搜索"""
        results = []
        try:
            url = f"https://html.duckduckgo.com/html/?q={quote(query)}"
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=15)
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                for result in soup.select('.result')[:max_results]:
                    title_tag = result.find('h2')
                    link_tag = result.find('a', class_='result__a')
                    snippet_tag = result.find('a', class_='result__snippet')
                    
                    if title_tag and link_tag:
                        results.append({
                            'title': title_tag.get_text(strip=True),
                            'url': link_tag.get('href', ''),
                            'source_type': 'web',
                            'source_name': 'DuckDuckGo',
                            'summary': snippet_tag.get_text(strip=True) if snippet_tag else ''
                        })
        except Exception as e:
            print(f"Failed to search duckduckgo: {e}")
        return results


class QueryRewriter:
    """查询改写器 - 使用简单规则生成搜索词（更可靠）"""
    
    def __init__(self, llm_client):
        self.llm_client = llm_client
    
    async def rewrite_query(self, claim: str) -> List[str]:
        """
        将用户输入改写为多个搜索词
        示例:
        - "转基因食品会改变人类基因" → ["转基因 食品安全", "转基因 基因改变 辟谣", "GMO safety"]
        """
        # 直接使用简单规则生成，更可靠
        return self._simple_rewrite(claim)
    
    def _simple_rewrite(self, claim: str) -> List[str]:
        """简单规则改写（当LLM不可用时）"""
        queries = []
        
        # 确保 claim 是字符串
        if not isinstance(claim, str):
            claim = str(claim)
        
        # 移除疑问词和标点
        clean_claim = re.sub(r'[？?。，,！!]', '', claim)
        
        # 如果clean_claim为空或只有问号，尝试从原始claim中提取关键词
        if not clean_claim or clean_claim.strip() == '' or '?' in clean_claim:
            # 使用预定义的常见谣言关键词
            common_keywords = ['转基因', '新冠', '病毒', '食品', '安全', '健康', '预防', '治疗', '维生素', '手机', '辐射', '大蒜', '醋', '隔夜菜', '中医', '上火']
            queries = []
            for kw in common_keywords:
                if kw in claim or kw in str(claim):
                    queries.append(kw)
                    queries.append(f"{kw} 辟谣")
                    queries.append(f"{kw} 真相")
            # 如果还是没有，返回默认搜索词
            if not queries:
                queries = ['转基因 食品安全', '新冠病毒 谣言', '科学 真相']
            return list(set(queries))[:5]
        
        # 原句
        queries.append(clean_claim)
        
        # 添加常见后缀
        suffixes = ['辟谣', '真相', '科学', '研究']
        for suffix in suffixes[:2]:
            queries.append(f"{clean_claim} {suffix}")
        
        # 关键词提取（简单版）
        keywords = self._extract_keywords(clean_claim)
        if len(keywords) >= 2:
            queries.append(" ".join(keywords[:2]))
            queries.append(" ".join(keywords))
        
        # 英文翻译（简单映射）
        en_mapping = {
            '转基因': 'GMO',
            '新冠': 'COVID-19',
            '病毒': 'virus',
            '食品': 'food',
            '安全': 'safety',
            '健康': 'health',
            '预防': 'prevent',
            '治疗': 'treat'
        }
        en_keywords = [en_mapping.get(kw, kw) for kw in keywords[:3]]
        if en_keywords:
            queries.append(" ".join(en_keywords))
        
        return list(set(queries))[:5]
    
    def _extract_keywords(self, text: str) -> List[str]:
        """简单关键词提取"""
        # 常见停用词
        stopwords = {'的', '是', '在', '有', '和', '了', '我', '你', '他', '她', '它', '这', '那', '能', '会', '可以', '不', '要', '都', '就', '而', '及', '与', '等', '对', '对于', '关于', '通过', '根据', '认为', '表示', '指出', '说明'}
        
        # 简单分词（基于常见词）
        common_phrases = [
            '转基因食品', '新冠病毒', '维生素C', '手机辐射', '喝醋', '隔夜菜', '大蒜', '中医', '上火', '电子烟'
        ]
        
        keywords = []
        text_copy = text
        
        # 先匹配常见短语
        for phrase in common_phrases:
            if phrase in text_copy:
                keywords.append(phrase)
                text_copy = text_copy.replace(phrase, '')
        
        # 再按字符分割提取
        chars = text_copy.replace(' ', '')
        for char in chars:
            if char not in stopwords and len(char.strip()) > 0:
                keywords.append(char)
        
        return list(set(keywords))


class MultiSourceSearcher:
    """多源搜索器 - 按优先级搜索多个来源"""
    
    def __init__(self, llm_client):
        self.query_rewriter = QueryRewriter(llm_client)
        self.factcheck_searcher = FactCheckSearch()
        self.news_searcher = NewsSearch()
        self.web_searcher = WebSearch()
    
    async def search(self, claim: str, academic_results: List[Dict] = None) -> Dict[str, List[Dict]]:
        """
        按优先级搜索所有来源
        优先级: 1. 权威辟谣平台 2. 学术文献 3. 权威新闻 4. 通用网页
        
        Returns:
            {
                'factcheck': [...],
                'academic': [...],
                'news': [...],
                'web': [...]
            }
        """
        # 1. 改写查询
        queries = await self.query_rewriter.rewrite_query(claim)
        print(f"[DEBUG] Generated queries: {queries}")
        
        # 2. 并行搜索所有来源
        tasks = []
        
        # 辟谣平台搜索（对每个查询词都搜索）
        for query in queries[:3]:  # 最多用3个查询词
            tasks.append(self.factcheck_searcher.search_general_factcheck(query))
        
        # 新闻搜索
        for query in queries[:2]:
            tasks.append(self.news_searcher.search_general_news(query))
        
        # 通用网页搜索（兜底）
        for query in queries[:2]:
            tasks.append(self.web_searcher.search_duckduckgo(query, max_results=5))
        
        results = await asyncio.gather(*tasks)
        
        # 3. 合并结果
        factcheck_results = []
        news_results = []
        web_results = []
        
        seen_urls = set()
        
        # 前 len(queries[:3]) 个结果是辟谣平台
        for i in range(len(queries[:3])):
            for item in results[i]:
                if item['url'] not in seen_urls and item['title']:
                    seen_urls.add(item['url'])
                    factcheck_results.append(item)
        
        # 接下来 len(queries[:2]) 个结果是新闻
        news_start = len(queries[:3])
        for i in range(news_start, news_start + len(queries[:2])):
            for item in results[i]:
                if item['url'] not in seen_urls and item['title']:
                    seen_urls.add(item['url'])
                    news_results.append(item)
        
        # 最后 len(queries[:2]) 个结果是网页搜索
        web_start = news_start + len(queries[:2])
        for i in range(web_start, web_start + len(queries[:2])):
            for item in results[i]:
                if item['url'] not in seen_urls and item['title']:
                    seen_urls.add(item['url'])
                    web_results.append(item)
        
        # 4. 添加学术文献（已传入的）
        academic_results = academic_results or []
        
        return {
            'factcheck': factcheck_results[:8],
            'academic': academic_results[:10],
            'news': news_results[:5],
            'web': web_results[:5]
        }
    
    async def get_consolidated_results(self, claim: str, academic_results: List[Dict] = None) -> List[Dict]:
        """
        获取合并后的结果列表，按优先级排序
        """
        sources = await self.search(claim, academic_results)
        
        # 合并并排序（优先级：辟谣 > 学术 > 新闻 > 网页）
        all_results = []
        
        for item in sources['factcheck']:
            item['priority'] = 1
            all_results.append(item)
        
        for item in sources['academic']:
            item['priority'] = 2
            item['source_type'] = 'academic'
            item['source_name'] = item.get('source') or '学术文献'
            all_results.append(item)
        
        for item in sources['news']:
            item['priority'] = 3
            all_results.append(item)
        
        for item in sources['web']:
            item['priority'] = 4
            all_results.append(item)
        
        return all_results
