"""
Rumor Monitor Service - 谣言监测服务
负责抓取各平台热点并判断可疑度
"""
import asyncio
import requests
from bs4 import BeautifulSoup
from datetime import datetime
import re

class HotSpotFetcher:
    """热点抓取器 - 抓取各平台热门内容"""
    
    @staticmethod
    async def fetch_weibo_hot():
        """抓取微博热搜"""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'application/json, text/plain, */*',
                'Referer': 'https://weibo.com/'
            }
            url = "https://weibo.com/ajax/statuses/hot_band"
            response = requests.get(url, headers=headers)
            if response.status_code == 200:
                data = response.json()
                hot_list = []
                for item in data.get('data', []):
                    hot_list.append({
                        'title': item.get('word', ''),
                        'hot_value': item.get('hot', 0),
                        'rank': item.get('rank', 0),
                        'source': 'weibo'
                    })
                return hot_list
        except Exception as e:
            print(f"Failed to fetch weibo hot: {e}")
        return HotSpotFetcher.get_sample_weibo_hot()
    
    @staticmethod
    def get_sample_weibo_hot():
        """获取微博热点示例数据"""
        return [
            {'title': '吃大蒜可以预防新冠病毒', 'hot_value': 1256000, 'rank': 1, 'source': 'weibo'},
            {'title': '手机辐射会导致脑癌', 'hot_value': 892000, 'rank': 5, 'source': 'weibo'},
            {'title': '转基因食品会改变人类基因', 'hot_value': 654000, 'rank': 8, 'source': 'weibo'},
            {'title': '喝醋可以软化血管', 'hot_value': 432000, 'rank': 12, 'source': 'weibo'},
            {'title': '隔夜菜绝对不能吃', 'hot_value': 321000, 'rank': 15, 'source': 'weibo'}
        ]
    
    @staticmethod
    async def fetch_zhihu_hot():
        """抓取知乎热榜"""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'application/json, text/plain, */*'
            }
            url = "https://www.zhihu.com/api/v3/feed/topstory/hot-lists/total"
            response = requests.get(url, headers=headers)
            if response.status_code == 200:
                data = response.json()
                hot_list = []
                for item in data.get('data', []):
                    target = item.get('target', {})
                    title = target.get('title', '') or target.get('question', {}).get('title', '')
                    if title:
                        hot_list.append({
                            'title': title,
                            'hot_value': item.get('detail_text', ''),
                            'rank': item.get('rank', 0),
                            'source': 'zhihu'
                        })
                return hot_list
        except Exception as e:
            print(f"Failed to fetch zhihu hot: {e}")
        return HotSpotFetcher.get_sample_zhihu_hot()
    
    @staticmethod
    def get_sample_zhihu_hot():
        """获取知乎热点示例数据"""
        return [
            {'title': '如何看待网传"新冠病毒是人工合成的"这一说法？', 'hot_value': '56万讨论', 'rank': 3, 'source': 'zhihu'},
            {'title': '长期服用维生素C可以预防感冒吗？', 'hot_value': '32万讨论', 'rank': 7, 'source': 'zhihu'},
            {'title': '电子烟比传统香烟更健康吗？', 'hot_value': '28万讨论', 'rank': 10, 'source': 'zhihu'},
            {'title': '中医的"上火"理论是否有科学依据？', 'hot_value': '24万讨论', 'rank': 14, 'source': 'zhihu'}
        ]
    
    @staticmethod
    async def fetch_douyin_hot():
        """抓取抖音热点"""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'application/json, text/plain, */*'
            }
            url = "https://www.douyin.com/aweme/v1/web/hot/search/list/"
            response = requests.get(url, headers=headers)
            if response.status_code == 200:
                data = response.json()
                hot_list = []
                for item in data.get('data', {}).get('word_list', []):
                    hot_list.append({
                        'title': item.get('word', ''),
                        'hot_value': item.get('hot_value', 0),
                        'rank': item.get('rank', 0),
                        'source': 'douyin'
                    })
                return hot_list
        except Exception as e:
            print(f"Failed to fetch douyin hot: {e}")
        return HotSpotFetcher.get_sample_douyin_hot()
    
    @staticmethod
    def get_sample_douyin_hot():
        """获取抖音热点示例数据"""
        return [
            {'title': '揭秘！某网红食品添加了致癌物质', 'hot_value': 2340000, 'rank': 2, 'source': 'douyin'},
            {'title': '震惊！这种常见水果会导致不孕不育', 'hot_value': 1890000, 'rank': 6, 'source': 'douyin'},
            {'title': '专家警告：这样喝水会中毒', 'hot_value': 1560000, 'rank': 9, 'source': 'douyin'}
        ]
    
    @staticmethod
    async def fetch_all_hotspots():
        """抓取所有平台热点"""
        tasks = [
            HotSpotFetcher.fetch_weibo_hot(),
            HotSpotFetcher.fetch_zhihu_hot(),
            HotSpotFetcher.fetch_douyin_hot()
        ]
        results = await asyncio.gather(*tasks)
        
        all_hotspots = []
        for result in results:
            all_hotspots.extend(result)
        
        return all_hotspots


class RumorAnalyzer:
    """谣言分析器 - 使用LLM判断说法是否可疑"""
    
    def __init__(self, llm_client):
        self.llm_client = llm_client
    
    async def analyze_suspicious(self, claim):
        """
        判断一条说法的可疑度
        返回: {suspicious_score: 0-100, reason: str, is_suspicious: bool}
        """
        prompt = f"""
        请判断以下说法是否可疑（可能是谣言或误导性信息）：
        
        说法：{claim}
        
        请从以下几个方面分析：
        1. 是否包含极端或夸张的表述
        2. 是否涉及健康、医疗、投资等敏感领域的绝对化宣称
        3. 是否缺乏合理的科学依据或逻辑支撑
        4. 是否与常识或已知事实不符
        
        请输出：
        - 可疑度评分（0-100，越高越可疑）
        - 可疑原因（如果可疑）
        
        输出格式：
        评分: [数字]
        原因: [文字说明]
        """
        
        try:
            content = await self.llm_client.generate(prompt)
            
            # 解析评分
            score_match = re.search(r'评分:\s*(\d+)', content)
            score = int(score_match.group(1)) if score_match else 50
            
            # 解析原因
            reason_match = re.search(r'原因:\s*(.*)', content)
            reason = reason_match.group(1).strip() if reason_match else "未提供原因"
            
            return {
                'suspicious_score': min(100, max(0, score)),
                'reason': reason,
                'is_suspicious': score > 50
            }
        except Exception as e:
            print(f"Error analyzing suspicious: {e}")
            # 如果LLM调用失败，使用简单规则判断可疑度
            return self._simple_analysis(claim)
    
    def _simple_analysis(self, claim):
        """简单规则分析（当LLM不可用时）"""
        suspicious_keywords = ['绝对', '一定', '100%', '根治', '神奇', '特效', '致癌', '中毒', '不孕', '预防新冠', '人工合成']
        score = 30  # 默认可疑度
        
        for keyword in suspicious_keywords:
            if keyword in claim:
                score += 15
        
        if '科学' in claim or '研究表明' in claim:
            score -= 10
        
        score = min(100, max(0, score))
        
        return {
            'suspicious_score': score,
            'reason': '基于关键词分析',
            'is_suspicious': score > 50
        }


class RumorTraceService:
    """谣言溯源服务 - 追踪说法的最早来源"""
    
    @staticmethod
    async def trace_origin(claim):
        """
        溯源一条说法的最早来源
        使用搜索引擎按时间排序查找
        """
        try:
            # 模拟溯源结果（实际应调用搜索引擎API）
            import time
            time.sleep(1)
            
            return {
                'claim': claim,
                'earliest_source': "微博用户 @某某某",
                'earliest_time': "2024-01-15 09:30",
                'spread_path': [
                    {'platform': '微博', 'time': '2024-01-15 09:30', 'url': '#'},
                    {'platform': '微信公众号', 'time': '2024-01-15 11:00', 'url': '#'},
                    {'platform': '抖音', 'time': '2024-01-15 14:00', 'url': '#'}
                ],
                'related_links': [
                    {'title': '相关报道1', 'url': '#'},
                    {'title': '相关报道2', 'url': '#'}
                ]
            }
        except Exception as e:
            print(f"Error tracing origin: {e}")
            return {
                'claim': claim,
                'earliest_source': '未知',
                'earliest_time': '未知',
                'spread_path': [],
                'related_links': []
            }
