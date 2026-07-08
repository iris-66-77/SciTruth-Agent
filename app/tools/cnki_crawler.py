"""
知网(CNKI)搜索结果爬取工具

限制说明:
1. 知网需要登录才能查看完整搜索结果
2. 频繁访问会触发验证码或IP封禁
3. 建议配合已有账号的cookie使用
4. 仅用于学习和研究目的

使用方式:
1. 先在浏览器中登录知网
2. 从浏览器开发者工具中复制cookie
3. 传入cookie进行搜索
"""

import asyncio
import json
import re
import urllib.parse
from typing import List, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class CNKIPaper:
    """知网论文条目"""
    title: str
    authors: List[str]
    source: str             # 期刊名
    year: str
    url: str                # 知网详情页链接
    citations: int = 0
    abstract: str = ""
    doi: str = ""


class CNKICrawler:
    """知网搜索结果爬取器"""

    def __init__(self, cookies: Optional[str] = None):
        """
        Args:
            cookies: 从浏览器复制的知网cookie字符串，格式 "key1=value1; key2=value2"
        """
        self.base_search_url = "https://kns.cnki.net/kns8s/search"
        self.cookies = cookies or ""
        self._cookie_dict = self._parse_cookies(cookies)

    def _parse_cookies(self, cookie_str: Optional[str]) -> Dict[str, str]:
        """解析cookie字符串为字典"""
        result = {}
        if not cookie_str:
            return result
        for item in cookie_str.split(';'):
            item = item.strip()
            if '=' in item:
                k, v = item.split('=', 1)
                result[k.strip()] = v.strip()
        return result

    def build_search_url(self, query: str, page: int = 1) -> str:
        """构建知网搜索URL"""
        params = {
            "classid": "YSTT4HG0",
            "kw": query,
            "korder": "SU",
            "scope": "all",
            "currec": str((page - 1) * 20 + 1),
        }
        return f"{self.base_search_url}?{urllib.parse.urlencode(params)}"

    async def search(
        self,
        query: str,
        max_results: int = 10,
        use_playwright: bool = True
    ) -> List[CNKIPaper]:
        """
        搜索知网论文

        Args:
            query: 搜索关键词
            max_results: 最大结果数
            use_playwright: 是否使用Playwright（能处理JS渲染，但需要安装playwright）

        Returns:
            论文列表
        """
        if use_playwright:
            return await self._search_with_playwright(query, max_results)
        else:
            return await self._search_with_requests(query, max_results)

    async def _search_with_playwright(
        self,
        query: str,
        max_results: int
    ) -> List[CNKIPaper]:
        """使用Playwright爬取（推荐，能处理动态渲染）"""
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            print("[CNKICrawler] Playwright未安装，尝试: pip install playwright")
            print("[CNKICrawler] 然后运行: playwright install chromium")
            return []

        papers = []
        search_url = self.build_search_url(query)

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )

            # 设置cookie
            if self._cookie_dict:
                cookies = [
                    {"name": k, "value": v, "domain": ".cnki.net", "path": "/"}
                    for k, v in self._cookie_dict.items()
                ]
                await context.add_cookies(cookies)

            page = await context.new_page()

            try:
                await page.goto(search_url, wait_until="networkidle", timeout=30000)
                await asyncio.sleep(2)  # 等待搜索结果加载

                # 解析搜索结果
                papers = await self._parse_playwright_page(page, max_results)

            except Exception as e:
                print(f"[CNKICrawler] Playwright搜索失败: {e}")

            finally:
                await browser.close()

        return papers

    async def _parse_playwright_page(self, page, max_results: int) -> List[CNKIPaper]:
        """从Playwright页面解析论文列表"""
        papers = []

        # 知网搜索结果的选择器（基于2024年页面结构，可能随时间变化）
        # 每篇论文在一个 .result-table-list .item 中
        items = await page.query_selector_all('.result-table-list .item, .search-result .item')

        for item in items[:max_results]:
            try:
                # 标题
                title_el = await item.query_selector('.title a, .name a')
                title = await title_el.inner_text() if title_el else ""
                title = title.strip()

                # 链接
                href = await title_el.get_attribute('href') if title_el else ""
                if href and not href.startswith('http'):
                    href = f"https://kns.cnki.net{href}"

                # 作者
                author_el = await item.query_selector('.author, .source .author')
                author_text = await author_el.inner_text() if author_el else ""
                authors = [a.strip() for a in author_text.replace(' ', '').split(';') if a.strip()]

                # 来源（期刊）
                source_el = await item.query_selector('.source .source-name, .source a')
                source = await source_el.inner_text() if source_el else ""
                source = source.strip()

                # 年份
                year_el = await item.query_selector('.date, .source .date')
                year = await year_el.inner_text() if year_el else ""
                year = re.search(r'\d{4}', year)
                year = year.group() if year else ""

                # 被引次数
                cite_el = await item.query_selector('.cite, .quoted')
                cite_text = await cite_el.inner_text() if cite_el else "0"
                citations = int(re.search(r'\d+', cite_text).group()) if re.search(r'\d+', cite_text) else 0

                if title:
                    papers.append(CNKIPaper(
                        title=title,
                        authors=authors,
                        source=source,
                        year=year,
                        url=href or self.build_search_url(title),
                        citations=citations,
                    ))

            except Exception as e:
                continue

        return papers

    async def _search_with_requests(self, query: str, max_results: int) -> List[CNKIPaper]:
        """使用requests爬取（不推荐，知网有反爬）"""
        import aiohttp

        papers = []
        search_url = self.build_search_url(query)

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Referer": "https://kns.cnki.net/",
        }

        # 构建cookie头
        cookie_header = self.cookies

        try:
            async with aiohttp.ClientSession(headers=headers) as session:
                async with session.get(
                    search_url,
                    headers={"Cookie": cookie_header} if cookie_header else {},
                    timeout=aiohttp.ClientTimeout(total=30)
                ) as resp:
                    if resp.status == 200:
                        html = await resp.text()
                        papers = self._parse_html(html, max_results)
                    else:
                        print(f"[CNKICrawler] HTTP {resp.status}: 知网可能拒绝了请求")

        except Exception as e:
            print(f"[CNKICrawler] 请求失败: {e}")

        return papers

    def _parse_html(self, html: str, max_results: int) -> List[CNKIPaper]:
        """从HTML文本解析论文列表"""
        papers = []

        # 尝试多种解析策略

        # 策略1: 查找JSON数据
        json_match = re.search(r'var\s+searchResult\s*=\s*(\[.*?\]);', html, re.DOTALL)
        if not json_match:
            json_match = re.search(r'"items":\s*(\[.*?\])', html, re.DOTALL)

        if json_match:
            try:
                data = json.loads(json_match.group(1))
                for item in data[:max_results]:
                    papers.append(CNKIPaper(
                        title=item.get("title", ""),
                        authors=item.get("authors", []),
                        source=item.get("source", ""),
                        year=str(item.get("year", "")),
                        url=item.get("url", ""),
                        citations=item.get("citations", 0),
                    ))
                if papers:
                    return papers
            except:
                pass

        # 策略2: 正则解析HTML结构
        # 知网搜索结果通常包含在table中
        pattern = r'<tr[^>]*>.*?<td[^>]*class="name"[^>]*>.*?<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>.*?</td>.*?<td[^>]*class="author"[^>]*>(.*?)</td>.*?<td[^>]*class="source"[^>]*>(.*?)</td>.*?<td[^>]*class="date"[^>]*>(.*?)</td>.*?</tr>'
        items = re.findall(pattern, html, re.DOTALL | re.IGNORECASE)

        for href, title, authors, source, year in items[:max_results]:
            title = re.sub(r'<[^>]+>', '', title).strip()
            authors = re.sub(r'<[^>]+>', '', authors).strip()
            source = re.sub(r'<[^>]+>', '', source).strip()
            year = re.sub(r'<[^>]+>', '', year).strip()
            year_match = re.search(r'\d{4}', year)

            if title:
                papers.append(CNKIPaper(
                    title=title,
                    authors=[a.strip() for a in authors.split(';') if a.strip()],
                    source=source,
                    year=year_match.group() if year_match else "",
                    url=f"https://kns.cnki.net{href}" if href.startswith('/') else href,
                ))

        return papers


# ===== 便捷接口 =====

async def search_cnki(
    query: str,
    cookies: Optional[str] = None,
    max_results: int = 10,
    use_playwright: bool = True
) -> List[Dict[str, Any]]:
    """
    搜索知网论文的便捷函数

    Args:
        query: 搜索关键词
        cookies: 知网登录cookie（从浏览器复制）
        max_results: 最大结果数
        use_playwright: 是否使用Playwright

    Returns:
        论文字典列表
    """
    crawler = CNKICrawler(cookies=cookies)
    papers = await crawler.search(query, max_results, use_playwright)
    return [
        {
            "title": p.title,
            "authors": p.authors,
            "source": p.source,
            "year": p.year,
            "url": p.url,
            "citations": p.citations,
            "abstract": p.abstract,
        }
        for p in papers
    ]


# ===== 使用示例 =====

async def demo():
    """使用示例"""
    # 方式1: 无cookie（只能拿到部分公开信息，大概率失败）
    # results = await search_cnki("柠檬美白", max_results=5, use_playwright=False)

    # 方式2: 带cookie（需要先登录知网，从浏览器复制cookie）
    # cookie_str = "Ecp_ClientId=...; SID=...; c_m_LinID=..."
    # results = await search_cnki("柠檬美白", cookies=cookie_str, max_results=5)

    # 方式3: 使用Playwright（推荐，能处理JS渲染）
    print("[Demo] 正在尝试搜索知网（使用Playwright）...")
    results = await search_cnki("柠檬美白", max_results=5, use_playwright=True)

    print(f"找到 {len(results)} 篇论文:")
    for i, paper in enumerate(results, 1):
        print(f"\n{i}. {paper['title']}")
        print(f"   作者: {', '.join(paper['authors'])}")
        print(f"   来源: {paper['source']} ({paper['year']})")
        print(f"   链接: {paper['url']}")
        print(f"   被引: {paper['citations']}")


if __name__ == "__main__":
    asyncio.run(demo())
