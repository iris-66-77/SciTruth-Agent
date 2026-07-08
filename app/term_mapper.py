"""
学术术语映射器 - 将口语化查询映射为 MeSH 词或学术关键词
"""
from typing import List, Dict, Set


class AcademicTermMapper:
    """学术术语映射器"""
    
    def __init__(self):
        # 口语化术语到学术术语的映射表
        self.term_mappings = {
            # 美白相关
            "美白": [
                "melasma", "hyperpigmentation", "skin lightening", 
                "skin whitening", "depigmentation", "pigmentary disorders"
            ],
            "淡斑": [
                "melasma", "freckles", "lentigo", "hyperpigmentation", 
                "pigmented lesions", "age spots"
            ],
            "祛斑": [
                "melasma", "hyperpigmentation", "pigmented lesions",
                "freckles", "lentigo"
            ],
            # 抗衰老相关
            "抗衰老": [
                "anti-aging", "aging", "senescence", "longevity",
                "skin aging", "wrinkles", "collagen"
            ],
            "抗皱": [
                "wrinkles", "rhytides", "skin aging", "anti-wrinkle",
                "collagen degradation"
            ],
            "紧致": [
                "skin firmness", "collagen", "elastin", "tightening"
            ],
            # 防脱发相关
            "防脱发": [
                "alopecia", "hair loss", "hair growth", "androgenetic alopecia",
                "hair follicle", "dihydrotestosterone"
            ],
            "生发": [
                "hair growth", "hair regeneration", "hair follicle",
                "alopecia", "minoxidil"
            ],
            # 护肤成分
            "烟酰胺": [
                "niacinamide", "vitamin B3", "nicotinamide"
            ],
            "维生素C": [
                "vitamin C", "ascorbic acid", "L-ascorbic acid"
            ],
            "维生素E": [
                "vitamin E", "tocopherol", "alpha-tocopherol"
            ],
            "玻尿酸": [
                "hyaluronic acid", "hyaluronan"
            ],
            "胶原蛋白": [
                "collagen", "collagen peptides"
            ],
            "视黄醇": [
                "retinol", "vitamin A", "retinoids"
            ],
            "果酸": [
                "alpha-hydroxy acids", "AHAs", "glycolic acid", "lactic acid"
            ],
            "水杨酸": [
                "salicylic acid", "beta-hydroxy acid", "BHA"
            ],
            # 健康相关
            "预防": [
                "prevention", "prophylaxis", "preventive"
            ],
            "治疗": [
                "treatment", "therapy", "therapeutic"
            ],
            "功效": [
                "efficacy", "effectiveness", "benefits"
            ],
            "副作用": [
                "side effects", "adverse effects", "toxicity"
            ],
            # 疾病相关
            "新冠": [
                "COVID-19", "SARS-CoV-2", "coronavirus disease 2019"
            ],
            "感冒": [
                "common cold", "cold", "upper respiratory tract infection"
            ],
            "癌症": [
                "cancer", "neoplasm", "tumor", "carcinoma"
            ],
            "炎症": [
                "inflammation", "inflammatory"
            ],
            "感染": [
                "infection", "infectious"
            ],
            # 皮肤问题
            "痘痘": [
                "acne", "acne vulgaris", "pimples"
            ],
            "痤疮": [
                "acne", "acne vulgaris"
            ],
            "敏感肌": [
                "sensitive skin", "skin sensitivity", "irritation"
            ],
            "泛红": [
                "erythema", "redness", "flushing"
            ],
            # 其他
            "抗氧化": [
                "antioxidant", "oxidative stress", "free radicals"
            ],
            "保湿": [
                "moisturization", "hydration", "skin hydration"
            ],
            "防晒": [
                "sunscreen", "UV protection", "sun protection",
                "ultraviolet radiation"
            ]
        }
        
        # 常用学术连接词
        self.boolean_operators = {
            'AND': 'AND',
            'OR': 'OR',
            'NOT': 'NOT'
        }
    
    def get_academic_terms(self, term: str) -> List[str]:
        """获取口语化术语对应的学术术语"""
        term = term.strip()
        if term in self.term_mappings:
            return self.term_mappings[term]
        return []
    
    def expand_query(self, keywords: List[str]) -> Dict[str, List[str]]:
        """
        扩展查询关键词为学术术语
        
        Args:
            keywords: 原始关键词列表
            
        Returns:
            扩展后的学术术语字典，key为原始词，value为对应的学术术语列表
        """
        expanded = {}
        for keyword in keywords:
            academic_terms = self.get_academic_terms(keyword)
            if academic_terms:
                expanded[keyword] = academic_terms
        
        return expanded
    
    def generate_pubmed_query(self, keywords: List[str], operator: str = "AND") -> str:
        """
        生成 PubMed 检索式
        
        Args:
            keywords: 关键词列表
            operator: 连接操作符（AND/OR）
            
        Returns:
            格式化的 PubMed 检索式
        """
        # 扩展关键词
        expanded = self.expand_query(keywords)
        
        # 收集所有学术术语
        all_terms: Set[str] = set()
        remaining_keywords: List[str] = []
        
        for keyword in keywords:
            if keyword in expanded:
                all_terms.update(expanded[keyword])
            else:
                remaining_keywords.append(keyword)
        
        # 添加原始关键词（作为备用）
        all_terms.update(remaining_keywords)
        
        # 如果没有扩展到任何学术术语，使用原始关键词
        if not all_terms:
            all_terms = set(keywords)
        
        # 生成检索式
        terms_list = sorted(list(all_terms))
        
        # 构建检索式：(term1 OR term2 OR ...) AND (term3 OR term4 OR ...)
        # 对于每个原始关键词，将其对应的学术术语用 OR 连接
        # 然后将所有组用 AND 连接
        
        groups = []
        
        # 为每个原始关键词创建一个 OR 组
        for keyword in keywords:
            if keyword in expanded:
                terms = [f'"{term}"' for term in expanded[keyword]]
                if terms:
                    groups.append(f"({' OR '.join(terms)})")
            else:
                # 没有映射的词，直接作为检索词
                groups.append(f'"{keyword}"')
        
        # 如果没有组，使用所有术语创建一个 OR 组
        if not groups:
            terms = [f'"{term}"' for term in terms_list]
            return ' OR '.join(terms)
        
        # 用 AND 连接所有组
        return ' AND '.join(groups)
    
    def generate_multiple_queries(self, keywords: List[str]) -> List[str]:
        """
        生成多种检索式组合
        
        Args:
            keywords: 关键词列表
            
        Returns:
            多个检索式列表
        """
        queries = []
        
        # 1. 使用学术术语的精确检索式
        academic_query = self.generate_pubmed_query(keywords)
        queries.append(academic_query)
        
        # 2. 使用原始关键词的检索式
        if keywords:
            raw_query = ' AND '.join([f'"{kw}"' for kw in keywords])
            if raw_query != academic_query:
                queries.append(raw_query)
        
        # 3. 英文翻译的简单组合（如果有映射）
        expanded = self.expand_query(keywords)
        if expanded:
            all_academic_terms = []
            for kw, terms in expanded.items():
                all_academic_terms.extend(terms)
            
            if all_academic_terms:
                simple_query = ' AND '.join([f'"{term}"' for term in all_academic_terms[:4]])
                if simple_query not in queries:
                    queries.append(simple_query)
        
        # 4. 单个术语的检索（用于扩大召回）
        for keyword in keywords[:3]:
            if keyword in expanded:
                for term in expanded[keyword][:2]:
                    single_query = f'"{term}"'
                    if single_query not in queries:
                        queries.append(single_query)
        
        return queries
    
    def suggest_adjustment(self, keywords: List[str]) -> str:
        """
        生成关键词调整建议
        
        Args:
            keywords: 当前关键词列表
            
        Returns:
            建议文本
        """
        suggestions = []
        
        # 检查是否有可扩展的术语
        expanded = self.expand_query(keywords)
        if expanded:
            suggestions.append(f"尝试使用学术术语：{', '.join([k for k in expanded.keys()])}")
        
        # 添加常用学术词汇
        academic_terms = ["clinical trial", "randomized controlled", "efficacy", "effectiveness", "mechanism"]
        suggestions.append(f"添加学术术语：{', '.join(academic_terms[:3])}")
        
        # 建议使用布尔运算符
        suggestions.append("尝试使用更精确的检索式，如：(niacinamide) AND (hyperpigmentation OR melasma)")
        
        return "; ".join(suggestions)


# 全局术语映射器实例
term_mapper = AcademicTermMapper()


def map_to_academic(keywords: List[str]) -> Dict[str, List[str]]:
    """对外接口：将关键词映射为学术术语"""
    return term_mapper.expand_query(keywords)


def build_pubmed_query(keywords: List[str]) -> str:
    """对外接口：构建 PubMed 检索式"""
    return term_mapper.generate_pubmed_query(keywords)


def generate_queries(keywords: List[str]) -> List[str]:
    """对外接口：生成多种检索式"""
    return term_mapper.generate_multiple_queries(keywords)


def get_adjustment_suggestion(keywords: List[str]) -> str:
    """对外接口：获取关键词调整建议"""
    return term_mapper.suggest_adjustment(keywords)


if __name__ == "__main__":
    # 测试示例
    test_cases = [
        ["美白"],
        ["烟酰胺", "美白"],
        ["维生素C", "预防", "感冒"],
        ["防脱发"],
        ["抗衰老"]
    ]
    
    for keywords in test_cases:
        print(f"\n=== 输入关键词: {keywords} ===")
        
        # 扩展关键词
        expanded = map_to_academic(keywords)
        print(f"学术术语映射: {expanded}")
        
        # 构建检索式
        query = build_pubmed_query(keywords)
        print(f"PubMed 检索式: {query}")
        
        # 生成多种检索式
        queries = generate_queries(keywords)
        print(f"\n生成的检索式列表:")
        for i, q in enumerate(queries, 1):
            print(f"  {i}. {q}")
        
        # 获取建议
        suggestion = get_adjustment_suggestion(keywords)
        print(f"\n调整建议: {suggestion}")