"""
sci_truth.tools.builtin.keyword_extract — 关键词提取工具（加速版）
=============================================================
使用 jieba 分词 + 词性标注 + 学术术语映射，无需 LLM 调用。
纯本地计算，毫秒级响应。

从中文口语化输入中提取学术关键词和 PubMed 查询式。
"""
from typing import Any, Dict, List
import logging
import re

from ..base import BaseTool

logger = logging.getLogger("sci_truth.tool.keyword")


# ── jieba 延迟导入（避免启动时加载延迟） ──
def _import_jieba():
    import jieba.posseg as pseg
    return pseg


class KeywordExtractTool(BaseTool):
    """学术关键词提取与 PubMed 查询式生成（jieba 加速版）

    性能特点：
    - 纯本地计算，无网络/LLM调用
    - jieba 分词 + 词性标注：~5ms
    - 内置学术术语映射表（MeSH / 通用英文）
    - 自动构建 PubMed Boolean 查询式
    """

    name: str = "keyword_extract"
    description: str = (
        "从中文自然语言的健康/科学说法中提取学术关键词，"
        "并生成适用于 PubMed 检索的结构化查询式。"
        "\n\n参数: claim (str) — 待分析的中文说法文本"
    )

    # ── 需要保留的词性 ──
    KEEP_POS = {
        'n', 'nr', 'ns', 'nt', 'nz',   # 名词/人名/地名/机构名/专有名词
        'vn', 'v',                       # 动名词/动词
        'a', 'an', 'j',                  # 形容词
        'b',                             # 区别词
    }

    # ── 否定词列表（保留用于语义判断）──
    NEGATION_WORDS = {'不', '没', '没有', '无', '未', '并非', '不能', '不会', '不可'}

    # ── 重要多词短语（合并不被拆分）──
    IMPORTANT_PHRASES = [
        "维生素C", "维生素E", "烟酰胺", "玻尿酸", "胶原蛋白",
        "新冠病毒", "随机对照试验", "meta分析", "系统综述",
        "皮肤美白", "美白", "皮肤护理", "护肤品", "化妆品",
        "预防治疗", "治疗效果", "研究发现", "临床试验",
        "5G信号", "WiFi辐射", "转基因食品", "人工智能",
    ]

    # ── 学术术语映射（MeSH词）──
    ACADEMIC_MAPPING = {
        # 食物/营养
        "柠檬": ["citrus", "citrus limon", "citrus fruit", "vitamin C", "ascorbic acid", "lemon"],
        "蜂蜜": ["honey", "honeybee", "bee products"],
        "茶": ["tea", "camellia sinensis", "green tea", "black tea"],
        # 皮肤相关
        "美白": ["melasma", "hyperpigmentation", "skin lightening", "skin whitening",
                 "depigmentation", "pigmentary disorders", "melanin"],
        "皮肤": ["skin", "cutaneous", "dermatology", "epidermis"],
        "抗衰老": ["aging", "anti-aging", "senescence", "wrinkles", "aging skin"],
        "抗皱": ["wrinkles", "anti-wrinkle", "rhytides"],
        "保湿": ["moisturizing", "hydration", "skin hydration"],
        "防晒": ["sun protection", "UV protection", "sunscreen"],
        # 成分
        "维生素C": ["vitamin C", "ascorbic acid", "L-ascorbic acid"],
        "维生素E": ["vitamin E", "tocopherol", "alpha-tocopherol"],
        "烟酰胺": ["niacinamide", "vitamin B3", "nicotinamide"],
        "玻尿酸": ["hyaluronic acid", "hyaluronan"],
        "胶原蛋白": ["collagen", "collagen peptides"],
        "视黄醇": ["retinol", "vitamin A", "retinoid"],
        "神经酰胺": ["ceramide", "skin barrier"],
        # 疾病
        "新冠": ["COVID-19", "coronavirus", "SARS-CoV-2"],
        "感冒": ["common cold", "influenza", "viral rhinitis"],
        "癌症": ["cancer", "neoplasm", "tumor"],
        "糖尿病": ["diabetes", "diabetes mellitus", "type 2 diabetes"],
        "高血压": ["hypertension", "high blood pressure"],
        # 动作/功效
        "预防": ["prevention", "prevent", "prophylaxis", "protective effect"],
        "治疗": ["treatment", "therapy", "therapeutic", "intervention"],
        "吃": ["oral", "ingestion", "intake", "dietary", "consumption"],
        "涂": ["topical", "apply", "dermal application", "cream", "lotion"],
        "喝": ["drink", "beverage", "consume"],
        # 科技/物理
        "鲸鱼": ["whale", "cetacean", "marine mammal"],
        "声音": ["sound", "vocalization", "acoustic signal"],
        "频率": ["frequency", "acoustic frequency"],
        "陆地": ["land", "terrestrial"],
        "辐射": ["radiation", "electromagnetic radiation"],
        "信号": ["signal", "wave transmission"],
        "疫苗": ["vaccine", "vaccination", "immunization"],
        "记忆力": ["memory", "cognitive function", "cognition"],
        "智商": ["intelligence quotient", "IQ", "cognitive ability"],
    }

    # ── 同义词映射（英文检索扩展）──
    SYNONYMS = {
        "柠檬": ["lemon", "citrus", "citrus limon"],
        "美白": ["skin whitening", "skin lightening", "whitening", "melanin reduction"],
        "皮肤美白": ["skin whitening", "skin lightening"],
        "吃": ["oral", "ingestion", "intake", "dietary"],
        "喝": ["drink", "beverage", "consume"],
        "涂": ["topical", "apply", "cream", "lotion"],
        "预防": ["prevention", "prevent", "prophylaxis"],
        "治疗": ["treatment", "therapy", "therapeutic"],
        "维生素C": ["vitamin C", "ascorbic acid"],
        "维生素E": ["vitamin E", "tocopherol"],
        "烟酰胺": ["niacinamide", "vitamin B3"],
        "皮肤": ["skin", "cutaneous"],
        "蜂蜜": ["honey"],
        "新冠": ["COVID-19", "coronavirus"],
        "病毒": ["virus", "viral"],
        "鲸鱼": ["whale", "cetacean"],
        "声音": ["sound", "vocalization"],
    }

    # ── 通用翻译表（覆盖更多领域）──
    GENERIC_ENGLISH_MAP = {
        "鲸鱼": "whale cetacean marine mammal",
        "海豚": "dolphin", "鱼": "fish", "鸟": "bird",
        "猫": "cat", "狗": "dog", "大象": "elephant", "老虎": "tiger",
        "声音": "sound vocalization acoustic", "听觉": "hearing auditory",
        "频率": "frequency", "声波": "sound wave", "噪声": "noise",
        "分贝": "decibel", "振动": "vibration",
        "陆地": "land terrestrial", "海洋": "ocean sea marine",
        "水": "water", "空气": "air atmosphere",
        "环境": "environment", "气候": "climate", "温度": "temperature",
        "细胞": "cell", "基因": "gene genetic DNA", "蛋白质": "protein",
        "细菌": "bacteria", "病毒": "virus viral", "免疫": "immune immunity",
        "疾病": "disease disorder illness", "健康": "health", "医学": "medical medicine",
        "研究": "research study", "实验": "experiment experimental",
        "证据": "evidence finding", "结论": "conclusion result",
        "影响": "affect effect impact", "导致": "cause lead to induce",
        "增加": "increase enhance boost", "减少": "decrease reduce lower",
        "有效": "effective efficacy", "无效": "ineffective no effect",
        "危险": "dangerous harmful risk toxic", "安全": "safe safety",
        "糖": "sugar", "盐": "salt sodium", "脂肪": "fat lipid",
        "咖啡": "coffee caffeine", "酒精": "alcohol ethanol",
        "网络": "network internet", "手机": "mobile phone smartphone",
        "芯片": "chip semiconductor processor", "电池": "battery lithium-ion",
        "纳米": "nano nanotechnology nanoparticle",
        "转基因": "GMO genetically modified organism transgenic",
        "新冠疫苗": "COVID-19 vaccine SARS-CoV-2 vaccine coronavirus vaccine",
        "核能": "nuclear energy nuclear power", "太阳能": "solar energy photovoltaic",
        "电动汽车": "electric vehicle EV",
        "记忆力": "memory cognitive function cognition brain",
        "智商": "IQ intelligence quotient cognitive ability",
        "睡眠": "sleep circadian rhythm insomnia",
        "减肥": "weight loss obesity diet exercise",
        "运动": "exercise physical activity fitness",
        "吸烟": "smoking tobacco cigarette", "喝酒": "alcohol drinking ethanol beverage",
        "5G": "5g fifth generation mobile", "WiFi": "wifi wireless",
        "辐射": "radiation electromagnetic radiation EMF",
    }

    # ── 需要追问的词 ──
    NEED_CLARIFICATION_WORDS = {
        "美白": "请问您想了解哪种物质/食物的美白效果？例如：维生素C、柠檬、烟酰胺等",
        "维生素C": "请问您想了解维生素C的什么功效？例如：美白、抗衰老、增强免疫力等",
        "维生素E": "请问您想了解维生素E的什么功效？例如：美白、抗衰老、抗氧化等",
        "烟酰胺": "请问您想了解烟酰胺的什么功效？例如：美白、控油、修复等",
        "玻尿酸": "请问您想了解玻尿酸的什么功效？例如：保湿、抗皱、填充等",
        "胶原蛋白": "请问您想了解胶原蛋白的什么功效？例如：抗衰老、美容、增强体质等",
        "预防": "请问您想了解预防什么疾病？例如：感冒、新冠、癌症等",
        "治疗": "请问您想了解治疗什么疾病？例如：感冒、癌症、皮肤病等",
        "新冠": "请问您想了解新冠的什么方面？例如：预防、治疗、症状等",
        "病毒": "请问您想了解哪种病毒？例如：新冠病毒、流感病毒等",
        "皮肤": "请问您想了解皮肤的什么问题？例如：美白、抗皱、保湿等",
    }

    MIN_KEYWORDS_FOR_SEARCH = 1  # 放宽：有1个关键词就可以搜索

    async def execute(self, **kwargs) -> Dict[str, Any]:
        """提取关键词（纯本地 jieba 计算，无 LLM 调用）"""
        text = kwargs.get("claim", "") or kwargs.get("query", "") or kwargs.get("text", "")
        if not text:
            return {
                "keywords": [], "keyword_count": 0, "pubmed_query": "",
                "needs_clarification": True, "error": "未提供输入文本",
            }

        try:
            result = self._extract(text)
            return {
                "claim": text,
                "keywords": result["keywords"],
                "keyword_count": len(result["keywords"]),
                "pubmed_query": result["pubmed_query"],
                "english_query": result["english_query"],
                "phrases": result["phrases"],
                "term_mapping": result["academic_terms"],
                "can_search": result["can_search"],
                "needs_clarification": result["need_clarification"],
                "count": len(result["keywords"]),
            }
        except Exception as e:
            logger.error("关键词提取失败: %s", e)
            return {
                "claim": text,
                "keywords": [],
                "keyword_count": 0,
                "pubmed_query": "",
                "term_mapping": {},
                "needs_clarification": True,
                "error": str(e),
                "count": 0,
            }

    # ── 核心：jieba 分词 + 术语映射 ──

    def _extract(self, text: str) -> dict:
        """纯本地提取，~5ms"""
        # 清理文本
        text_clean = re.sub(r'[^\u4e00-\u9fff\w\s]', '', text)

        # 合并重要短语（防止被拆分）
        marked_text = self._merge_phrases(text_clean)

        # jieba 词性标注
        pseg = _import_jieba()
        words = pseg.lcut(marked_text)

        # 按词性分类收集
        nouns, verbs = [], []
        for word, pos in words:
            word = self._restore_phrase(word)
            if word in self.NEGATION_WORDS or len(word) == 1:
                continue
            if pos in self.KEEP_POS:
                if pos in ('n', 'nr', 'ns', 'nt', 'nz', 'vn'):
                    nouns.append(word)
                elif pos == 'v':
                    verbs.append(word)
                else:
                    nouns.append(word)

        # 补充重要短语
        for phrase in self.IMPORTANT_PHRASES:
            if phrase in text and phrase not in nouns:
                nouns.append(phrase)

        # 构建短语（动词+名词组合）
        phrases = self._build_phrases(text, verbs, nouns)
        for phrase in self.IMPORTANT_PHRASES:
            if phrase in text and phrase not in phrases:
                phrases.append(phrase)

        keywords = verbs + nouns

        # 判断是否可搜索 & 是否需要澄清
        can_search = len(keywords) >= self.MIN_KEYWORDS_FOR_SEARCH or len(phrases) >= 1
        need_clarification, clarification_q = self._check_clarification(keywords, can_search)

        # 英文查询 & PubMed查询式
        english_query = self._build_english_query(keywords)
        academic_terms = {kw: self.ACADEMIC_MAPPING[kw] for kw in keywords if kw in self.ACADEMIC_MAPPING}
        pubmed_query = self._build_pubmed_query(keywords)

        return {
            "phrases": phrases,
            "keywords": keywords,
            "verbs": verbs,
            "nouns": nouns,
            "can_search": can_search,
            "need_clarification": need_clarification,
            "clarification_question": clarification_q,
            "chinese_query": " ".join(keywords),
            "english_query": english_query,
            "academic_terms": academic_terms,
            "pubmed_query": pubmed_query,
            "original": text,
        }

    # ── 辅助方法 ──

    def _merge_phrases(self, text: str) -> str:
        """标记重要短语防止拆分"""
        marked = text
        for phrase in sorted(self.IMPORTANT_PHRASES, key=lambda x: -len(x)):
            if phrase in marked:
                marked = marked.replace(phrase, f"__PHRASE_{phrase}__")
        return marked

    @staticmethod
    def _restore_phrase(word: str) -> str:
        if word.startswith("__PHRASE_") and word.endswith("__"):
            return word[len("__PHRASE_"):-2]
        return word

    def _build_phrases(self, text: str, verbs: list, nouns: list) -> list:
        """构建动宾/名词短语"""
        phrases = []
        for v in verbs:
            for n in nouns:
                p = f"{v}{n}"
                if p in text or (v + n) in text:
                    phrases.append(p)
        for i in range(len(nouns)):
            for j in range(i + 1, len(nouns)):
                p = f"{nouns[i]}{nouns[j]}"
                if p in text or (nouns[i] + nouns[j]) in text:
                    phrases.append(p)
        seen = set()
        return [p for p in phrases if not (p in seen or seen.add(p))]

    def _check_clarification(self, keywords: list, can_search: bool) -> tuple:
        if can_search:
            return False, ""
        if keywords and keywords[0] in self.ACADEMIC_MAPPING:
            return False, ""  # 有学术映射的单关键词可以直接搜索
        if keywords and keywords[0] in self.NEED_CLARIFICATION_WORDS:
            return True, self.NEED_CLARIFICATION_WORDS[keywords[0]]
        if keywords:
            return True, f"请问您想了解'{keywords[0]}'的什么方面？请提供更多信息。"
        return False, ""

    def _build_english_query(self, keywords: list) -> str:
        parts = []
        for kw in keywords:
            if kw in self.SYNONYMS:
                parts.extend(self.SYNONYMS[kw])
            elif kw in self.GENERIC_ENGLISH_MAP:
                parts.append(self.GENERIC_ENGLISH_MAP[kw])
        return " ".join(parts)

    def _build_pubmed_query(self, keywords: list) -> str:
        """构建 PubMed Boolean 查询式（AND 连接不同概念组）"""
        concept_groups = {
            "柠檬": ["lemon", "citrus", "citrus limon", "vitamin c", "ascorbic acid"],
            "蜂蜜": ["honey", "honeybee", "bee products"],
            "茶": ["tea", "camellia sinensis", "green tea", "black tea"],
            "维生素C": ["vitamin c", "ascorbic acid", "L-ascorbic acid"],
            "维生素E": ["vitamin e", "tocopherol", "alpha-tocopherol"],
            "烟酰胺": ["niacinamide", "vitamin b3", "nicotinamide"],
            "玻尿酸": ["hyaluronic acid", "hyaluronan"],
            "胶原蛋白": ["collagen", "collagen peptides"],
            "美白": ["melasma", "hyperpigmentation", "skin lightening", "skin whitening", "depigmentation"],
            "皮肤": ["skin", "cutaneous", "dermatology"],
            "抗衰老": ["aging", "anti-aging", "senescence", "aging skin"],
            "抗皱": ["wrinkles", "anti-wrinkle", "rhytides"],
            "保湿": ["moisturizing", "hydration", "skin hydration"],
            "防晒": ["sun protection", "uv protection", "sunscreen"],
            "预防": ["prevention", "prevent", "prophylaxis"],
            "治疗": ["treatment", "therapy", "therapeutic"],
            "鲸鱼": ["whale", "cetacean"],
            "声音": ["sound", "vocalization", "acoustic signal"],
            "陆地": ["land", "terrestrial"],
            "频率": ["frequency", "acoustic frequency"],
            "辐射": ["radiation", "electromagnetic radiation"],
            "新冠疫苗": ["COVID-19 vaccine", "coronavirus vaccine", "SARS-CoV-2 vaccine"],
            "记忆力": ["memory", "cognitive function", "cognition"],
            "智商": ["intelligence quotient", "IQ", "cognitive ability"],
        }

        food_kw = {'柠檬', '蜂蜜', '茶', '维生素C', '维生素E', '烟酰胺', '玻尿酸', '胶原蛋白'}
        effect_kw = {'美白', '皮肤', '抗衰老', '抗皱', '保湿', '防晒', '预防', '治疗'}

        food_terms, effect_terms = [], []
        for kw in keywords:
            if kw in concept_groups:
                terms = concept_groups[kw]
                if kw in food_kw:
                    food_terms.extend(terms)
                elif kw in effect_kw:
                    effect_terms.extend(terms)

        food_terms = list(set(food_terms))[:6]
        effect_terms = list(set(effect_terms))[:8]

        parts = []
        if food_terms:
            fp = " OR ".join(f'"{t}"' if " " in t else t for t in food_terms)
            parts.append(f"({fp})")
        if effect_terms:
            ep = " OR ".join(f'"{t}"' if " " in t else t for t in effect_terms)
            parts.append(f"({ep})")

        if not parts:
            translated = [self.GENERIC_ENGLISH_MAP[kw] for kw in keywords if kw in self.GENERIC_ENGLISH_MAP]
            if translated:
                return " AND ".join(f"({t})" for t in translated[:5])
            return " ".join(keywords)

        return " AND ".join(parts)
