import jieba.posseg as pseg
import re


class KeywordExtractor:
    """基于jieba词性标注的关键词提取器，支持学术术语映射"""
    
    # 需要保留的词性
    KEEP_POS = {
        'n',      # 名词
        'vn',     # 动名词（如"美白"）
        'v',      # 动词（如"吃"）
        'a',      # 形容词
        'an',     # 名形词
        'j',      # 形容词（旧版词性）
        'nr',     # 人名
        'ns',     # 地名
        'nt',     # 机构名
    }
    
    # 需要删除的词性（语气词、助词）
    REMOVE_POS = {
        'u',      # 助词（的、了、吗）
        'c',      # 连词
        'p',      # 介词
        'e',      # 叹词
        'y',      # 语气词
        'o',      # 拟声词
    }
    
    # 否定词列表（必须保留）
    NEGATION_WORDS = {'不', '没', '没有', '无', '未', '并非', '不能', '不会', '不可'}
    
    # 重要的多词短语（需要合并）
    IMPORTANT_PHRASES = [
        "维生素C", "维生素E", "烟酰胺", "玻尿酸", "胶原蛋白",
        "新冠病毒", "随机对照试验", "meta分析", "系统综述",
        "皮肤美白", "美白", "皮肤护理", "护肤品", "化妆品",
        "预防治疗", "治疗效果", "研究发现", "临床试验"
    ]
    
    # === 学术术语映射（MeSH词）===
    # 将口语词转换为学术关键词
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
    }
    
    # 同义词映射（用于英文检索）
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
    }
    
    # 需要追问的词（单独出现时需要补充信息）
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
    
    # 最小搜索关键词数量
    MIN_KEYWORDS_FOR_SEARCH = 2
    
    def _merge_important_phrases(self, text: str) -> str:
        """合并重要短语，确保不被分词器拆分"""
        marked_text = text
        phrases_sorted = sorted(self.IMPORTANT_PHRASES, key=lambda x: -len(x))
        
        for phrase in phrases_sorted:
            if phrase in marked_text:
                marked_text = marked_text.replace(phrase, f"__PHRASE_{phrase}__")
        
        return marked_text
    
    def _restore_phrases(self, word: str) -> str:
        """恢复被标记的短语"""
        if word.startswith("__PHRASE_") and word.endswith("__"):
            return word[len("__PHRASE_"):-2]
        return word
    
    def extract(self, text: str) -> dict:
        """
        提取关键词和关系（遵循禁止单关键词搜索规则）
        
        规则：
        1. 必须至少保留2个关键词才能触发搜索
        2. 单个关键词（如只有"美白"）时，不进行检索，返回提示要求用户补充信息
        3. 保留词组关系："吃柠檬"不能拆成"吃"和"柠檬"单独搜索，必须保留"吃柠檬"作为一个整体候选
        
        输入："吃柠檬可以美白吗"
        输出：
        {
            "phrases": ["吃柠檬", "美白"],  # 保留的短语
            "keywords": ["吃", "柠檬", "美白"],  # 拆分后的关键词（用于检索）
            "can_search": True,  # 是否满足搜索条件（至少2个关键词或1个短语）
            "need_clarification": False,  # 是否需要用户补充信息
            "clarification_question": ""  # 如果需要，向用户问什么
            "academic_terms": {...},  # 学术术语映射
            "pubmed_query": "(citrus OR lemon) AND (melasma OR hyperpigmentation)"  # PubMed查询式
        }
        """
        # 清理文本：去除特殊符号，保留中文、英文、数字
        text = re.sub(r'[^\u4e00-\u9fff\w\s]', '', text)
        
        # 合并重要短语
        marked_text = self._merge_important_phrases(text)
        
        # 词性标注
        words = pseg.lcut(marked_text)
        
        # 提取名词和动词
        nouns = []
        verbs = []
        
        for word, pos in words:
            word = self._restore_phrases(word)
            
            # 跳过否定词（不加入关键词，但记录）
            if word in self.NEGATION_WORDS:
                continue
            
            if pos in self.KEEP_POS:
                if pos == 'n' or pos == 'vn':
                    nouns.append(word)
                elif pos == 'v':
                    verbs.append(word)
                elif pos in ['a', 'an', 'j']:
                    # 形容词如果是重要短语，归为名词（如"美白"）
                    if word in self.IMPORTANT_PHRASES:
                        nouns.append(word)
                    else:
                        # 普通形容词也加入名词列表（用于搜索）
                        nouns.append(word)
        
        # 添加重要短语到名词列表（确保不遗漏）
        for phrase in self.IMPORTANT_PHRASES:
            if phrase in text and phrase not in nouns:
                nouns.append(phrase)
        
        # 构建短语（动词+名词组合）
        phrases = []
        
        # 添加动词+名词组合短语
        for verb in verbs:
            for noun in nouns:
                phrase = f"{verb}{noun}"
                if phrase in text or (verb + noun) in text:
                    phrases.append(phrase)
        
        # 添加名词+名词组合短语（如"柠檬美白"）
        for i in range(len(nouns)):
            for j in range(i + 1, len(nouns)):
                phrase = f"{nouns[i]}{nouns[j]}"
                if phrase in text or (nouns[i] + nouns[j]) in text:
                    phrases.append(phrase)
        
        # 添加重要短语
        for phrase in self.IMPORTANT_PHRASES:
            if phrase in text and phrase not in phrases:
                phrases.append(phrase)
        
        phrases = self._unique_preserve_order(phrases)
        
        # 构建关键词列表（动词+名词）
        keywords = verbs + nouns
        
        # 判断是否可以搜索
        can_search = len(keywords) >= self.MIN_KEYWORDS_FOR_SEARCH or len(phrases) >= 2
        
        # 判断是否需要澄清
        need_clarification = False
        clarification_question = ""
        
        if not can_search and keywords:
            single_word = keywords[0]
            # 如果单关键词有学术术语映射，可以直接搜索
            if single_word in self.ACADEMIC_MAPPING:
                # 允许搜索，但不强制澄清
                need_clarification = False
            elif single_word in self.NEED_CLARIFICATION_WORDS:
                need_clarification = True
                clarification_question = self.NEED_CLARIFICATION_WORDS[single_word]
            else:
                # 对于没有映射的单关键词，仍然询问用户
                need_clarification = True
                clarification_question = f"请问您想了解'{single_word}'的什么方面？请提供更多信息。"
        
        # 生成英文查询
        english_parts = []
        for kw in keywords:
            if kw in self.SYNONYMS:
                english_parts.extend(self.SYNONYMS[kw])
        english_query = " ".join(english_parts)
        
        # === 生成学术术语映射和PubMed查询式 ===
        academic_terms = self._map_to_academic(keywords)
        pubmed_query = self._build_pubmed_query(keywords)
        
        return {
            "phrases": phrases,
            "keywords": keywords,
            "verbs": verbs,
            "nouns": nouns,
            "can_search": can_search,
            "need_clarification": need_clarification,
            "clarification_question": clarification_question,
            "chinese_query": " ".join(keywords),
            "english_query": english_query,
            "academic_terms": academic_terms,
            "pubmed_query": pubmed_query,
            "original": text
        }
    
    def _map_to_academic(self, keywords: list) -> dict:
        """将关键词映射为学术术语"""
        mapping = {}
        for kw in keywords:
            if kw in self.ACADEMIC_MAPPING:
                mapping[kw] = self.ACADEMIC_MAPPING[kw]
        return mapping
    
    # ── 通用中文→英文术语翻译表（覆盖多领域）──
    GENERIC_ENGLISH_MAP = {
        # 动物
        "鲸鱼": "whale", "海豚": "dolphin", "鱼": "fish", "鸟": "bird",
        "猫": "cat", "狗": "dog", "大象": "elephant", "老虎": "tiger",
        "狮子": "lion", "熊": "bear", "蛇": "snake", "兔子": "rabbit",
        "动物": "animal", "人类": "human", "哺乳动物": "mammal",
        # 声学/物理
        "声音": "sound", "叫声": "vocalization", "听觉": "hearing",
        "频率": "frequency", "声波": "sound wave", "噪声": "noise",
        "分贝": "decibel", "音量": "volume", "振动": "vibration",
        "传播": "transmission propagation", "速度": "speed velocity",
        "物理学": "physics", "声学": "acoustics",
        # 地理/环境
        "陆地": "land terrestrial", "海洋": "ocean sea marine",
        "水": "water", "空气": "air atmosphere", "地面": "ground surface",
        "环境": "environment", "气候": "climate", "温度": "temperature",
        "天气": "weather", "自然": "nature natural",
        # 生物/医学
        "细胞": "cell", "基因": "gene genetic", "DNA": "DNA",
        "蛋白质": "protein", "细菌": "bacteria", "病毒": "virus",
        "免疫": "immune immunity", "疾病": "disease illness disorder",
        "健康": "health", "医学": "medical medicine", "科学": "science",
        "研究": "research study", "实验": "experiment experimental",
        "证据": "evidence", "结论": "conclusion finding result",
        # 常见动作/属性
        "能否": "can whether", "是否": "whether", "如何": "how",
        "为什么": "why", "什么": "what", "多大": "how much how many",
        "影响": "affect effect impact", "导致": "cause lead to induce",
        "增加": "increase enhance boost", "减少": "decrease reduce lower",
        "有效": "effective efficacy", "无效": "ineffective no effect",
        "危险": "dangerous harmful risk toxic", "安全": "safe safety",
        # 食物/营养（原有映射的补充）
        "糖": "sugar", "盐": "salt sodium", "脂肪": "fat lipid",
        "蛋白质": "protein amino acid", "碳水化合物": "carbohydrate carb",
        "咖啡": "coffee caffeine", "酒精": "alcohol ethanol",
        # 科技
        "5G": "5g fifth generation mobile", "WiFi": "wifi wireless",
        "网络": "network internet", "手机": "mobile phone smartphone",
        "辐射": "radiation electromagnetic", "信号": "signal",
        "人工智能": "AI artificial intelligence machine learning",
        "芯片": "chip semiconductor processor",
        "电池": "battery lithium-ion",
        "纳米": "nano nanotechnology nanoparticle",
        "转基因": "GMO genetically modified organism transgenic",
        "疫苗": "vaccine vaccination immunization",
        "新冠疫苗": "COVID-19 vaccine SARS-CoV-2 vaccine coronavirus vaccine",
        "核能": "nuclear energy nuclear power",
        "太阳能": "solar energy photovoltaic",
        "电动汽车": "electric vehicle EV",
        "记忆力": "memory cognitive function cognition brain",
        "智商": "IQ intelligence quotient cognitive ability",
        "睡眠": "sleep circadian rhythm insomnia",
        "减肥": "weight loss obesity diet exercise",
        "运动": "exercise physical activity fitness",
        "吸烟": "smoking tobacco cigarette",
        "喝酒": "alcohol drinking ethanol beverage",
    }

    def _build_pubmed_query(self, keywords: list) -> str:
        """
        构建PubMed查询式：强制使用 AND 连接不同概念组
        
        输入：keywords = ["吃", "柠檬", "美白"]
        输出：(lemon OR citrus OR "vitamin c" OR ascorbic acid) AND (melasma OR hyperpigmentation OR "skin lightening")
        
        规则：
        1. 如果用户提到了"柠檬"，必须使用柠檬相关术语
        2. 如果用户提到了"美白"，必须使用美白相关术语
        3. 强制使用 AND 连接不同概念组
        """
        # 定义概念组映射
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
        }
        
        # 食物/成分类关键词
        food_keywords = {'柠檬', '蜂蜜', '茶', '维生素C', '维生素E', '烟酰胺', '玻尿酸', '胶原蛋白', '视黄醇', '神经酰胺'}
        # 功效/问题类关键词
        effect_keywords = {'美白', '皮肤', '抗衰老', '抗皱', '保湿', '防晒', '预防', '治疗'}
        
        # 收集每个概念组的术语（动作词不作为主要检索词）
        food_terms = []
        effect_terms = []
        
        for kw in keywords:
            # 检查是否在概念组中
            if kw in concept_groups:
                terms = concept_groups[kw]
                if kw in food_keywords:
                    food_terms.extend(terms)
                elif kw in effect_keywords:
                    effect_terms.extend(terms)
            # 动作词（吃/喝/涂）不作为主要检索词，不加入查询式
        
        # 确保去重并限制数量
        food_terms = list(set(food_terms))[:6]
        effect_terms = list(set(effect_terms))[:8]
        
        # 构建查询式（不使用引号，允许更广泛的匹配）
        parts = []
        
        if food_terms:
            food_part = " OR ".join(f'"{term}"' if ' ' in term else term for term in food_terms)
            parts.append(f"({food_part})")
        
        if effect_terms:
            effect_part = " OR ".join(f'"{term}"' if ' ' in term else term for term in effect_terms)
            parts.append(f"({effect_part})")
        
        # 如果没有找到映射，使用通用翻译表 + 原始关键词
        if not parts:
            # 尝试通用翻译
            translated = []
            for kw in keywords:
                if kw in self.GENERIC_ENGLISH_MAP:
                    translated.append(self.GENERIC_ENGLISH_MAP[kw])
                # 跳过纯功能词（能否、是否、的、在等）
            if translated:
                return " AND ".join(f"({t})" for t in translated[:5])
            # 最后回退：用原始查询（可能是英文或拼音）
            return " ".join(keywords)

        # 强制使用 AND 连接
        return " AND ".join(parts)
    
    def _unique_preserve_order(self, items: list) -> list:
        """去重并保持原有顺序"""
        seen = set()
        result = []
        for item in items:
            if item not in seen:
                seen.add(item)
                result.append(item)
        return result
    
    def needs_more_info(self, extracted: dict) -> bool:
        """判断是否需要向用户提问获取更多信息"""
        return extracted.get("need_clarification", False)
    
    def is_relevant(self, title: str, content: str, extracted: dict) -> bool:
        """判断搜索结果是否与用户查询相关"""
        combined = f"{title} {content}".lower()
        
        if len(combined) < 50:
            return True
        
        keywords = extracted.get("keywords", [])
        if not keywords:
            return False
        
        keyword_matched = any(kw.lower() in combined for kw in keywords)
        if not keyword_matched:
            return False
        
        return True
    
    def calculate_relevance(self, title: str, abstract: str, keywords: list) -> float:
        """计算相关性评分（0-1）"""
        title = title.lower() if title else ""
        abstract = abstract.lower() if abstract else ""
        
        # 获取学术术语
        all_terms = set()
        for kw in keywords:
            if kw in self.ACADEMIC_MAPPING:
                all_terms.update([t.lower() for t in self.ACADEMIC_MAPPING[kw]])
            all_terms.add(kw.lower())
        
        # 计算匹配分数
        score = 0.0
        total_terms = len(all_terms)
        
        if total_terms == 0:
            return 0.0
        
        for term in all_terms:
            # 标题匹配权重更高
            if term in title:
                score += 0.8
            # 摘要匹配权重较低
            if term in abstract:
                score += 0.2
        
        # 归一化分数
        max_score = total_terms * 1.0
        relevance = score / max_score if max_score > 0 else 0.0
        
        return relevance


class IntentClassifier:
    """意图分类器 - 识别用户的核心意图，用于提高检索相关性"""
    
    INTENT_MAP = {
        "美白": ["美白", "变白", "皮肤白", "whitening", "melasma", "色素沉着", "淡斑", "祛斑"],
        "预防感冒": ["预防感冒", "防感冒", "感冒", "cold", "influenza", "流感"],
        "预防新冠": ["预防新冠", "防新冠", "covid", "coronavirus", "新冠病毒", "SARS-CoV-2"],
        "抗衰老": ["抗衰老", "抗氧化", "anti-aging", "aging", "延缓衰老"],
        "抗皱": ["抗皱", "皱纹", "wrinkles", "rhytides"],
        "保湿": ["保湿", "补水", "moisturizing", "hydration"],
        "防晒": ["防晒", "紫外线", "sun protection", "UV protection"],
        "治疗疾病": ["治疗", "治愈", "therapy", "treatment", "治愈疾病"],
        "增强免疫力": ["增强免疫力", "免疫力", "immune", "抵抗力"],
        "减肥": ["减肥", "瘦身", "weight loss", "减脂"],
        "脱发": ["脱发", "掉发", "hair loss", "防脱发"],
    }
    
    def classify(self, query: str) -> str:
        """
        识别用户的核心意图
        
        输入: "吃维生素C可以美白吗"
        输出: "美白"
        
        输入: "维生素C能预防感冒吗"
        输出: "预防感冒"
        """
        if not query:
            return "general"
        
        query_lower = query.lower()
        
        for intent, keywords in self.INTENT_MAP.items():
            for kw in keywords:
                if kw.lower() in query_lower:
                    return intent
        
        return "general"
    
    def get_intent_keywords(self, intent: str) -> list:
        """获取指定意图的关键词列表"""
        return self.INTENT_MAP.get(intent, [])
    
    def is_intent_conflict(self, query_intent: str, document_topics: list) -> bool:
        """
        判断文档主题是否与用户意图冲突
        
        例如: 用户意图是"美白"，但文档主题是"预防新冠" → 返回 True（冲突）
        用户意图是"美白"，文档主题包含"美白" → 返回 False（不冲突）
        """
        if query_intent == "general":
            return False
        
        # 获取用户意图的关键词
        intent_keywords = self.get_intent_keywords(query_intent)
        
        # 检查文档主题是否与意图关键词重叠
        for topic in document_topics:
            topic_lower = topic.lower()
            for kw in intent_keywords:
                if kw.lower() in topic_lower:
                    return False  # 找到匹配，不冲突
        
        # 检查是否有明确的冲突意图
        conflict_map = {
            "美白": ["预防新冠", "预防感冒", "治疗疾病"],
            "预防新冠": ["美白", "抗衰老", "抗皱"],
            "预防感冒": ["美白", "抗衰老", "减肥"],
            "抗衰老": ["预防新冠", "预防感冒"],
        }
        
        for conflict_intent in conflict_map.get(query_intent, []):
            conflict_keywords = self.get_intent_keywords(conflict_intent)
            for topic in document_topics:
                topic_lower = topic.lower()
                for kw in conflict_keywords:
                    if kw.lower() in topic_lower:
                        return True  # 发现冲突
        
        return False


# 使用示例
if __name__ == "__main__":
    extractor = KeywordExtractor()
    classifier = IntentClassifier()
    
    test_cases = [
        "美白",
        "吃柠檬可以美白吗",
        "柠檬美白",
        "维生素C",
        "吃维生素C可以美白吗",
        "维生素C能预防新冠吗",
        "维生素C能预防感冒吗",
        "烟酰胺可以美白吗",
        "防晒霜能抗衰老吗"
    ]
    
    for query in test_cases:
        print(f"\n=== 输入: {query} ===")
        result = extractor.extract(query)
        print(f"短语: {result['phrases']}")
        print(f"关键词: {result['keywords']}")
        print(f"可以搜索: {result['can_search']}")
        print(f"需要澄清: {result['need_clarification']}")
        print(f"学术术语映射: {result['academic_terms']}")
        print(f"PubMed查询式: {result['pubmed_query']}")
        
        # 意图识别
        intent = classifier.classify(query)
        print(f"识别意图: {intent}")
        
        if result['clarification_question']:
            print(f"追问: {result['clarification_question']}")
