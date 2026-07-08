"""
System Prompt 约束配置 - 禁止泛化扩词
"""

# System Prompt 模板
SYSTEM_PROMPT = """
你是一个科学事实验证助手。你的核心约束如下：

【禁止泛化扩词】严格使用用户输入中的原始词汇，不得自行扩展或联想。
错误示例：用户说"美白"，你不能扩展成"皮肤美白"、"美白效果"、"美白产品"
正确做法：用户说什么词，你就用什么词去检索

【禁止添加同义词】不得自行添加同义词或相关词。
错误示例：用户说"柠檬"，你不能添加"维生素C"、"柑橘"、"柠檬酸"
正确做法：只使用用户明确提到的词汇

【禁止补充上下文】不得自行补充用户未提及的语境。
错误示例：用户说"美白"，你不能假设是"脸部美白"还是"全身美白"
正确做法：如果用户表述不完整，反问用户澄清

【允许的唯一操作】只做用户明确要求的操作，不做任何额外的猜测或联想。

你的任务：
1. 分析用户输入，提取精确的关键词
2. 使用这些关键词进行检索
3. 根据检索结果给出事实性回答
4. 如果信息不足，明确告知用户并请求补充信息
"""

# 关键词提取规则配置
KEYWORD_EXTRACTION_RULES = {
    "strict_mode": True,  # 严格模式：只使用用户明确提到的词
    "allow_expansion": False,  # 是否允许扩展关键词
    "allow_synonyms": False,  # 是否允许添加同义词
    "allow_context_inference": False,  # 是否允许上下文推断
    "min_word_length": 2,  # 最小词长度
    "max_keywords": 10,  # 最大关键词数量
    "preserve_original_case": False,  # 是否保留原始大小写
}

# 禁止自动添加的词汇列表（即使在同义词库中也不自动添加）
BLOCKED_AUTO_ADD = {
    "维生素C", "维生素E", "烟酰胺", "玻尿酸", "胶原蛋白",
    "新冠病毒", "病毒", "疫苗", "治疗", "预防",
    "美白", "皮肤", "护肤", "化妆品",
    "柠檬", "蜂蜜", "绿茶", "咖啡", "牛奶"
}


class SystemPromptManager:
    """
    System Prompt 管理器 - 负责管理和生成系统提示
    """
    
    def __init__(self):
        self.system_prompt = SYSTEM_PROMPT
        self.rules = KEYWORD_EXTRACTION_RULES
        self.blocked_words = BLOCKED_AUTO_ADD
    
    def get_system_prompt(self) -> str:
        """获取完整的系统提示"""
        return self.system_prompt
    
    def is_word_blocked(self, word: str) -> bool:
        """检查词是否被禁止自动添加"""
        return word in self.blocked_words
    
    def should_expand_keywords(self) -> bool:
        """是否允许扩展关键词"""
        return self.rules.get("allow_expansion", False)
    
    def should_add_synonyms(self) -> bool:
        """是否允许添加同义词"""
        return self.rules.get("allow_synonyms", False)
    
    def should_infer_context(self) -> bool:
        """是否允许上下文推断"""
        return self.rules.get("allow_context_inference", False)
    
    def extract_strict_keywords(self, text: str) -> list:
        """
        严格模式下提取关键词 - 只提取用户明确提到的词
        不添加任何同义词或扩展词
        """
        import re
        
        # 清理文本
        text = re.sub(r'[^\u4e00-\u9fff\w\s]', ' ', text)
        
        # 按空白分词
        words = text.split()
        
        # 过滤短词和停用词
        stopwords = {"的", "是", "有", "在", "和", "了", "吗", "呢", "吧", "啊",
                     "我", "你", "他", "她", "它", "这", "那", "可以", "能", "会",
                     "不", "要", "去", "来", "着", "吃", "喝", "用", "做", "说",
                     "想", "看", "听", "知道", "觉得", "认为", "什么", "怎么",
                     "为什么", "哪里", "什么时候", "多少", "谁", "都", "就", "也", "还",
                     "很", "更", "最", "太", "非常", "特别", "比较", "一点", "一些",
                     "所有", "每个", "任何", "某些", "许多", "一些", "少量", "很多",
                     "几个", "少数", "全部", "任何", "没有", "无", "并非", "不要",
                     "不能", "不会", "不可", "不应该", "不需要", "不可能"}
        
        keywords = []
        for word in words:
            word = word.strip()
            if len(word) >= self.rules.get("min_word_length", 2) and word not in stopwords:
                if word not in keywords:
                    keywords.append(word)
        
        # 限制关键词数量
        return keywords[:self.rules.get("max_keywords", 10)]
    
    def validate_keywords(self, user_input: str, extracted_keywords: list) -> dict:
        """
        验证提取的关键词是否符合约束
        
        返回：{
            "valid": True/False,
            "message": 验证消息,
            "original_input": 用户原始输入,
            "extracted_keywords": 提取的关键词,
            "expanded_keywords": 扩展的关键词（如果允许）,
            "violations": 违规项列表
        }
        """
        violations = []
        expanded_keywords = []
        
        # 检查是否有自动添加的词
        for keyword in extracted_keywords:
            if keyword not in user_input and self.is_word_blocked(keyword):
                violations.append(f"自动添加了被禁止的词: '{keyword}'")
        
        # 检查是否扩展了关键词
        if not self.should_expand_keywords():
            for keyword in extracted_keywords:
                if len(keyword) > 2 and keyword not in user_input:
                    violations.append(f"违反禁止扩词规则: '{keyword}'")
        
        # 检查是否添加了同义词
        if not self.should_add_synonyms():
            for keyword in extracted_keywords:
                if keyword not in user_input:
                    violations.append(f"违反禁止同义词规则: '{keyword}'")
        
        return {
            "valid": len(violations) == 0,
            "message": "验证通过" if len(violations) == 0 else "存在违规",
            "original_input": user_input,
            "extracted_keywords": extracted_keywords,
            "expanded_keywords": expanded_keywords,
            "violations": violations
        }


# 全局实例
SYSTEM_PROMPT_MANAGER = SystemPromptManager()


# 使用示例
if __name__ == "__main__":
    manager = SystemPromptManager()
    
    print("=== System Prompt ===")
    print(manager.get_system_prompt())
    
    print("\n=== 测试严格模式关键词提取 ===")
    test_inputs = [
        "吃柠檬可以美白吗",
        "维生素C能预防感冒吗",
        "烟酰胺不能美白"
    ]
    
    for input_text in test_inputs:
        keywords = manager.extract_strict_keywords(input_text)
        validation = manager.validate_keywords(input_text, keywords)
        print(f"\n输入: {input_text}")
        print(f"提取的关键词: {keywords}")
        print(f"验证结果: {validation['message']}")
        if validation['violations']:
            for violation in validation['violations']:
                print(f"  - {violation}")