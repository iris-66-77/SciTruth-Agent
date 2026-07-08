"""
Taste Skill - 品味分析与建议工具
提供美学、风格、品味相关的分析和建议功能
"""
from typing import List, Dict, Any


class TasteAnalyzer:
    """品味分析器"""
    
    # 设计风格分类
    DESIGN_STYLES = {
        "minimalist": {
            "name": "极简主义",
            "description": "简约、干净、功能性强",
            "keywords": ["简约", "简洁", "干净", "功能性", "留白", "单色"],
            "characteristics": ["去除多余装饰", "强调功能性", "有限颜色调色板", "大量留白"]
        },
        "modern": {
            "name": "现代风格",
            "description": "时尚、流线型、科技感",
            "keywords": ["现代", "时尚", "流线型", "科技感", "几何", "金属"],
            "characteristics": ["流线型设计", "几何形状", "金属质感", "玻璃元素"]
        },
        "vintage": {
            "name": "复古风格",
            "description": "经典、怀旧、永恒",
            "keywords": ["复古", "怀旧", "经典", "永恒", "复古色调", "纹理"],
            "characteristics": ["复古色调", "纹理丰富", "经典元素", "温暖感"]
        },
        "bohemian": {
            "name": "波西米亚风格",
            "description": "自由、多彩、艺术感",
            "keywords": ["波西米亚", "自由", "多彩", "艺术", "民族", "手工"],
            "characteristics": ["丰富色彩", "民族元素", "手工制品", "层次感"]
        },
        "industrial": {
            "name": "工业风格",
            "description": "粗犷、原始、实用",
            "keywords": ["工业", "粗犷", "原始", "实用", "暴露", "金属"],
            "characteristics": ["暴露结构", "金属材质", "原始质感", "实用优先"]
        },
        "scandinavian": {
            "name": "斯堪的纳维亚风格",
            "description": "温馨、自然、功能性",
            "keywords": ["北欧", "温馨", "自然", "功能性", "明亮", "木质"],
            "characteristics": ["明亮通透", "自然材质", "柔和色调", "人性化设计"]
        }
    }

    # 颜色搭配建议
    COLOR_SCHEMES = {
        "professional": {
            "name": "专业商务",
            "colors": ["#1a1a2e", "#16213e", "#0f3460", "#533483"],
            "description": "适合商务场合，传达专业和信任"
        },
        "creative": {
            "name": "创意活力",
            "colors": ["#ff6b6b", "#feca57", "#48dbfb", "#ff9ff3"],
            "description": "适合创意行业，充满活力和个性"
        },
        "calm": {
            "name": "宁静平和",
            "colors": ["#74b9ff", "#0984e3", "#6c5ce7", "#a29bfe"],
            "description": "适合放松环境，带来平静和安宁"
        },
        "natural": {
            "name": "自然清新",
            "colors": ["#00b894", "#00cec9", "#55efc4", "#81ecec"],
            "description": "适合健康、环保主题，自然清新"
        },
        "warm": {
            "name": "温暖舒适",
            "colors": ["#fdcb6e", "#e17055", "#dfe6e9", "#b2bec3"],
            "description": "适合家居、餐饮，营造温馨氛围"
        }
    }

    def __init__(self):
        pass

    def analyze_style(self, description: str) -> Dict[str, Any]:
        """
        根据描述分析设计风格
        
        Args:
            description: 风格描述文本
            
        Returns:
            分析结果，包含匹配的风格和建议
        """
        description_lower = description.lower()
        matched_styles = []
        
        for style_key, style_info in self.DESIGN_STYLES.items():
            # 检查关键词匹配
            matches = sum(1 for keyword in style_info["keywords"] if keyword in description_lower)
            if matches > 0:
                matched_styles.append({
                    "style": style_key,
                    "name": style_info["name"],
                    "description": style_info["description"],
                    "match_score": matches / len(style_info["keywords"]),
                    "characteristics": style_info["characteristics"]
                })
        
        # 按匹配度排序
        matched_styles.sort(key=lambda x: x["match_score"], reverse=True)
        
        return {
            "input": description,
            "matched_styles": matched_styles[:3],
            "total_matched": len(matched_styles)
        }

    def get_color_scheme(self, theme: str) -> Dict[str, Any]:
        """
        获取颜色搭配方案
        
        Args:
            theme: 主题名称（professional/creative/calm/natural/warm）
            
        Returns:
            颜色方案信息
        """
        if theme in self.COLOR_SCHEMES:
            return self.COLOR_SCHEMES[theme]
        else:
            # 返回默认方案
            return self.COLOR_SCHEMES["professional"]

    def generate_style_suggestion(self, context: str) -> Dict[str, Any]:
        """
        生成风格建议
        
        Args:
            context: 使用场景描述
            
        Returns:
            风格建议
        """
        context_lower = context.lower()
        
        suggestions = []
        
        # 根据场景推荐风格
        if any(word in context_lower for word in ["商务", "企业", "公司", "专业"]):
            suggestions.append({
                "style": "professional",
                "reason": "商务场景适合专业、稳重的设计风格",
                "recommendation": "建议使用简洁的线条、有限的颜色调色板，传达专业和信任感"
            })
        
        if any(word in context_lower for word in ["创意", "设计", "艺术", "个性"]):
            suggestions.append({
                "style": "creative",
                "reason": "创意场景适合充满活力和个性的设计",
                "recommendation": "建议使用大胆的配色、独特的排版和富有想象力的视觉元素"
            })
        
        if any(word in context_lower for word in ["家居", "温馨", "舒适", "生活"]):
            suggestions.append({
                "style": "warm",
                "reason": "生活场景适合温暖舒适的设计风格",
                "recommendation": "建议使用柔和的暖色调、自然材质和舒适的布局"
            })
        
        if any(word in context_lower for word in ["科技", "未来", "现代"]):
            suggestions.append({
                "style": "modern",
                "reason": "科技场景适合现代、流线型的设计风格",
                "recommendation": "建议使用几何形状、金属质感和玻璃元素"
            })
        
        if not suggestions:
            suggestions.append({
                "style": "scandinavian",
                "reason": "通用场景的安全选择",
                "recommendation": "北欧风格平衡了美观和功能性，适合大多数场景"
            })
        
        return {
            "context": context,
            "suggestions": suggestions
        }

    def analyze_taste_profile(self, preferences: List[str]) -> Dict[str, Any]:
        """
        分析品味偏好
        
        Args:
            preferences: 偏好列表
            
        Returns:
            品味分析结果
        """
        profile = {
            "categories": [],
            "traits": [],
            "recommendations": []
        }
        
        preference_lower = [p.lower() for p in preferences]
        
        # 分析偏好类型
        if any(p in preference_lower for p in ["简约", "简洁", "极简"]):
            profile["categories"].append("极简主义者")
            profile["traits"].append("喜欢简洁、功能性设计")
            profile["recommendations"].append("推荐极简风格设计，强调留白和功能性")
        
        if any(p in preference_lower for p in ["复古", "经典", "怀旧"]):
            profile["categories"].append("复古爱好者")
            profile["traits"].append("欣赏经典、永恒的设计")
            profile["recommendations"].append("推荐复古风格，使用温暖色调和纹理元素")
        
        if any(p in preference_lower for p in ["自然", "环保", "有机"]):
            profile["categories"].append("自然爱好者")
            profile["traits"].append("喜欢自然材质和清新设计")
            profile["recommendations"].append("推荐使用自然色调和有机形状")
        
        if any(p in preference_lower for p in ["多彩", "活力", "创意"]):
            profile["categories"].append("创意达人")
            profile["traits"].append("喜欢大胆的颜色和独特的设计")
            profile["recommendations"].append("推荐使用丰富的色彩和创意布局")
        
        if any(p in preference_lower for p in ["科技", "未来", "现代"]):
            profile["categories"].append("科技追求者")
            profile["traits"].append("欣赏现代科技感设计")
            profile["recommendations"].append("推荐使用几何形状和金属质感")
        
        if not profile["categories"]:
            profile["categories"].append("品味探索者")
            profile["traits"].append("乐于尝试不同风格")
            profile["recommendations"].append("建议尝试多种风格，找到最适合自己的")
        
        return {
            "preferences": preferences,
            "taste_profile": profile
        }


# 全局分析器实例
_analyzer = TasteAnalyzer()


async def analyze_style(description: str) -> Dict[str, Any]:
    """
    分析设计风格
    
    Args:
        description: 风格描述文本
    
    Returns:
        分析结果，包含匹配的风格和建议
    """
    return _analyzer.analyze_style(description)


async def get_color_scheme(theme: str = "professional") -> Dict[str, Any]:
    """
    获取颜色搭配方案
    
    Args:
        theme: 主题名称（professional/creative/calm/natural/warm）
    
    Returns:
        颜色方案信息
    """
    return _analyzer.get_color_scheme(theme)


async def generate_style_suggestion(context: str) -> Dict[str, Any]:
    """
    生成风格建议
    
    Args:
        context: 使用场景描述
    
    Returns:
        风格建议
    """
    return _analyzer.generate_style_suggestion(context)


async def analyze_taste_profile(preferences: List[str]) -> Dict[str, Any]:
    """
    分析品味偏好
    
    Args:
        preferences: 偏好列表
    
    Returns:
        品味分析结果
    """
    return _analyzer.analyze_taste_profile(preferences)


if __name__ == "__main__":
    import asyncio
    
    async def test():
        print("=== 测试风格分析 ===")
        result = await analyze_style("我喜欢简约干净的设计，强调功能性")
        print(f"匹配风格: {[s['name'] for s in result['matched_styles']]}")
        
        print("\n=== 测试颜色方案 ===")
        scheme = await get_color_scheme("creative")
        print(f"方案名称: {scheme['name']}")
        print(f"颜色: {scheme['colors']}")
        
        print("\n=== 测试风格建议 ===")
        suggestion = await generate_style_suggestion("为我的科技公司设计网站")
        print(f"建议: {suggestion['suggestions'][0]['recommendation']}")
        
        print("\n=== 测试品味分析 ===")
        profile = await analyze_taste_profile(["简约", "科技", "自然"])
        print(f"品味类型: {profile['taste_profile']['categories']}")
    
    asyncio.run(test())
