"""
本地谣言库查询工具
"""
import json
from pathlib import Path
from typing import List, Dict, Any, Optional


DATA_FILE = Path(__file__).parent.parent.parent / "data" / "local_myths.json"


def search(query: str, exact_match: bool = False) -> List[Dict[str, Any]]:
    """
    在本地谣言库中搜索
    
    Args:
        query: 搜索关键词
        exact_match: 是否精确匹配
        
    Returns:
        匹配的谣言列表，每条包含 claim, truth, explanation, source
    """
    myths = _load_myths()
    
    if exact_match:
        return [m for m in myths if query.lower() in m.get("claim", "").lower()]
    
    # 宽松匹配：检查查询词是否与 claim 有任何重叠
    query_lower = query.lower()
    
    results = []
    for myth in myths:
        claim = myth.get("claim", "").lower()
        
        # 策略1: 直接包含匹配
        if query_lower in claim or claim in query_lower:
            results.append({**myth, "relevance": 10})
            continue
        
        # 策略2: 关键词重叠匹配
        query_parts = query_lower.replace(" ", "").replace("，", "").replace("。", "")
        claim_parts = claim.replace(" ", "").replace("，", "").replace("。", "")
        
        # 检查是否有任何关键词重叠
        overlap = False
        for part in ["维生素", "预防", "治疗", "新冠", "病毒", "5G", "疫苗", "美白", "柠檬", "烟酰胺"]:
            if part in query_lower and part in claim:
                overlap = True
                break
        
        if overlap:
            results.append({**myth, "relevance": 5})
            continue
        
        # 策略3: 检查每个关键词是否在 claim 中
        query_keywords = [k for k in query_lower.split() if len(k) >= 2]
        for kw in query_keywords:
            if kw in claim:
                results.append({**myth, "relevance": 3})
                break
    
    # 按相关度排序
    results.sort(key=lambda x: x.get("relevance", 0), reverse=True)
    
    # 移除临时的 relevance 字段
    for r in results:
        r.pop("relevance", None)
    
    return results


def get_by_claim(claim: str) -> Optional[Dict[str, Any]]:
    """
    根据完整 claim 获取谣言信息
    
    Args:
        claim: 完整的谣言声明
        
    Returns:
        谣言信息或 None
    """
    myths = _load_myths()
    
    for myth in myths:
        if myth.get("claim", "").lower() == claim.lower():
            return myth
    
    return None


def _load_myths() -> List[Dict[str, Any]]:
    """加载本地谣言数据"""
    if not DATA_FILE.exists():
        return []
    
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    results = search("维生素C预防新冠")
    print(f"搜索 '维生素C预防新冠' 结果: {len(results)}")
    for myth in results:
        print(f"Claim: {myth['claim']}")
        print(f"Truth: {myth['truth']}")
        print(f"Explanation: {myth['explanation']}")
        print("-" * 50)