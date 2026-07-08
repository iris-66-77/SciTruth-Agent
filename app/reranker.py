"""
Rerank 模块 - 使用 BAAI/bge-reranker-v2-m3 对检索结果重排序
"""
import os
import sys
from typing import List, Dict, Any, Optional

# 尝试导入 sentence-transformers
try:
    from sentence_transformers import CrossEncoder
    import torch
    RERANKER_AVAILABLE = True
except ImportError:
    RERANKER_AVAILABLE = False

# 导入意图分类器
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.keyword_extractor import IntentClassifier


class Reranker:
    """
    使用 BAAI/bge-reranker-v2-m3 模型对检索结果进行重排序
    
    功能：
    1. 自动检测 GPU/CPU 环境
    2. 加载 bge-reranker-v2-m3 模型
    3. 对合并的检索结果进行重排序
    4. 返回 Top N 相关性最高的结果
    """
    
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = None):
        """
        初始化重排序器
        
        Args:
            model_name: 模型名称，默认为 BAAI/bge-reranker-v2-m3
            device: 设备类型，None 表示自动检测（优先 GPU）
        """
        self.model_name = model_name
        self.device = self._detect_device(device)
        self.model = None
        self._is_initialized = False
        
        if RERANKER_AVAILABLE:
            self._initialize_model()
    
    def _detect_device(self, device: Optional[str]) -> str:
        """检测可用设备"""
        if device is not None:
            return device
        
        if RERANKER_AVAILABLE and torch.cuda.is_available():
            return "cuda"
        elif RERANKER_AVAILABLE and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    
    def _initialize_model(self):
        """初始化重排序模型"""
        try:
            print(f"Loading reranker model: {self.model_name} on {self.device}...")
            self.model = CrossEncoder(self.model_name, device=self.device)
            self._is_initialized = True
            print(f"Reranker model loaded successfully on {self.device}")
        except Exception as e:
            print(f"Failed to load reranker model: {e}")
            self._is_initialized = False
    
    def is_available(self) -> bool:
        """检查重排序器是否可用"""
        return RERANKER_AVAILABLE and self._is_initialized
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_n: int = 3) -> List[Dict[str, Any]]:
        """
        对检索结果进行重排序
        
        Args:
            query: 用户查询
            documents: 待排序的文档列表，每个文档需包含 'title' 和 'text' 字段
            top_n: 返回前 N 个相关性最高的结果，默认为 3
        
        Returns:
            重排序后的文档列表，按相关性从高到低排列
        """
        if not self.is_available():
            # 如果重排序器不可用，返回原始文档（按原顺序）
            return documents[:top_n]
        
        if not documents:
            return []
        
        # 准备输入数据
        pairs = []
        for doc in documents:
            # 提取文档文本（优先使用摘要，没有则用标题）
            doc_text = doc.get('abstract', '') or doc.get('extract', '') or doc.get('text', '') or doc.get('title', '')
            pairs.append([query, doc_text])
        
        # 预测相关性分数
        try:
            scores = self.model.predict(pairs)
            
            # 将分数添加到文档
            scored_docs = []
            for doc, score in zip(documents, scores):
                scored_doc = doc.copy()
                scored_doc['rerank_score'] = float(score)
                scored_docs.append(scored_doc)
            
            # 按分数降序排序
            scored_docs.sort(key=lambda x: x.get('rerank_score', 0), reverse=True)
            
            # 返回前 top_n 个
            return scored_docs[:top_n]
        
        except Exception as e:
            print(f"Reranking failed: {e}")
            return documents[:top_n]
    
    def batch_rerank(self, queries: List[str], documents_list: List[List[Dict[str, Any]]], top_n: int = 3) -> List[List[Dict[str, Any]]]:
        """
        批量重排序
        
        Args:
            queries: 查询列表
            documents_list: 文档列表的列表
            top_n: 返回前 N 个相关性最高的结果
        
        Returns:
            重排序后的文档列表列表
        """
        results = []
        for query, documents in zip(queries, documents_list):
            results.append(self.rerank(query, documents, top_n))
        return results


# 全局重排序器实例（懒加载）
_global_reranker = None


def get_reranker() -> Reranker:
    """获取全局重排序器实例"""
    global _global_reranker
    if _global_reranker is None:
        _global_reranker = Reranker()
    return _global_reranker


def merge_and_rerank(query: str, sources: Dict[str, Any], top_n: int = 3) -> List[Dict[str, Any]]:
    """
    合并多个数据源的结果并进行重排序（包含意图过滤）
    
    Args:
        query: 用户查询
        sources: 各数据源的检索结果，格式: {source_name: {data: [...], count: N}}
        top_n: 返回前 N 个相关性最高的结果
    
    Returns:
        合并并重排序后的文档列表
    """
    # 合并所有数据源的结果
    all_documents = []
    seen_ids = set()
    
    for source_name, source_data in sources.items():
        # 获取文档列表（处理不同的数据结构）
        documents = []
        if isinstance(source_data, dict):
            if 'data' in source_data:
                documents = source_data['data']
            elif isinstance(source_data.get('data'), list):
                documents = source_data['data']
        elif isinstance(source_data, list):
            documents = source_data
        
        for doc in documents:
            # 跳过非字典类型
            if not isinstance(doc, dict):
                continue
            
            # 生成唯一ID用于去重
            doc_id = doc.get('pmid') or doc.get('pageid') or doc.get('claim') or doc.get('title', '')[:50]
            
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                # 添加来源标记
                doc_with_source = doc.copy()
                doc_with_source['source'] = source_name
                # 确保有 text 字段用于重排序
                if 'text' not in doc_with_source:
                    doc_with_source['text'] = doc_with_source.get('abstract', '') or doc_with_source.get('extract', '') or doc_with_source.get('title', '')
                all_documents.append(doc_with_source)
    
    # 如果没有结果，返回空列表
    if not all_documents:
        return []
    
    # === 意图过滤：过滤掉与用户意图冲突的文档 ===
    classifier = IntentClassifier()
    user_intent = classifier.classify(query)
    
    if user_intent != "general":
        filtered_documents = []
        for doc in all_documents:
            # 获取文档主题（从标题、摘要等提取）
            doc_text = f"{doc.get('title', '')} {doc.get('abstract', '')} {doc.get('extract', '')} {doc.get('claim', '')}"
            doc_topics = [doc_text]
            
            # 判断是否与用户意图冲突
            is_conflict = classifier.is_intent_conflict(user_intent, doc_topics)
            
            if not is_conflict:
                filtered_documents.append(doc)
        
        # 如果过滤后还有结果，使用过滤后的列表
        if filtered_documents:
            all_documents = filtered_documents
        # 否则保留原始结果（避免完全没有结果）
    
    # 使用重排序器进行重排序
    reranker = get_reranker()
    return reranker.rerank(query, all_documents, top_n)


# 测试示例
if __name__ == "__main__":
    # 创建测试数据
    test_documents = [
        {
            'title': 'Lemon and Skin Whitening: A Study',
            'abstract': 'This study investigates the effects of lemon juice on skin whitening...',
            'source': 'pubmed'
        },
        {
            'title': '柠檬',
            'extract': '柠檬是一种常见的水果，富含维生素C...',
            'source': 'wikipedia'
        },
        {
            'title': '美白方法大全',
            'abstract': '介绍各种美白方法，包括使用柠檬、维生素C等...',
            'source': 'local'
        },
        {
            'title': '无关文档：生鱼片做法',
            'abstract': '生鱼片是日本料理的一种...',
            'source': 'local'
        }
    ]
    
    # 测试重排序
    query = "柠檬美白"
    
    print(f"测试查询: {query}")
    print(f"原始文档数: {len(test_documents)}")
    
    # 初始化重排序器
    reranker = Reranker()
    
    if reranker.is_available():
        print(f"\n重排序器状态: 可用 ({reranker.device})")
        results = reranker.rerank(query, test_documents, top_n=3)
        
        print(f"\n重排序结果 (Top 3):")
        for i, doc in enumerate(results, 1):
            score = doc.get('rerank_score', 0)
            print(f"{i}. [{score:.4f}] {doc['title']}")
            print(f"   来源: {doc.get('source', 'unknown')}")
    else:
        print("重排序器不可用，使用原始顺序")
        results = test_documents[:3]
        
        print(f"\n原始顺序结果 (Top 3):")
        for i, doc in enumerate(results, 1):
            print(f"{i}. {doc['title']}")
            print(f"   来源: {doc.get('source', 'unknown')}")