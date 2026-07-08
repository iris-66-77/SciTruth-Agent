"""
sci_truth.memory.retriever — 混合语义检索器（jieba BM25 + Sentence-BERT）
=====================================================================
两层加速架构：
  第一层：jieba 分词 + BM25 算法 → 毫秒级快速筛选候选集
  第二层：Sentence-BERT 语义向量 → 对候选集精确排序

优势：
  - jieba 分词 ~1ms，BM25 计算 ~1ms → 总计 <5ms
  - 大部分查询只需第一层即可返回（跳过SBERT的100-500ms）
  - SBERT 仅对 BM25 Top-20 候选重排序，计算量减少 90%+
"""
import re
import math
import logging
from typing import List, Optional, Dict, Set, Tuple

import numpy as np

from .models import MemoryEntry, RetrievalResult

logger = logging.getLogger("sci_truth.memory.retriever")

# 默认中文语义模型（仅在第二层使用）
DEFAULT_MODEL = "shibing624/text2vec-base-chinese"
VECTOR_DIM = 768


# ── 全局模型单例 ──
_MODEL_INSTANCE = None


def _get_model(model_name: str = DEFAULT_MODEL):
    """获取或初始化全局 SentenceTransformer 模型（懒加载）"""
    global _MODEL_INSTANCE
    if _MODEL_INSTANCE is None:
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("加载语义向量模型: %s（首次加载约需数十秒）", model_name)
            _MODEL_INSTANCE = SentenceTransformer(model_name)
            dim = _MODEL_INSTANCE.get_sentence_embedding_dimension()
            logger.info("模型加载完成，向量维度: %d", dim)
        except Exception as e:
            logger.warning("SentenceBERT 模型加载失败: %s（将仅使用 BM25 检索）", e)
            _MODEL_INSTANCE = False  # 标记为不可用
    return _MODEL_INSTANCE if isinstance(_MODEL_INSTANCE, object) and not isinstance(_MODEL_INSTANCE, bool) else None


def _get_jieba():
    """获取 jieba 分词器（延迟导入）"""
    import jieba
    # 添加自定义词典（学术术语不拆分）
    for term in [
        "维生素C", "维生素E", "烟酰胺", "玻尿酸", "胶原蛋白",
        "新冠病毒", "随机对照试验", "meta分析", "系统综述",
        "皮肤美白", "PubMed", "MeSH",
    ]:
        jieba.add_word(term)
    return jieba


class BM25Index:
    """
    轻量级 BM25 倒排索引（纯 Python 实现，无外部依赖）。

    使用 jieba 分词构建词项-文档倒排表，
    对查询进行 BM25 评分排序。

    性能：1000条记忆 <5ms 完成检索。
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1  # 词频饱和参数
        self.b = b    # 文档长度归一化参数
        self.doc_count: int = 0
        self.avg_dl: float = 0.0
        self.doc_lengths: List[int] = []
        # 倒排表：term -> [(doc_id, term_freq)]
        self.inverted_index: Dict[str, List[Tuple[int, int]]] = {}
        # 文档频率：term -> 包含该term的文档数
        self.df: Dict[str, int] = {}
        # 文档原始数据
        self.documents: List[str] = []
        self._dirty: bool = True
        # 预计算的 IDF
        self.idf_cache: Dict[str, float] = {}

    def build(self, entries: List[MemoryEntry]):
        """从记忆列表构建 BM25 索引"""
        self.documents = [e.claim_norm for e in entries]
        self.doc_count = len(entries)

        if self.doc_count == 0:
            self._dirty = False
            return

        # jieba 分词
        jieba = _get_jieba()
        tokenized_docs = [list(jieba.cut(doc)) for doc in self.documents]

        # 计算文档长度
        self.doc_lengths = [len(tokens) for tokens in tokenized_docs]
        self.avg_dl = sum(self.doc_lengths) / max(self.doc_count, 1)

        # 构建倒排表
        self.inverted_index.clear()
        self.df.clear()

        for doc_id, tokens in enumerate(tokenized_docs):
            # 统计词频
            tf: Dict[str, int] = {}
            for token in tokens:
                if len(token.strip()) == 0:
                    continue
                tf[token] = tf.get(token, 0) + 1

            for term, freq in tf.items():
                if term not in self.inverted_index:
                    self.inverted_index[term] = []
                self.inverted_index[term].append((doc_id, freq))
                self.df[term] = self.df.get(term, 0) + 1

        # 预计算 IDF
        self.idf_cache = {
            term: math.log((self.doc_count - f + 0.5) / (f + 0.5) + 1.0)
            for term, f in self.df.items()
        }

        self._dirty = False
        logger.debug("BM25索引构建完成: %d 条文档, %d 个唯一术语", self.doc_count, len(self.df))

    def search(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        """
        BM25 检索，返回 [(doc_id, score)] 按 score 降序。

        参数:
            query: 查询文本
            top_k: 返回前 k 个候选

        返回:
            [(doc_id, bm25_score), ...]
        """
        if self._dirty or self.doc_count == 0:
            return []

        # jieba 分词查询
        jieba = _get_jieba()
        query_tokens = list(jieba.cut(query))

        # 计算查询每个词的分数
        scores: Dict[int, float] = {}  # doc_id -> total_score

        for token in query_tokens:
            if token not in self.inverted_index:
                continue

            idf = self.idf_cache.get(token, 0.0)

            for doc_id, freq in self.inverted_index[token]:
                dl = self.doc_lengths[doc_id]
                # BM25 TF 归一化
                tf_norm = (freq * (self.k1 + 1)) / (
                    freq + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
                )
                score = idf * tf_norm
                scores[doc_id] = scores.get(doc_id, 0.0) + score

        # 降序排列
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        return ranked[:top_k]


class MemoryRetriever:
    """
    混合检索器：jieba BM25（快速过滤）+ Sentence-BERT（精确排序）

    工作流程：
    1. 接收查询文本
    2. jieba 分词 → BM25 快速筛选 Top-20 候选（~2ms）
    3. 对 Top-20 用 SBERT 编码并计算余弦相似度（~100ms）
    4. 融合排序后返回 Top-K 结果

    如果 SBERT 未加载/失败，自动降级为 BM25-only 模式。
    """

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._entries: List[MemoryEntry] = []
        self._vectors: Optional[np.ndarray] = None
        self._dirty = bool = True
        self._bm25: BM25Index = BM25Index()

    @property
    def model(self):
        """获取全局 SentenceTransformer 模型（可能返回None）"""
        return _get_model(self.model_name)

    def index(self, entries: List[MemoryEntry]):
        """同时构建 BM25 倒排索引 和 向量索引"""
        self._entries = entries

        if not entries:
            self._vectors = None
            self._dirty = False
            return

        claims = [entry.claim for entry in entries]

        # ── 第一层：BM25 索引（总是构建，很快）──
        self._bm25.build(entries)
        logger.debug("BM25 索引已构建 (%d 条)", len(entries))

        # ── 第二层：向量索引（如果模型可用才构建）──
        m = self.model
        if m is not None:
            try:
                vectors = m.encode(
                    claims,
                    normalize_embeddings=True,
                    show_progress_bar=len(claims) > 50,
                )
                self._vectors = np.array(vectors, dtype=np.float32)
                logger.debug("向量索引已构建 (%d, %d)",
                             self._vectors.shape[0], self._vectors.shape[1])
            except Exception as e:
                logger.warning("向量编码失败，将使用 BM25-only 模式: %s", e)
                self._vectors = None
        else:
            self._vectors = None
            logger.debug("SBERT 模型不可用，使用 BM25-only 检索模式")

        self._dirty = False

    def search(self, query: str, top_k: int = 3,
               similarity_threshold: float = 0.55) -> List[RetrievalResult]:
        """
        混合检索：BM25 初筛 → SBERT 重排序。

        性能：
          BM25-only:   ~2-5ms
          BM25+SBERT:  ~100-300ms（但只对20个候选做向量计算）

        Args:
            query: 查询文本
            top_k: 返回最多 top_k 条结果
            similarity_threshold: 相似度阈值（BM25模式用不同的阈值体系）
        Returns:
            按相似度降序排列的检索结果列表
        """
        if self._dirty or len(self._entries) == 0:
            return []

        results = []

        # ── 阶段1：精确匹配（最快路径）──
        q_norm = self._normalize_text(query)
        for i, e in enumerate(self._entries):
            if e.claim_norm == q_norm:
                entry = self._entries[i]
                entry.similarity = 1.0
                return [RetrievalResult(entry, 1.0, "exact")]

        # ── 阶段2：BM25 快速初筛 Top-20 ──
        bm25_candidates = self._bm25.search(query, top_k=20)

        if not bm25_candidates:
            # BM25 无结果，尝试 SBERT 全量搜索（如果有向量）
            if self._vectors is not None:
                return self._sbert_full_search(query, top_k, similarity_threshold)
            return []

        # ── 阶段3：如果有向量，对 BM25 Top-20 做 SBERT 重排序 ──
        if self._vectors is not None and len(bm25_candidates) > 0:
            candidate_ids = [doc_id for doc_id, _ in bm25_candidates]
            results = self._sbert_rerank(candidate_ids, query, top_k, similarity_threshold,
                                         bm25_scores=dict(bm25_candidates))

            if results:
                return results

        # ── 降级：BM25-only 返回（将BM25分数映射到0-1区间）──
        if bm25_candidates:
            max_score = bm25_candidates[0][1] if bm25_candidates else 1.0
            min_bm25_threshold = 0.5  # BM25最低分门槛（相对值）
            for doc_id, bm25_score in bm25_candidates[:top_k]:
                # 将BM25归一化到近似0-1区间
                norm_score = bm25_score / max(max_score, 1e-9)
                if norm_score < min_bm25_threshold / 10:  # 放宽阈值
                    break
                entry = self._entries[doc_id]
                entry.similarity = min(norm_score, 1.0)
                match_type = "keyword" if norm_score > 0.7 else "fuzzy"
                results.append(RetrievalResult(
                    entry=entry,
                    similarity=norm_score,
                    match_type=match_type,
                ))
            if results:
                return results

        return []

    def _sbert_rerank(self, candidate_ids: List[int], query: str,
                      top_k: int, threshold: float,
                      bm25_scores: Dict[int, float]) -> List[RetrievalResult]:
        """对 BM25 候选用 SBERT 重排序"""
        m = self.model
        if m is None:
            return []

        try:
            query_vec = m.encode([query], normalize_embeddings=True)[0]
            candidate_vectors = self._vectors[candidate_ids]

            # 批量点积（已归一化 = 余弦相似度）
            sims = np.dot(candidate_vectors, query_vec)

            # 融合分数：60% 语义 + 40% 关键词（提高关键词匹配权重）
            fused = []
            for idx, doc_id in enumerate(candidate_ids):
                sem_score = float(sims[idx])
                kw_score = bm25_scores.get(doc_id, 0)
                kw_norm = kw_score / max(bm25_scores.values()) if bm25_scores else 0
                combined = 0.6 * sem_score + 0.4 * kw_norm
                fused.append((doc_id, combined, sem_score, "semantic"))

            # 按融合分数降序
            fused.sort(key=lambda x: -x[1])

            results = []
            for doc_id, combined, sem_score, match_type in fused[:top_k]:
                if combined < threshold:
                    break
                entry = self._entries[doc_id]
                entry.similarity = combined
                results.append(RetrievalResult(
                    entry=entry,
                    similarity=combined,
                    match_type=match_type,
                ))
            return results
        except Exception as e:
            logger.warning("SBERT 重排序失败，回退到 BM25: %s", e)
            return []

    def _sbert_full_search(self, query: str, top_k: int,
                           threshold: float) -> List[RetrievalResult]:
        """全量 SBERT 搜索（当 BM25 无命中时兜底）"""
        m = self.model
        if m is None or self._vectors is None:
            return []

        try:
            query_vec = m.encode([query], normalize_embeddings=True)[0]
            similarities = np.dot(self._vectors, query_vec)

            results = []
            for i in np.argsort(-similarities):
                sim = float(similarities[i])
                if sim < threshold:
                    break
                entry = self._entries[i]
                entry.similarity = sim
                results.append(RetrievalResult(
                    entry=entry,
                    similarity=sim,
                    match_type="semantic",
                ))
                if len(results) >= top_k:
                    break
            return results
        except Exception as e:
            logger.warning("SBERT全量搜索失败: %s", e)
            return []

    def mark_dirty(self):
        """标记索引需要重建"""
        self._dirty = True

    @staticmethod
    def _detect_match_type(query: str, claim: str) -> str:
        q_norm = MemoryRetriever._normalize_text(query)
        c_norm = MemoryRetriever._normalize_text(claim)
        return "exact" if q_norm == c_norm else "semantic"

    @staticmethod
    def _normalize_text(text: str) -> str:
        text = re.sub(r'[^\w\s]', ' ', text)
        text = text.lower()
        text = re.sub(r'\s+', ' ', text).strip()
        return text
