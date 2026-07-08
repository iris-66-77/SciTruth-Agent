"""
RAG 加速层 — 基于现有 MemoryManager 扩展
=============================================

架构:
  用户查询
    ↓
  RAG 检索本地知识库（<100ms）
    ↓
  命中且置信度高？→ 直接复用，跳过网络搜索
    ↓
  未命中/置信度低 → 正常走 PubMed/CNKI/Wikipedia 实时搜索
    ↓
  搜索结果写入 RAG（知识沉淀，下次更快）

核心优势:
  - 首次查询: 走实时搜索（2.5-15s）
  - 重复/相似查询: 走 RAG 缓存（<100ms）
  - 系统越用越快，历史知识自动沉淀
"""

import sqlite3
import logging
import re
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timezone
from dataclasses import dataclass, field

logger = logging.getLogger("rag_accelerator")


@dataclass
class CachedPaper:
    """缓存的论文条目"""
    title: str
    source_type: str       # pubmed, wikipedia, cnki, local_myth, web
    source_name: str
    abstract: str
    url: str
    authors: List[str] = field(default_factory=list)
    journal: str = ""
    published_date: str = ""
    stance: str = ""        # support, refute, neutral
    strength: str = ""      # 高, 中, 低
    pmid: str = ""
    keywords: str = ""     # 搜索时用的关键词，用于回溯


@dataclass
class RAGCacheResult:
    """RAG 缓存检索结果"""
    papers: List[CachedPaper]
    verdict: str
    verdict_label: str
    confidence: float
    summary: str
    similarity: float
    match_type: str          # exact, semantic, keyword
    is_cache_hit: bool = True


class RAGAccelerator:
    """
    RAG 加速层

    使用方式:
        accelerator = RAGAccelerator()
        accelerator.initialize()

        # 查询时先查 RAG
        result = accelerator.query("吃柠檬美白吗")

        if result.is_cache_hit:
            # 直接用缓存结果
            return result
        else:
            # 走正常搜索流程
            ...

        # 搜索完成后写入 RAG
        accelerator.store_verification(query, verification_result, evidence_list)
    """

    DB_FILENAME = "rag_cache.db"

    def __init__(self, db_path: Optional[str] = None):
        import os
        if db_path is None:
            data_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "data"
            )
            os.makedirs(data_dir, exist_ok=True)
            db_path = os.path.join(data_dir, self.DB_FILENAME)

        self.db_path = db_path
        self._initialized = False

        # SBERT 模型（懒加载）
        self._model = None
        self._model_name = "shibing624/text2vec-base-chinese"

    def initialize(self):
        """初始化数据库"""
        self._init_db()
        self._initialized = True
        logger.info("RAGAccelerator 初始化完成, 数据库: %s", self.db_path)

    def _init_db(self):
        """创建数据库表"""
        with sqlite3.connect(self.db_path) as conn:
            # 验证结果缓存表
            conn.execute("""
                CREATE TABLE IF NOT EXISTS verification_cache (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    query           TEXT    NOT NULL,
                    query_norm      TEXT    UNIQUE NOT NULL,
                    verdict         TEXT    NOT NULL DEFAULT '',
                    verdict_label   TEXT    NOT NULL DEFAULT '',
                    confidence      REAL    NOT NULL DEFAULT 0,
                    summary         TEXT    NOT NULL DEFAULT '',
                    evidence_count  INTEGER NOT NULL DEFAULT 0,
                    created_at      TEXT    NOT NULL DEFAULT '',
                    last_accessed   TEXT    NOT NULL DEFAULT '',
                    access_count    INTEGER NOT NULL DEFAULT 0
                )
            """)

            # 论文缓存表
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_cache (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    title           TEXT    NOT NULL,
                    source_type     TEXT    NOT NULL DEFAULT '',
                    source_name     TEXT    NOT NULL DEFAULT '',
                    abstract        TEXT    NOT NULL DEFAULT '',
                    url             TEXT    NOT NULL DEFAULT '',
                    authors         TEXT    NOT NULL DEFAULT '',
                    journal         TEXT    NOT NULL DEFAULT '',
                    published_date  TEXT    NOT NULL DEFAULT '',
                    stance          TEXT    NOT NULL DEFAULT '',
                    strength        TEXT    NOT NULL DEFAULT '',
                    pmid            TEXT    NOT NULL DEFAULT '',
                    keywords        TEXT    NOT NULL DEFAULT '',
                    title_norm      TEXT    NOT NULL DEFAULT '',
                    created_at      TEXT    NOT NULL DEFAULT ''
                )
            """)

            # 论文-验证关联表
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache_papers (
                    cache_id    INTEGER NOT NULL,
                    paper_id    INTEGER NOT NULL,
                    PRIMARY KEY (cache_id, paper_id),
                    FOREIGN KEY (cache_id) REFERENCES verification_cache(id),
                    FOREIGN KEY (paper_id) REFERENCES paper_cache(id)
                )
            """)

            # 索引
            conn.execute("CREATE INDEX IF NOT EXISTS idx_query_norm ON verification_cache(query_norm)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_title_norm ON paper_cache(title_norm)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_source_type ON paper_cache(source_type)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_paper_stance ON paper_cache(stance)")

            conn.commit()

    # ── 查询接口 ──

    def query(
        self,
        query: str,
        similarity_threshold: float = 0.75,
        min_confidence: float = 60.0
    ) -> Optional[RAGCacheResult]:
        """
        查询 RAG 缓存

        Args:
            query: 用户查询
            similarity_threshold: 语义相似度阈值
            min_confidence: 最低置信度（低于此值不使用缓存）

        Returns:
            RAGCacheResult 如果命中，None 如果未命中
        """
        if not self._initialized:
            self.initialize()

        query_norm = self._normalize(query)

        # 1. 精确匹配
        exact = self._find_exact(query_norm)
        if exact and exact[4] >= min_confidence:
            papers = self._get_papers_for_cache(exact[0])
            return RAGCacheResult(
                papers=papers,
                verdict=exact[1],
                verdict_label=exact[2],
                confidence=exact[3],
                summary=self._get_summary(exact[0]),
                similarity=1.0,
                match_type="exact",
                is_cache_hit=True,
            )

        # 2. 语义匹配（需要 SBERT）
        semantic = self._find_semantic(query, query_norm, similarity_threshold, min_confidence)
        if semantic:
            return semantic

        # 3. 关键词匹配（BM25）
        keyword = self._find_keyword(query, query_norm, min_confidence)
        if keyword:
            return keyword

        return None

    def query_papers_only(
        self,
        query: str,
        similarity_threshold: float = 0.70,
        max_papers: int = 10
    ) -> List[CachedPaper]:
        """
        只查询缓存的论文（不要求完整验证结果命中）
        用于在 ReAct 的 collect_evidence 阶段补充本地论文
        """
        if not self._initialized:
            self.initialize()

        papers = []

        # 精确匹配验证缓存
        query_norm = self._normalize(query)
        exact = self._find_exact(query_norm)
        if exact:
            papers.extend(self._get_papers_for_cache(exact[0]))

        # 语义匹配论文标题
        semantic_papers = self._find_papers_by_semantic(query, similarity_threshold, max_papers)
        for p in semantic_papers:
            if not any(p.title == existing.title for existing in papers):
                papers.append(p)

        return papers[:max_papers]

    # ── 写入接口 ──

    def store_verification(
        self,
        query: str,
        verdict: str,
        verdict_label: str,
        confidence: float,
        summary: str,
        evidence_list: List[Dict[str, Any]]
    ) -> int:
        """
        存储验证结果和论文到 RAG 缓存

        Args:
            query: 用户查询
            verdict: verdict 标识
            verdict_label: 判定标签
            confidence: 置信度
            summary: 摘要
            evidence_list: 证据列表

        Returns:
            cache_id
        """
        if not self._initialized:
            self.initialize()

        now = datetime.now(timezone.utc).isoformat()
        query_norm = self._normalize(query)

        with sqlite3.connect(self.db_path) as conn:
            try:
                cursor = conn.execute("""
                    INSERT INTO verification_cache (query, query_norm, verdict, verdict_label, confidence, summary, evidence_count, created_at, last_accessed, access_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """, (query, query_norm, verdict, verdict_label, confidence, summary, len(evidence_list), now, now))
                cache_id = cursor.lastrowid
            except sqlite3.IntegrityError:
                # 已存在，更新
                conn.execute("""
                    UPDATE verification_cache SET
                        verdict = ?, verdict_label = ?, confidence = ?,
                        summary = ?, evidence_count = ?,
                        last_accessed = ?, access_count = access_count + 1
                    WHERE query_norm = ?
                """, (verdict, verdict_label, confidence, summary, len(evidence_list), now, query_norm))
                row = conn.execute("SELECT id FROM verification_cache WHERE query_norm = ?", (query_norm,)).fetchone()
                cache_id = row[0] if row else 0

            # 存储论文
            paper_ids = []
            for ev in evidence_list:
                paper_id = self._store_paper(conn, ev)
                if paper_id:
                    paper_ids.append(paper_id)

            # 关联论文到验证缓存
            for pid in paper_ids:
                try:
                    conn.execute("INSERT OR IGNORE INTO cache_papers (cache_id, paper_id) VALUES (?, ?)", (cache_id, pid))
                except sqlite3.IntegrityError:
                    pass

            conn.commit()
            logger.info("RAG 缓存已存储: %s (论文%d篇)", query[:40], len(paper_ids))
            return cache_id

    def _store_paper(self, conn, evidence: Dict[str, Any]) -> int:
        """存储单篇论文到缓存"""
        title = evidence.get("title", "") or evidence.get("claim", "")
        if not title:
            return 0

        title_norm = self._normalize(title)
        now = datetime.now(timezone.utc).isoformat()

        import json
        authors = evidence.get("authors", [])
        if isinstance(authors, list):
            authors_str = json.dumps(authors, ensure_ascii=False)
        else:
            authors_str = str(authors)

        try:
            cursor = conn.execute("""
                INSERT OR IGNORE INTO paper_cache (title, source_type, source_name, abstract, url, authors, journal, published_date, stance, strength, pmid, keywords, title_norm, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                title,
                evidence.get("source_type", evidence.get("type", "")),
                evidence.get("source_name", ""),
                (evidence.get("abstract", "") or evidence.get("content", ""))[:1000],
                evidence.get("url", evidence.get("source", "")),
                authors_str,
                evidence.get("journal", ""),
                evidence.get("year", evidence.get("published_date", "")),
                evidence.get("stance", ""),
                evidence.get("strength", ""),
                evidence.get("pmid", ""),
                evidence.get("keywords", ""),
                title_norm,
                now,
            ))
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            return 0

    # ── 检索方法 ──

    def _find_exact(self, query_norm: str) -> Optional[Tuple]:
        """精确匹配查询"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM verification_cache WHERE query_norm = ?", (query_norm,)
            ).fetchone()
            if row:
                now = datetime.now(timezone.utc).isoformat()
                conn.execute("UPDATE verification_cache SET last_accessed = ?, access_count = access_count + 1 WHERE id = ?",
                             (now, row["id"]))
                conn.commit()
                return (row["id"], row["verdict"], row["verdict_label"], row["summary"], float(row["confidence"]))
        return None

    def _find_semantic(
        self,
        query: str,
        query_norm: str,
        threshold: float,
        min_confidence: float
    ) -> Optional[RAGCacheResult]:
        """语义匹配"""
        model = self._get_model()
        if model is None:
            return None

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM verification_cache ORDER BY last_accessed DESC LIMIT 100").fetchall()

        if not rows:
            return None

        try:
            import numpy as np
            cached_queries = [row["query"] for row in rows]
            query_vec = model.encode([query], normalize_embeddings=True)[0]
            cache_vecs = model.encode(cached_queries, normalize_embeddings=True)
            similarities = np.dot(cache_vecs, query_vec)

            best_idx = int(np.argmax(similarities))
            best_sim = float(similarities[best_idx])

            if best_sim >= threshold and float(rows[best_idx]["confidence"]) >= min_confidence:
                row = rows[best_idx]
                now = datetime.now(timezone.utc).isoformat()
                with sqlite3.connect(self.db_path) as conn2:
                    conn2.execute("UPDATE verification_cache SET last_accessed = ?, access_count = access_count + 1 WHERE id = ?",
                                 (now, row["id"]))
                    conn2.commit()

                papers = self._get_papers_for_cache(row["id"])
                return RAGCacheResult(
                    papers=papers,
                    verdict=row["verdict"],
                    verdict_label=row["verdict_label"],
                    confidence=float(row["confidence"]),
                    summary=row["summary"],
                    similarity=best_sim,
                    match_type="semantic",
                    is_cache_hit=True,
                )
        except Exception as e:
            logger.warning("语义匹配失败: %s", e)

        return None

    def _find_keyword(
        self,
        query: str,
        query_norm: str,
        min_confidence: float
    ) -> Optional[RAGCacheResult]:
        """关键词匹配（BM25简化版）"""
        query_tokens = set(self._tokenize(query_norm))

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM verification_cache ORDER BY last_accessed DESC LIMIT 50").fetchall()

        best_row = None
        best_overlap = 0

        for row in rows:
            if float(row["confidence"]) < min_confidence:
                continue
            cached_tokens = set(self._tokenize(row["query_norm"]))
            overlap = len(query_tokens & cached_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_row = row

        if best_row and best_overlap >= 2:
            papers = self._get_papers_for_cache(best_row["id"])
            return RAGCacheResult(
                papers=papers,
                verdict=best_row["verdict"],
                verdict_label=best_row["verdict_label"],
                confidence=best_row["confidence"],
                summary=best_row["summary"],
                similarity=best_overlap / max(len(query_tokens), 1),
                match_type="keyword",
                is_cache_hit=True,
            )

        return None

    def _find_papers_by_semantic(
        self,
        query: str,
        threshold: float,
        max_papers: int
    ) -> List[CachedPaper]:
        """按语义匹配缓存中的论文标题"""
        model = self._get_model()
        if model is None:
            return []

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM paper_cache ORDER BY created_at DESC LIMIT 200").fetchall()

        if not rows:
            return []

        try:
            import numpy as np
            titles = [row["title"] for row in rows]
            query_vec = model.encode([query], normalize_embeddings=True)[0]
            title_vecs = model.encode(titles, normalize_embeddings=True)
            similarities = np.dot(title_vecs, query_vec)

            results = []
            for i in np.argsort(-similarities):
                if float(similarities[i]) < threshold:
                    break
                row = rows[i]
                results.append(self._row_to_paper(row))
                if len(results) >= max_papers:
                    break
            return results
        except Exception as e:
            logger.warning("论文语义匹配失败: %s", e)
            return []

    def _get_papers_for_cache(self, cache_id: int) -> List[CachedPaper]:
        """获取验证缓存关联的论文"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT p.* FROM paper_cache p
                JOIN cache_papers cp ON p.id = cp.paper_id
                WHERE cp.cache_id = ?
                ORDER BY p.created_at DESC
            """, (cache_id,)).fetchall()
            return [self._row_to_paper(row) for row in rows]

    def _get_summary(self, cache_id: int) -> str:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT summary FROM verification_cache WHERE id = ?", (cache_id,)).fetchone()
            return row[0] if row else ""

    # ── 工具方法 ──

    def _get_model(self):
        """懒加载 SBERT 模型"""
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("RAG加速层: 加载语义模型 %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)
            return self._model
        except Exception as e:
            logger.warning("RAG加速层: 模型加载失败，将使用关键词匹配: %s", e)
            self._model = None
            return None

    @staticmethod
    def _normalize(text: str) -> str:
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        try:
            import jieba
            return [t for t in jieba.cut(text) if len(t.strip()) > 0]
        except ImportError:
            return text.split()

    @staticmethod
    def _row_to_paper(row) -> CachedPaper:
        import json
        authors = []
        try:
            authors = json.loads(row["authors"]) if row["authors"] else []
        except:
            authors = []

        return CachedPaper(
            title=row["title"],
            source_type=row["source_type"],
            source_name=row["source_name"],
            abstract=row["abstract"],
            url=row["url"],
            authors=authors,
            journal=row["journal"],
            published_date=row["published_date"],
            stance=row["stance"],
            strength=row["strength"],
            pmid=row["pmid"],
        )

    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            total_verifications = conn.execute("SELECT COUNT(*) as c FROM verification_cache").fetchone()["c"]
            total_papers = conn.execute("SELECT COUNT(*) as c FROM paper_cache").fetchone()["c"]
            total_accesses = conn.execute("SELECT SUM(access_count) as s FROM verification_cache").fetchone()["s"] or 0

            # 来源分布
            source_rows = conn.execute("SELECT source_type, COUNT(*) as c FROM paper_cache GROUP BY source_type").fetchall()
            source_dist = {row["source_type"]: row["c"] for row in source_rows}

            return {
                "cached_verifications": total_verifications,
                "cached_papers": total_papers,
                "total_accesses": total_accesses,
                "source_distribution": source_dist,
            }

    def clear_all(self):
        """清空所有缓存"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache_papers")
            conn.execute("DELETE FROM verification_cache")
            conn.execute("DELETE FROM paper_cache")
            conn.commit()
        logger.warning("RAG 缓存已清空")
