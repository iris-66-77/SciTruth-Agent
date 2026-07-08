"""
sci_truth.memory.storage — SQLite 存储后端
============================================
轻量级持久化存储，无需额外服务。
使用 claim_norm 的 UNIQUE 约束实现自动去重。
"""
import sqlite3
import os
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone

from .models import MemoryEntry

logger = logging.getLogger("sci_truth.memory.storage")

# SQLite 数据库文件名
DB_FILENAME = "sci_truth_memory.db"


class MemoryStorage:
    """SQLite 存储后端"""

    def __init__(self, db_path: Optional[str] = None):
        """
        Args:
            db_path: 数据库文件路径。若为 None，使用默认路径：
                     {project_root}/data/sci_truth_memory.db
        """
        if db_path is None:
            # 定位到项目根目录下的 data/ 文件夹
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(project_root, "data")
            os.makedirs(data_dir, exist_ok=True)
            db_path = os.path.join(data_dir, DB_FILENAME)

        self.db_path = db_path
        self._init_db()
        logger.info("MemoryStorage 初始化完成，数据库: %s", self.db_path)

    def _init_db(self):
        """创建数据库表（如不存在）"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    claim           TEXT    NOT NULL,
                    claim_norm      TEXT    UNIQUE NOT NULL,
                    verdict         TEXT    NOT NULL DEFAULT '',
                    confidence      INTEGER NOT NULL DEFAULT 0,
                    summary         TEXT    NOT NULL DEFAULT '',
                    detailed_conclusion TEXT NOT NULL DEFAULT '',
                    evidence_count  INTEGER NOT NULL DEFAULT 0,
                    evidence_summary TEXT    NOT NULL DEFAULT '',
                    created_at      TEXT    NOT NULL DEFAULT '',
                    last_accessed   TEXT    NOT NULL DEFAULT '',
                    access_count    INTEGER NOT NULL DEFAULT 0,
                    agent_type      TEXT    NOT NULL DEFAULT ''
                )
            """)
            # 为 claim_norm 创建索引（加速去重查询）
            conn.execute("CREATE INDEX IF NOT EXISTS idx_claim_norm ON memories(claim_norm)")
            # 为 verdict 创建索引（加速统计查询）
            conn.execute("CREATE INDEX IF NOT EXISTS idx_verdict ON memories(verdict)")
            conn.commit()

    def store(self, entry: MemoryEntry) -> bool:
        """
        存储一条记忆。
        如果 claim_norm 已存在，则更新（而非插入新记录）。
        返回 True 表示新增，False 表示更新。
        """
        now = datetime.now(timezone.utc).isoformat()
        if not entry.created_at:
            entry.created_at = now
        entry.last_accessed = now

        with sqlite3.connect(self.db_path) as conn:
            try:
                conn.execute("""
                    INSERT INTO memories (
                        claim, claim_norm, verdict, confidence, summary,
                        detailed_conclusion, evidence_count, evidence_summary,
                        created_at, last_accessed, access_count, agent_type
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    entry.claim, entry.claim_norm, entry.verdict, entry.confidence,
                    entry.summary, entry.detailed_conclusion, entry.evidence_count,
                    entry.evidence_summary, entry.created_at, entry.last_accessed,
                    entry.access_count, entry.agent_type,
                ))
                logger.debug("新增记忆: %s", entry.claim[:50])
                return True
            except sqlite3.IntegrityError:
                # claim_norm 已存在，执行更新
                conn.execute("""
                    UPDATE memories SET
                        verdict = ?,
                        confidence = ?,
                        summary = ?,
                        detailed_conclusion = ?,
                        evidence_count = ?,
                        evidence_summary = ?,
                        last_accessed = ?,
                        access_count = access_count + 1,
                        agent_type = ?
                    WHERE claim_norm = ?
                """, (
                    entry.verdict, entry.confidence, entry.summary,
                    entry.detailed_conclusion, entry.evidence_count,
                    entry.evidence_summary, now, entry.agent_type,
                    entry.claim_norm,
                ))
                logger.debug("更新记忆: %s", entry.claim[:50])
                return False

    def find_by_claim(self, claim: str) -> Optional[MemoryEntry]:
        """
        精确匹配说法（归一化后）。
        同时更新 last_accessed 和 access_count。
        """
        claim_norm = MemoryEntry._normalize(claim)
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM memories WHERE claim_norm = ?", (claim_norm,)
            ).fetchone()

            if row is None:
                return None

            # 更新访问信息
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "UPDATE memories SET last_accessed = ?, access_count = access_count + 1 WHERE id = ?",
                (now, row["id"]),
            )

            return self._row_to_entry(row)

    def find_recent(self, limit: int = 10) -> List[MemoryEntry]:
        """获取最近访问的记忆"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM memories ORDER BY last_accessed DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_entry(row) for row in rows]

    def find_all(self) -> List[MemoryEntry]:
        """获取所有记忆（用于构建检索索引）"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM memories ORDER BY created_at DESC"
            ).fetchall()
            return [self._row_to_entry(row) for row in rows]

    def delete_by_claim(self, claim: str) -> bool:
        """删除指定说法的记忆"""
        claim_norm = MemoryEntry._normalize(claim)
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM memories WHERE claim_norm = ?", (claim_norm,))
            return cursor.rowcount > 0

    def clear_all(self):
        """清空所有记忆"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM memories")
            conn.commit()
        logger.warning("已清空所有记忆")

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row

            total = conn.execute("SELECT COUNT(*) as cnt FROM memories").fetchone()["cnt"]
            total_accesses = conn.execute(
                "SELECT SUM(access_count) as s FROM memories"
            ).fetchone()["s"] or 0

            oldest = conn.execute(
                "SELECT created_at FROM memories ORDER BY created_at ASC LIMIT 1"
            ).fetchone()
            newest = conn.execute(
                "SELECT created_at FROM memories ORDER BY created_at DESC LIMIT 1"
            ).fetchone()

            # verdict 分布
            verdict_rows = conn.execute(
                "SELECT verdict, COUNT(*) as cnt FROM memories GROUP BY verdict"
            ).fetchall()
            verdict_dist = {row["verdict"]: row["cnt"] for row in verdict_rows}

            return {
                "total_entries": total,
                "total_accesses": total_accesses,
                "oldest_entry": oldest["created_at"] if oldest else "",
                "newest_entry": newest["created_at"] if newest else "",
                "verdict_distribution": verdict_dist,
            }

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> MemoryEntry:
        """将数据库行转为 MemoryEntry"""
        return MemoryEntry(
            claim=row["claim"],
            claim_norm=row["claim_norm"],
            verdict=row["verdict"],
            confidence=row["confidence"],
            summary=row["summary"],
            detailed_conclusion=row["detailed_conclusion"],
            evidence_count=row["evidence_count"],
            evidence_summary=row["evidence_summary"],
            created_at=row["created_at"],
            last_accessed=row["last_accessed"],
            access_count=row["access_count"],
            agent_type=row["agent_type"],
        )
