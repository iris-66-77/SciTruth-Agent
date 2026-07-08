"""
sci_truth.memory.manager — 记忆管理器
============================================
统一入口：协调存储后端和检索器。
提供高级接口给 Agent 和 API 层使用。
"""
import logging
from typing import Optional, List, Dict, Any

from .models import MemoryEntry, RetrievalResult
from .storage import MemoryStorage
from .retriever import MemoryRetriever

logger = logging.getLogger("sci_truth.memory.manager")


class MemoryManager:
    """
    记忆管理器——统一入口。

    设计：
    - 存储（Storage）：负责持久化
    - 检索（Retriever）：负责语义检索，需要定期重建索引
    - 管理器：提供高级接口，自动协调存储和检索

    使用方式：
        mm = MemoryManager()
        mm.initialize()  # 启动时必须调用

        # 存储验证结果
        mm.store(claim, verification_result_dict)

        # 检索相似说法
        results = mm.retrieve("鲸鱼有陆地祖先吗")
        for r in results:
            print(r.entry.claim, r.similarity)
    """

    def __init__(self, storage_path: Optional[str] = None):
        self.storage = MemoryStorage(db_path=storage_path)
        self.retriever = MemoryRetriever()
        self._initialized = False

    def initialize(self):
        """初始化检索索引（启动时调用一次）"""
        entries = self.storage.find_all()
        self.retriever.index(entries)
        self._initialized = True
        logger.info("MemoryManager 初始化完成，已索引 %d 条记忆", len(entries))

    def store(self, claim: str, result: Dict[str, Any]) -> bool:
        """
        存储验证结果到记忆。

        Args:
            claim: 原始说法
            result: VerificationResult.to_dict() 的输出

        Returns:
            True 表示新增，False 表示更新
        """
        if not self._initialized:
            logger.warning("MemoryManager 未初始化，先执行 initialize()")
            self.initialize()

        entry = MemoryEntry.from_verification_result(claim, result)
        is_new = self.storage.store(entry)
        # 标记检索器需要重建索引
        self.retriever.mark_dirty()
        logger.info("记忆已存储: %s (新增=%s)", claim[:50], is_new)
        return is_new

    def retrieve(self, query: str, top_k: int = 3,
                 similarity_threshold: float = 0.55) -> List[RetrievalResult]:
        """
        检索与查询最相似的历史说法。

        Args:
            query: 查询文本
            top_k: 最多返回几条结果
            similarity_threshold: 相似度阈值（0-1），低于此值的结果被过滤

        Returns:
            按相似度降序排列的检索结果列表
        """
        if not self._initialized:
            self.initialize()

        # 先检查是否需要重建索引
        if self.retriever._dirty:
            entries = self.storage.find_all()
            self.retriever.index(entries)

        # 精确匹配（最高优先级）
        exact = self.storage.find_by_claim(query)
        if exact:
            exact.similarity = 1.0
            return [RetrievalResult(exact, 1.0, "exact")]

        # 语义检索
        results = self.retriever.search(query, top_k, similarity_threshold)
        return results

    def get_recent(self, limit: int = 10) -> List[MemoryEntry]:
        """获取最近访问的记忆"""
        return self.storage.find_recent(limit)

    def get_stats(self) -> Dict[str, Any]:
        """获取记忆统计信息"""
        return self.storage.get_stats()

    def delete(self, claim: str) -> bool:
        """删除指定说法的记忆"""
        result = self.storage.delete_by_claim(claim)
        if result:
            self.retriever.mark_dirty()
        return result

    def clear_all(self):
        """清空所有记忆"""
        self.storage.clear_all()
        self.retriever.mark_dirty()
        logger.warning("已清空所有记忆")

    def format_for_prompt(self, results: List[RetrievalResult]) -> str:
        """
        将检索结果格式化为 LLM Prompt 上下文。

        在 ReAct 的 Thought 阶段，将此文本注入 prompt，
        让 Agent 参考历史结论。
        """
        if not results:
            return ""

        lines = ["## 📖 相关历史记忆（仅供参考，请独立验证）\n"]
        for i, r in enumerate(results, 1):
            e = r.entry
            verdict_label = {
                "TRUE": "✅ 真实",
                "FALSE": "❌ 谣言",
                "PARTIALLY_TRUE": "⚠️ 部分真实",
                "UNVERIFIABLE": "❓ 无法判断",
            }.get(e.verdict, e.verdict)

            lines.append(f"### 历史记录 {i}（相似度: {r.similarity:.0%}）")
            lines.append(f"- 说法: {e.claim}")
            lines.append(f"- 判定: {verdict_label}（置信度 {e.confidence}%）")
            lines.append(f"- 摘要: {e.summary}")
            if e.evidence_summary:
                lines.append(f"- 证据: {e.evidence_summary}")
            lines.append("")

        lines.append("---\n请注意：以上为历史记忆，请结合本次检索的新证据独立判断。\n")
        return "\n".join(lines)
