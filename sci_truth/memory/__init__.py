"""
sci_truth.memory — 记忆系统
============================
为 Agent 提供短期和长期记忆能力。

快速开始：
    from sci_truth.memory import MemoryManager
    mm = MemoryManager()
    mm.initialize()

    # 存储
    mm.store(claim, verification_result_dict)

    # 检索
    results = mm.retrieve("鲸鱼有陆地祖先吗")
"""
from .models import MemoryEntry, RetrievalResult, MemoryStats
from .storage import MemoryStorage
from .retriever import MemoryRetriever
from .manager import MemoryManager

__all__ = [
    "MemoryEntry",
    "RetrievalResult",
    "MemoryStats",
    "MemoryStorage",
    "MemoryRetriever",
    "MemoryManager",
]
