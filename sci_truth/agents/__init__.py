"""
sci_truth.agents — Agent 实现层
================================
四种 Agent 范式实现：
  - SimpleAgent       — 一次性验证
  - ReActAgent        — Thought→Action→Observation 循环
  - ReflectionAgent   — 自我审查 + 迭代修正
  - PlanSolveAgent    — 先规划再执行
"""
from .simple_agent import SimpleAgent, get_simple_agent
from .react_agent import ReActAgent
from .reflection_agent import ReflectionAgent
from .plan_solve_agent import PlanSolveAgent

__all__ = [
    "SimpleAgent",
    "get_simple_agent",
    "ReActAgent",
    "ReflectionAgent",
    "PlanSolveAgent",
]
