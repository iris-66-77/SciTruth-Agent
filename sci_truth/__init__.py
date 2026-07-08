"""
SciTruth — 基于学术证据的谣言鉴别 Agent 框架
=============================================

清晰的分层架构：
  sci_truth/core/      — 核心框架层（Agent 基类、LLM 接口、消息系统、配置、异常）
  sci_truth/agents/    — Agent 实现层（Simple、ReAct、Reflection、PlanSolve）
  sci_truth/tools/     — 工具系统层（工具基类、注册中心、工具链、异步执行器、内置工具）
  sci_truth/models/    — 数据模型层（证据、验证结果、贝叶斯置信度）
  sci_truth/utils/     — 工具函数层
  sci_truth/api/       — API 层（FastAPI 路由）

范式支持：
  - Simple     — 一次性直接验证
  - ReAct      — Thought → Action → Observation 动态循环
  - Reflection — 自我审查 + 迭代修正
  - PlanSolve  — 先规划再执行（兼容旧版）

参考架构：hello-agents 分层模式
"""
