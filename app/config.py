"""
SciTruth Agent — 配置管理
使用 pydantic Settings 从环境变量读取配置，不硬编码任何密钥
"""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """应用配置，从环境变量读取"""
    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "case_sensitive": False}

    # ── DeepSeek LLM ──
    deepseek_api_key: str = ""                # DEEPSEEK_API_KEY
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"

    # ── Qwen 多模态 ──
    qwen_api_key: str = ""                    # QWEN_API_KEY

    # ── 数据库 ──
    database_path: str = "rumor_radar.db"

    # ── 日志 ──
    log_level: str = "INFO"                   # LOG_LEVEL

    # ── Agent ──
    max_reflection_iterations: int = 3
    max_evidence_per_source: int = 12


# 全局单例
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """获取全局配置单例"""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
