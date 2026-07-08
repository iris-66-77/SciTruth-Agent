"""
sci_truth.core.config — 配置管理
=================================
基于 pydantic Settings 从环境变量/.env 文件读取所有配置。
不硬编码任何密钥，完全由环境驱动。
"""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """SciTruth 全局配置"""

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }

    # ── LLM 配置 ──
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"

    qwen_api_key: str = ""
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # ── 数据库 ──
    database_path: str = "rumor_radar.db"

    # ── 日志 ──
    log_level: str = "INFO"
    log_format: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

    # ── Agent ──
    max_reflection_iterations: int = 3
    max_evidence_per_source: int = 12
    evidence_relevance_threshold: float = 0.05
    default_temperature: float = 0.7

    # ── 服务 ──
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def deepseek_available(self) -> bool:
        return bool(self.deepseek_api_key)

    @property
    def qwen_available(self) -> bool:
        return bool(self.qwen_api_key)


# ── 全局单例 ──

_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """获取全局配置单例"""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reload_settings() -> Settings:
    """强制重新加载配置"""
    global _settings
    _settings = Settings()
    return _settings
