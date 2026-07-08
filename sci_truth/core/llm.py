"""
sci_truth.core.llm — 统一 LLM 接口
===================================
抽象 LLM 调用，支持多种后端（DeepSeek、Qwen 等）。
通过 BaseLLM 抽象使 Agent 不依赖具体 LLM 实现。
"""
from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any
import logging

from .config import get_settings
from .message import Message

logger = logging.getLogger("sci_truth.llm")


# ── LLM 基类 ──

class BaseLLM(ABC):
    """LLM 统一抽象接口"""

    model: str
    temperature: float

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        max_tokens: int = 2048,
    ) -> str:
        """生成回复"""
        ...

    @abstractmethod
    async def chat(
        self,
        messages: List[Message],
        *,
        temperature: Optional[float] = None,
        max_tokens: int = 2048,
    ) -> str:
        """多轮对话"""
        ...

    @abstractmethod
    async def generate_stream(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        max_tokens: int = 2048,
    ):
        """流式生成"""
        ...


# ── DeepSeek 实现 ──

class DeepSeekLLM(BaseLLM):
    """DeepSeek 大模型客户端（OpenAI 兼容 API）"""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        temperature: float = 0.7,
    ):
        settings = get_settings()
        self._api_key = api_key or settings.deepseek_api_key
        self._base_url = base_url or settings.deepseek_base_url
        self.model = model or settings.deepseek_model
        self.temperature = temperature

        if not self._api_key:
            logger.warning("DEEPSEEK_API_KEY 未设置，LLM 功能不可用")

        self._client = None

    @property
    def _ready(self) -> bool:
        return bool(self._api_key)

    async def _ensure_client(self):
        if self._client is None and self._ready:
            import openai
            self._client = openai.AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
            )
        return self._client

    # ── 生成 ──

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        max_tokens: int = 2048,
    ) -> str:
        if not self._ready:
            raise RuntimeError("LLM 不可用：DEEPSEEK_API_KEY 未设置")

        client = await self._ensure_client()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        t = temperature if temperature is not None else self.temperature

        try:
            response = await client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=t,
                stream=False,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error("DeepSeek API 调用失败: %s", e)
            raise

    # ── 多轮对话 ──

    async def chat(
        self,
        messages: List[Message],
        *,
        temperature: Optional[float] = None,
        max_tokens: int = 2048,
    ) -> str:
        if not self._ready:
            raise RuntimeError("LLM 不可用：DEEPSEEK_API_KEY 未设置")

        client = await self._ensure_client()
        openai_messages = [m.to_openai() for m in messages]
        t = temperature if temperature is not None else self.temperature

        try:
            response = await client.chat.completions.create(
                model=self.model,
                messages=openai_messages,
                max_tokens=max_tokens,
                temperature=t,
                stream=False,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error("DeepSeek 多轮对话失败: %s", e)
            raise

    # ── 流式生成 ──

    async def generate_stream(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        max_tokens: int = 2048,
    ):
        if not self._ready:
            yield "LLM 不可用"
            return

        client = await self._ensure_client()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        t = temperature if temperature is not None else self.temperature

        try:
            stream = await client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=t,
                stream=True,
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error("DeepSeek 流式生成失败: %s", e)
            yield ""


# ── 工厂函数 ──

_llm_instance: Optional[BaseLLM] = None


def get_llm() -> DeepSeekLLM:
    """获取全局 LLM 单例"""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = DeepSeekLLM()
    return _llm_instance
