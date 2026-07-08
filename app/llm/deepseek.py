"""
DeepSeek LLM Client Module
API key must be provided via environment variable DEEPSEEK_API_KEY or constructor argument.
No hardcoded keys.
"""
import logging
import openai
from typing import Optional, Dict, Any, List
import os

logger = logging.getLogger("scitruth.llm")


class DeepSeekClient:
    """
    Client for interacting with DeepSeek API
    """
    
    def __init__(self, api_key: str = None, base_url: str = "https://api.deepseek.com/v1"):
        """
        Initialize DeepSeek client
        
        Args:
            api_key: DeepSeek API key (read from DEEPSEEK_API_KEY env var if not provided)
            base_url: DeepSeek API endpoint
        """
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.base_url = base_url
        
        if not self.api_key:
            raise ValueError("DeepSeek API key is required. Set DEEPSEEK_API_KEY environment variable or pass api_key argument.")
        
        # Configure OpenAI-compatible client
        self.client = openai.AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        logger.info("DeepSeek client initialized (base_url=%s)", self.base_url)
    
    async def generate(self, prompt: str, model: str = "deepseek-chat", 
                      max_tokens: int = 1024, temperature: float = 0.7) -> str:
        """
        Generate response from DeepSeek model
        
        Args:
            prompt: Input prompt
            model: Model name
            max_tokens: Maximum tokens in response
            temperature: Creativity temperature
            
        Returns:
            Generated response text
        """
        try:
            response = await self.client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一个科学事实核查助手。基于提供的证据，对用户的说法进行分析和判断。"
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error("DeepSeek API error: %s", str(e))
            raise RuntimeError(f"DeepSeek API error: {str(e)}")
    
    async def rag_generate(self, context: str, question: str, 
                          model: str = "deepseek-chat") -> str:
        """
        Generate RAG-enhanced response
        """
        prompt = f"""
基于以下证据，回答用户的问题：

【证据】
{context}

【问题】
{question}

请根据以上证据，给出准确的回答。如果证据不足，请说明。
"""
        
        return await self.generate(prompt, model=model)


# Singleton instance
_deepseek_client = None


def get_deepseek_client(api_key: str = None) -> DeepSeekClient:
    """
    Get or create DeepSeek client instance
    """
    global _deepseek_client
    
    if _deepseek_client is None:
        _deepseek_client = DeepSeekClient(api_key=api_key)
    
    return _deepseek_client