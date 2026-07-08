"""
Qwen3.7-Plus Multimodal Client for Alibaba Cloud DashScope
"""
import os
import base64
import mimetypes
from openai import OpenAI, AsyncOpenAI
from typing import Optional, List, Dict, Any


class QwenMultimodalClient:
    """
    Multimodal client for Qwen3.7-Plus model
    Supports image, video, and audio analysis
    """
    
    def __init__(self, api_key: str = None, base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"):
        """
        Initialize Qwen multimodal client
        
        Args:
            api_key: DashScope API key
            base_url: API endpoint
        """
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        self.base_url = base_url
        self.model = "qwen3.7-plus"
        
        if not self.api_key:
            raise ValueError("DashScope API key is required")
        
        # Create synchronous and asynchronous clients
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.async_client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
    
    def _encode_file_to_base64(self, file_path: str) -> str:
        """Encode file to base64 string"""
        with open(file_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    
    def _get_mime_type(self, file_path: str) -> str:
        """Get MIME type from file extension"""
        mime_type, _ = mimetypes.guess_type(file_path)
        return mime_type or "application/octet-stream"
    
    def analyze_image(self, image_path: str, prompt: str = "描述这张图片的内容") -> str:
        """
        Analyze an image and describe its content
        
        Args:
            image_path: Path to image file
            prompt: Analysis prompt
            
        Returns:
            Text description of the image
        """
        try:
            base64_image = self._encode_file_to_base64(image_path)
            mime_type = self._get_mime_type(image_path)
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime_type};base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=2048,
                temperature=0.7
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            raise RuntimeError(f"Image analysis failed: {str(e)}")
    
    async def analyze_image_async(self, image_path: str, prompt: str = "描述这张图片的内容") -> str:
        """
        Async version of image analysis
        """
        try:
            base64_image = self._encode_file_to_base64(image_path)
            mime_type = self._get_mime_type(image_path)
            
            response = await self.async_client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime_type};base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=2048,
                temperature=0.7
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            raise RuntimeError(f"Image analysis failed: {str(e)}")
    
    def analyze_audio(self, audio_path: str, prompt: str = "转录并分析这段音频内容") -> str:
        """
        Analyze audio content (transcription + analysis)
        
        Args:
            audio_path: Path to audio file
            prompt: Analysis prompt
            
        Returns:
            Transcription and analysis result
        """
        try:
            base64_audio = self._encode_file_to_base64(audio_path)
            mime_type = self._get_mime_type(audio_path)
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "audio",
                                "audio": {
                                    "url": f"data:{mime_type};base64,{base64_audio}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=2048,
                temperature=0.7
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            raise RuntimeError(f"Audio analysis failed: {str(e)}")
    
    async def analyze_audio_async(self, audio_path: str, prompt: str = "转录并分析这段音频内容") -> str:
        """
        Async version of audio analysis
        """
        try:
            base64_audio = self._encode_file_to_base64(audio_path)
            mime_type = self._get_mime_type(audio_path)
            
            response = await self.async_client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "audio",
                                "audio": {
                                    "url": f"data:{mime_type};base64,{base64_audio}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=2048,
                temperature=0.7
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            raise RuntimeError(f"Audio analysis failed: {str(e)}")
    
    def analyze_video(self, video_path: str, prompt: str = "分析这段视频的内容") -> str:
        """
        Analyze video content
        
        Args:
            video_path: Path to video file
            prompt: Analysis prompt
            
        Returns:
            Analysis result
        """
        try:
            base64_video = self._encode_file_to_base64(video_path)
            mime_type = self._get_mime_type(video_path)
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "video",
                                "video": {
                                    "url": f"data:{mime_type};base64,{base64_video}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=2048,
                temperature=0.7
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            raise RuntimeError(f"Video analysis failed: {str(e)}")
    
    async def analyze_video_async(self, video_path: str, prompt: str = "分析这段视频的内容") -> str:
        """
        Async version of video analysis
        """
        try:
            base64_video = self._encode_file_to_base64(video_path)
            mime_type = self._get_mime_type(video_path)
            
            response = await self.async_client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "video",
                                "video": {
                                    "url": f"data:{mime_type};base64,{base64_video}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=2048,
                temperature=0.7
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            raise RuntimeError(f"Video analysis failed: {str(e)}")
    
    def chat(self, messages: List[Dict[str, Any]], max_tokens: int = 1024, temperature: float = 0.7) -> str:
        """
        Regular text chat with Qwen model
        
        Args:
            messages: List of message dicts with role and content
            max_tokens: Maximum tokens in response
            temperature: Creativity temperature
            
        Returns:
            Generated response
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            raise RuntimeError(f"Chat failed: {str(e)}")


# Singleton instance
_qwen_client = None


def get_qwen_client(api_key: str = None) -> QwenMultimodalClient:
    """
    Get or create Qwen client instance
    
    Args:
        api_key: DashScope API key
        
    Returns:
        QwenMultimodalClient instance
    """
    global _qwen_client
    
    if _qwen_client is None:
        _qwen_client = QwenMultimodalClient(api_key=api_key)
    
    return _qwen_client


# Example usage
if __name__ == "__main__":
    # Test with your API key
    client = QwenMultimodalClient(api_key="sk-9b26d3de84f34db7a7a0c08f895141a0")
    
    # Test text chat
    response = client.chat([{"role": "user", "content": "你好，介绍一下自己"}])
    print("Chat Response:", response)