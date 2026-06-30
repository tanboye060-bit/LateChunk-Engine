"""
LLM 服务封装
==============
统一管理大语言模型调用，支持 OpenAI 云端模型和 Ollama 本地模型切换。

配置方式:
    环境变量:
        OPENAI_API_KEY      — OpenAI API 密钥
        OPENAI_BASE_URL     — 自定义 API 地址（国内代理/本地模型）
        LLM_PROVIDER        — "openai" 或 "ollama"（默认 openai）
        LLM_MODEL           — 模型名称（默认 qwen-max）

    支持从 .env 文件自动加载配置。
"""

from __future__ import annotations
import os
import logging
from typing import Optional

# 自动加载 .env 文件（如果存在）
try:
    from dotenv import load_dotenv
    load_dotenv()  # 从项目根目录加载 .env
except ImportError:
    pass  # python-dotenv 未安装时跳过

logger = logging.getLogger(__name__)


class LLMService:
    """
    LLM 服务管理器

    支持两种模式:
        1. openai: 调用 OpenAI / 兼容接口的云端模型
        2. ollama: 调用本地 Ollama 部署的开源模型

    Parameters
    ----------
    provider : str
        服务商类型，"openai" 或 "ollama"
    model_name : str
        模型名称，如 "gpt-4o", "qwen2.5", "llama3"
    temperature : float
        生成温度，法律咨询建议低温度 (0.1-0.3)
    max_tokens : int
        最大输出 token 数
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ):
        self.provider = provider or os.environ.get("LLM_PROVIDER", "openai")
        self.model_name = model_name or os.environ.get("LLM_MODEL", "qwen-max")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._chat_model = None

    def get_chat_model(self):
        """
        获取 LangChain ChatModel 实例

        Returns
        -------
        BaseChatModel
            LangChain 兼容的聊天模型
        """
        if self._chat_model is not None:
            return self._chat_model

        if self.provider == "openai":
            self._chat_model = self._create_openai_model()
        elif self.provider == "ollama":
            self._chat_model = self._create_ollama_model()
        else:
            raise ValueError(f"不支持的 provider: {self.provider}")

        logger.info(
            f"[LLMService] 初始化完成 | provider={self.provider} | model={self.model_name}"
        )
        return self._chat_model

    def _create_openai_model(self):
        """创建 OpenAI 兼容模型"""
        from langchain_openai import ChatOpenAI

        api_key = os.environ.get("OPENAI_API_KEY", "sk-placeholder")
        base_url = os.environ.get("OPENAI_BASE_URL")

        kwargs = {
            "model": self.model_name,
            "api_key": api_key,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        if base_url:
            kwargs["base_url"] = base_url

        return ChatOpenAI(**kwargs)

    def _create_ollama_model(self):
        """创建 Ollama 本地模型"""
        try:
            from langchain_community.chat_models import ChatOllama
        except ImportError:
            raise ImportError(
                "Ollama 支持需要: pip install langchain-community"
            )

        return ChatOllama(
            model=self.model_name,
            temperature=self.temperature,
            num_predict=self.max_tokens,
        )

    # ─────────────────────────────────────────
    # 便捷调用方法
    # ─────────────────────────────────────────

    def invoke(self, prompt: str) -> str:
        """
        直接调用 LLM 生成回答

        Parameters
        ----------
        prompt : str
            完整提示文本

        Returns
        -------
        str
            LLM 生成的回答
        """
        model = self.get_chat_model()
        from langchain_core.messages import HumanMessage
        response = model.invoke([HumanMessage(content=prompt)])
        return response.content

    def invoke_with_context(self, system_prompt: str, user_message: str) -> str:
        """
        带系统提示的 LLM 调用

        Parameters
        ----------
        system_prompt : str
            系统角色提示
        user_message : str
            用户消息

        Returns
        -------
        str
            LLM 生成的回答
        """
        model = self.get_chat_model()
        from langchain_core.messages import SystemMessage, HumanMessage
        response = model.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message),
        ])
        return response.content

    # ─────────────────────────────────────────
    # 工厂方法
    # ─────────────────────────────────────────

    @classmethod
    def from_env(cls) -> "LLMService":
        """从环境变量创建 LLMService 实例"""
        return cls(
            provider=os.environ.get("LLM_PROVIDER", "openai"),
            model_name=os.environ.get("LLM_MODEL", "qwen-max"),
        )

    @classmethod
    def openai_model(
        cls,
        model_name: str = "gpt-4o",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> "LLMService":
        """快速创建 OpenAI 模型"""
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        if base_url:
            os.environ["OPENAI_BASE_URL"] = base_url
        return cls(provider="openai", model_name=model_name)

    @classmethod
    def ollama_model(cls, model_name: str = "qwen2.5") -> "LLMService":
        """快速创建 Ollama 本地模型"""
        return cls(provider="ollama", model_name=model_name)
