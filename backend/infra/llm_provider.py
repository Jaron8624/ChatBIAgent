"""
LLM Provider 工厂 — 可选的 catpaw-cli 大模型接入
================================================================

用法（替换原有 ChatOpenAI 创建点）：

    from infra.llm_provider import create_chat_model
    model = create_chat_model(model_name=os.getenv("AGENT_BASE_MODEL", "qwen-plus"))

环境变量：

    LLM_PROVIDER=dashscope   （默认）走 DashScope/OpenAI 兼容接口，行为与改造前完全一致
    LLM_PROVIDER=catpawcli   走本地 catpaw-cli-proxy 中转站（OpenAI 兼容）

    CATPAW_PROXY_URL     中转站地址（默认 http://127.0.0.1:18766/v1）
    CATPAW_PROXY_APIKEY  中转站访问密钥（默认 sk-catpawcli-local）

catpaw-cli 中转站是独立项目（../catpaw-cli-proxy/），先启动再使用：

    cd ../catpaw-cli-proxy && python catpaw_cli_proxy.py

【删除说明】
catpaw-cli 接入的侵入点只有两处：
1. 本文件 —— 删除后把 create_chat_model(...) 调用改回 ChatOpenAI(...)；
2. 独立项目 ../catpaw-cli-proxy/ —— 整个目录直接删除。
================================================================
"""

import logging
import math
import os
from typing import Optional

logger = logging.getLogger(__name__)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "dashscope").lower()

_CATPAWCLI_WARNED = False


def create_chat_model(model_name: Optional[str] = None, temperature: float = 0.3, **kwargs):
    from infra.model_route import Route

    # The route owns retries and usage reservation. Prevent invisible SDK
    # retries from multiplying attempts behind the shared circuit/budget.
    kwargs["max_retries"] = 0
    if "timeout" not in kwargs and "request_timeout" not in kwargs:
        timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "90"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("LLM_REQUEST_TIMEOUT must be finite and positive")
        kwargs["timeout"] = timeout
    primary = _build(model_name, temperature, **kwargs)
    fallback = os.getenv("AGENT_FALLBACK_MODEL", "").strip()
    endpoint = os.getenv("AGENT_FALLBACK_BASE_URL", "").strip()
    fallback_key = os.getenv("AGENT_FALLBACK_API_KEY", "").strip()
    spare = None
    if endpoint and (not fallback or not fallback_key):
        raise ValueError("fallback endpoint requires an explicit model and credential")
    if fallback and (fallback != primary.model_name or endpoint or fallback_key):
        spare = _build(fallback, temperature, _fallback_url=endpoint or None,
                       _fallback_key=fallback_key or None, **kwargs)
    return Route(primary, spare)


def _build(model_name: Optional[str] = None,
           temperature: float = 0.3,
           *, _fallback_url: str | None = None,
           _fallback_key: str | None = None, **kwargs):
    """统一的大模型创建入口。

    LLM_PROVIDER=catpawcli 时返回指向本地 catpaw-cli-proxy 中转站的
    ChatOpenAI（OpenAI 兼容，中转站未启动会在调用时报连接错误）；
    否则返回原来的 ChatOpenAI（DashScope / OpenAI 兼容接口）。
    """
    global _CATPAWCLI_WARNED
    from langchain_openai import ChatOpenAI
    from infra.llm_usage import UsageCallback

    # Custom OpenAI-compatible base URLs otherwise often omit streamed usage.
    # Unsupported providers can disable this explicitly; missing usage stays unknown.
    kwargs.setdefault("stream_usage", os.getenv("LLM_STREAM_USAGE", "true").lower() in {"1", "true", "yes"})

    configured_callbacks = kwargs.pop("callbacks", None) or []
    callbacks = list(configured_callbacks)
    if not any(isinstance(item, UsageCallback) for item in callbacks):
        callbacks.append(UsageCallback())

    if LLM_PROVIDER == "catpawcli":
        base_url = _fallback_url or os.getenv("CATPAW_PROXY_URL", "http://127.0.0.1:18766/v1")
        api_key = _fallback_key or os.getenv("CATPAW_PROXY_APIKEY", "sk-catpawcli-local")
        if not _CATPAWCLI_WARNED:
            logger.info(f"[llm_provider] LLM_PROVIDER=catpawcli，"
                        f"走本地中转站 {base_url}")
            _CATPAWCLI_WARNED = True
        return ChatOpenAI(
            model=model_name or "catpaw",
            openai_api_key=api_key,
            openai_api_base=base_url,
            temperature=temperature,
            callbacks=callbacks,
            **{k: v for k, v in kwargs.items() if v is not None},
        )

    return ChatOpenAI(
        model=model_name or os.getenv("AGENT_BASE_MODEL", "qwen-plus"),
        openai_api_key=_fallback_key or os.getenv("DASHSCOPE_API_KEY"),
        openai_api_base=_fallback_url or os.getenv("BASE_URL"),
        temperature=temperature,
        callbacks=callbacks,
        **{k: v for k, v in kwargs.items() if v is not None},
    )
