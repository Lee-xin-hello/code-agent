from .base import LLMProvider
from .errors import (
    FatalError,
    ProviderError,
    RetryableError,
    classify_status,
    retry_call,
)
from .mock_provider import MockProvider
from .protocol import StreamAccumulator, StreamChunk, parse_tool_calls
from .tokenizer import (
    ApproxTokenCounter,
    TiktokenCounter,
    TokenCounter,
    get_token_counter,
)

__all__ = [
    "LLMProvider",
    "MockProvider",
    # 协议归一 / 流式
    "StreamChunk",
    "StreamAccumulator",
    "parse_tool_calls",
    # 错误分类 / 重试
    "ProviderError",
    "RetryableError",
    "FatalError",
    "classify_status",
    "retry_call",
    # tokenizer
    "TokenCounter",
    "ApproxTokenCounter",
    "TiktokenCounter",
    "get_token_counter",
    # 真实后端（延迟导入）
    "DashScopeProvider",
    "OpenAIProvider",
]


# 真实后端依赖可选 SDK，延迟导入避免未安装时报错
def __getattr__(name):  # noqa: D401
    if name == "DashScopeProvider":
        from .dashscope_provider import DashScopeProvider

        return DashScopeProvider
    if name == "OpenAIProvider":
        from .openai_provider import OpenAIProvider

        return OpenAIProvider
    raise AttributeError(name)
