"""LLM Provider 层统一接口。

抽象 Provider（端口），屏蔽各厂商差异；上层只依赖此接口，可热插拔模型。

stream_chat 为可选流式接口；不支持真流式的后端由此处默认实现
「伪流式」降级（先整块 chat，再拆成 StreamChunk 吐出），使上层统一。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterator

from ..types import LLMResponse, Message
from .protocol import StreamChunk


class LLMProvider(ABC):
    """统一 LLM 调用接口（端口）。"""

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
    ) -> LLMResponse:
        """一次对话补全（整块返回）。tools 为 function-calling schema 列表。"""
        raise NotImplementedError

    def stream_chat(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
    ) -> Iterator[StreamChunk]:
        """流式补全（默认降级实现）。

        不支持真流式的后端沿用此默认：先整块拿到结果，再拆成 reasoning/content/done
        三段 StreamChunk 吐出，保证上层无论后端是否真流式，消费代码只有一份。
        真流式后端应覆盖本方法，边收 SSE delta 边 yield。
        """
        resp = self.chat(
            messages, model=model, tools=tools, enable_thinking=enable_thinking
        )
        if resp.reasoning:
            yield StreamChunk(kind="reasoning", text=resp.reasoning)
        if resp.content:
            yield StreamChunk(kind="content", text=resp.content)
        yield StreamChunk(kind="done", response=resp)
