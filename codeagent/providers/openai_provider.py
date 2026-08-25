"""OpenAI 兼容 Provider 适配。

覆盖 OpenAI 官方以及一切「OpenAI 兼容」端点（本地 vLLM / Ollama / DeepSeek 等）。
依赖 openai SDK（可选安装）。未安装时在 chat/stream_chat 调用时报清晰错误，
不影响 MockProvider 的离线流程。

特性：
  - chat：整块补全，tool_calls 经 protocol.parse_tool_calls 归一
  - stream_chat：真流式，逐 delta 用 StreamAccumulator 累积（含分片 tool_calls）
  - 错误分类 + 指数退避重试（errors.retry_call）
"""
from __future__ import annotations

import os
from typing import Any, Iterator

from ..types import LLMResponse, Message
from .base import LLMProvider
from .errors import error_from_status, retry_call
from .protocol import StreamAccumulator, StreamChunk, parse_tool_calls


class OpenAIProvider(LLMProvider):
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        max_retries: int = 2,
        base_delay: float = 0.5,
        retry_factor: float = 2.0,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.retry_factor = retry_factor
        self._client = None

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI  # noqa: WPS433
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "未安装 openai SDK，请先 `pip install openai`，"
                "或改用 MockProvider 进行本地验证。"
            ) from e
        if not self.api_key:
            raise RuntimeError("缺少 OPENAI_API_KEY，无法调用真实 API。")
        kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self._client = OpenAI(**kwargs)
        return self._client

    def _build_kwargs(
        self,
        messages: list[Message],
        model: str,
        tools: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [m.to_provider_dict() for m in messages],
        }
        if tools:
            kwargs["tools"] = tools
        return kwargs

    def chat(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
    ) -> LLMResponse:
        client = self._ensure_client()
        kwargs = self._build_kwargs(messages, model, tools)

        def _once() -> LLMResponse:
            try:
                resp = client.chat.completions.create(**kwargs)
            except Exception as e:  # noqa: BLE001
                # openai SDK 的异常常带 status_code；能拿到就精确分类
                status = getattr(e, "status_code", None)
                if isinstance(status, int):
                    raise error_from_status(status, str(e)) from e
                raise  # 无状态码：交由 retry_call 按可重试处理
            return self._parse(resp)                                                                                                                    

        return retry_call(
            _once,
            max_retries=self.max_retries,
            base_delay=self.base_delay,
            factor=self.retry_factor,
        )

    def stream_chat(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
    ) -> Iterator[StreamChunk]:
        client = self._ensure_client()
        kwargs = self._build_kwargs(messages, model, tools)
        kwargs["stream"] = True

        stream = client.chat.completions.create(**kwargs)
        acc = StreamAccumulator()
        finish_reason = "stop"
        for event in stream:
            choice = event.choices[0]
            delta = choice.delta
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                yield acc.add_reasoning(reasoning)
            if getattr(delta, "content", None):
                yield acc.add_content(delta.content)
            for tc in (getattr(delta, "tool_calls", None) or []):
                fn = getattr(tc, "function", None)
                yield acc.add_tool_call_delta(
                    getattr(tc, "index", 0),
                    tc_id=getattr(tc, "id", None),
                    name=getattr(fn, "name", None) if fn else None,
                    args_delta=(getattr(fn, "arguments", "") or "") if fn else "",
                )
            if getattr(choice, "finish_reason", None):
                finish_reason = choice.finish_reason
        yield acc.finish(finish_reason)

    @staticmethod
    def _parse(resp: Any) -> LLMResponse:
        choice = resp.choices[0]
        msg = choice.message
        content = getattr(msg, "content", "") or ""
        reasoning = getattr(msg, "reasoning_content", None)
        finish = getattr(choice, "finish_reason", "stop") or "stop"

        raw_tcs = []
        for tc in (getattr(msg, "tool_calls", None) or []):
            fn = getattr(tc, "function", None)
            raw_tcs.append(
                {
                    "id": getattr(tc, "id", None),
                    "function": {
                        "name": getattr(fn, "name", "") if fn else "",
                        "arguments": getattr(fn, "arguments", "{}") if fn else "{}",
                    },
                }
            )
        tool_calls = parse_tool_calls(raw_tcs)
        return LLMResponse(
            content=content,
            reasoning=reasoning,
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else finish,
            raw=resp,
        )
