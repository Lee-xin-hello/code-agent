"""DashScope / DeepSeek 真实 Provider 适配。

用法示例：
    provider = DashScopeProvider()  # 读 DASHSCOPE_API_KEY 环境变量
    resp = provider.chat(messages, model="deepseek-v4-pro-0813")

依赖 dashscope SDK（可选安装）。未安装时构造会抛出清晰错误，不影响 mock 流程。
处理要点：
  - 自定义 base_http_api_url
  - result_format="message"
  - enable_thinking=True 时读取 reasoning_content(思考过程)
  - tool_calls 解析归一（protocol.parse_tool_calls）
  - 错误分类 + 指数退避重试（errors.retry_call）
"""
from __future__ import annotations

import os
from typing import Any

from ..types import LLMResponse, Message, Usage
from .base import LLMProvider
from .errors import error_from_status, retry_call
from .protocol import parse_tool_calls

DEFAULT_BASE_URL = "https://ws-ysnbbjsrj76v0g0u.cn-beijing.maas.aliyuncs.com/api/v1"


class DashScopeProvider(LLMProvider):
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        max_retries: int = 2,
        base_delay: float = 0.5,
        retry_factor: float = 2.0,
    ) -> None:
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        self.base_url = base_url
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.retry_factor = retry_factor

    def _ensure_sdk(self):
        try:
            import dashscope  # noqa: WPS433
            from dashscope import Generation  # noqa: WPS433
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "未安装 dashscope SDK，请先 `pip install dashscope`，"
                "或改用 MockProvider 进行本地验证。"
            ) from e
        dashscope.base_http_api_url = self.base_url
        return Generation

    def chat(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
    ) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError("缺少 DASHSCOPE_API_KEY，无法调用真实 API。")
        Generation = self._ensure_sdk()
        payload_msgs = [m.to_provider_dict() for m in messages]

        def _once() -> LLMResponse:
            kwargs: dict[str, Any] = dict(
                api_key=self.api_key,
                model=model,
                messages=payload_msgs,
                result_format="message",
                enable_thinking=enable_thinking,
            )
            if tools:
                kwargs["tools"] = tools
            resp = Generation.call(**kwargs)
            if resp.status_code != 200:
                # 交给错误分类：致命(4xx)不重试，可重试(429/5xx)退避重试
                raise error_from_status(
                    resp.status_code,
                    f"code={getattr(resp, 'code', '')} msg={getattr(resp, 'message', '')}",
                )
            return self._parse(resp)

        # 统一重试引擎（分类 + 指数退避 + 抖动）
        return retry_call(
            _once,
            max_retries=self.max_retries,
            base_delay=self.base_delay,
            factor=self.retry_factor,
        )

    @staticmethod
    def _parse(resp: Any) -> LLMResponse:
        msg = resp.output.choices[0].message
        content = getattr(msg, "content", "") or ""
        reasoning = getattr(msg, "reasoning_content", None)
        finish = getattr(resp.output.choices[0], "finish_reason", "stop") or "stop"

        tool_calls = parse_tool_calls(getattr(msg, "tool_calls", None))
        return LLMResponse(
            content=content,
            reasoning=reasoning,
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else finish,
            usage=DashScopeProvider._parse_usage(resp),
            raw=resp,
        )

    @staticmethod
    def _parse_usage(resp: Any) -> Usage:
        """从响应中归一化 token 用量（DashScope 字段名兼容 input/output/total）。"""
        u = getattr(resp, "usage", None)
        if u is None:
            return Usage()

        def _pick(*names: str) -> int:
            for n in names:
                v = getattr(u, n, None)
                if v is None and isinstance(u, dict):
                    v = u.get(n)
                if isinstance(v, (int, float)):
                    return int(v)
            return 0

        prompt = _pick("input_tokens", "prompt_tokens")
        completion = _pick("output_tokens", "completion_tokens")
        total = _pick("total_tokens")
        if total == 0:
            total = prompt + completion
        return Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)
