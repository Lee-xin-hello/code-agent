"""基础数据类型：消息、工具调用、Provider 返回结果。

这些类型是各层之间流转的『数据契约』，独立于任何具体 Provider 或工具实现。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ToolCall:
    """模型发起的一次工具调用请求。"""
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    """统一的对话消息。role: system / user / assistant / tool。

    - assistant 消息可能带 tool_calls（模型要求调用工具）和 reasoning（思考过程）
    - tool 消息是工具执行结果，需带 tool_call_id 对应回去
    """
    role: str
    content: str = ""
    reasoning: Optional[str] = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    name: Optional[str] = None  # tool 消息里对应的工具名

    def to_provider_dict(self) -> dict[str, Any]:
        """转换成 provider(OpenAI/DashScope 兼容) 需要的 messages 元素。"""
        d: dict[str, Any] = {"role": self.role}
        # 即使 content 为空也保留字段，兼容多数后端
        d["content"] = self.content or ""
        if self.tool_calls:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": _dumps(tc.arguments)},
                }
                for tc in self.tool_calls
            ]
        if self.tool_call_id is not None:
            d["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            d["name"] = self.name
        return d


@dataclass
class Usage:
    """一次 LLM 调用的 token 用量（用于 trace / 成本核算）。

    字段与 OpenAI/DashScope 的 usage 归一：prompt/completion/total。
    数值缺失时为 0（多数后端会回传，mock 默认 0）。
    """
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class LLMResponse:
    """Provider 一次调用的归一化返回。"""
    content: str = ""
    reasoning: Optional[str] = None          # 思考过程(reasoning_content)
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"              # stop / tool_calls / length ...
    usage: Optional["Usage"] = None          # token 用量（供 trace/成本核算）
    raw: Any = None                          # 原始响应，便于调试

    @property
    def wants_tool(self) -> bool:
        return bool(self.tool_calls)


@dataclass
class ToolResult:
    """工具执行结果。"""
    content: str
    is_error: bool = False


def _dumps(obj: Any) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False)
