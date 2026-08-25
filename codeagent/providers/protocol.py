"""function-calling 协议归一与流式累积。

把各后端 tool_calls 的字段差异（arguments 是字符串还是对象、id 是否缺失、
流式分片如何拼装）统一消化，产出上层唯一认识的 ToolCall / LLMResponse。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from ..types import LLMResponse, ToolCall


def _parse_arguments(raw: Any) -> dict[str, Any]:
    """把 arguments 归一为 dict：JSON 字符串→解析，已是 dict→原样，失败→空。"""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def parse_tool_calls(raw_tcs: Optional[list]) -> list[ToolCall]:
    """整块（非流式）解析 tool_calls 为统一 ToolCall 列表。

    - arguments 统一 json.loads
    - id 缺失时补 call_{index}，保证与 tool 结果配对可回填
    """
    result: list[ToolCall] = []
    for i, tc in enumerate(raw_tcs or []):
        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
        tc_id = (tc.get("id") if isinstance(tc, dict) else None) or f"call_{i}"
        result.append(
            ToolCall(
                id=tc_id,
                name=fn.get("name", "") if isinstance(fn, dict) else "",
                arguments=_parse_arguments(fn.get("arguments", "{}") if isinstance(fn, dict) else "{}"),
            )
        )
    return result


@dataclass
class StreamChunk:
    """流式增量。kind: reasoning / content / tool_call / done。

    - reasoning/content：text 为本次增量文本
    - tool_call：本次收到的工具调用分片（index/name?/args 片段）
    - done：流结束，response 为累积后的完整 LLMResponse
    """
    kind: str
    text: str = ""
    index: int = 0
    name: Optional[str] = None
    args_delta: str = ""
    response: Optional[LLMResponse] = None


@dataclass
class _PartialToolCall:
    id: Optional[str] = None
    name: str = ""
    args_buf: str = ""


@dataclass
class StreamAccumulator:
    """累积流式分片，收尾整合为完整 LLMResponse。

    典型用法：
        acc = StreamAccumulator()
        for delta in provider_stream():
            chunk = acc.add_delta(...)   # 得到可实时消费的 StreamChunk
            yield chunk
        yield acc.finish(finish_reason)  # done chunk，携带完整 LLMResponse
    """
    content: str = ""
    reasoning: str = ""
    _tool_calls: dict[int, _PartialToolCall] = field(default_factory=dict)
    _order: list[int] = field(default_factory=list)

    def add_content(self, text: str) -> StreamChunk:
        self.content += text
        return StreamChunk(kind="content", text=text)

    def add_reasoning(self, text: str) -> StreamChunk:
        self.reasoning += text
        return StreamChunk(kind="reasoning", text=text)

    def add_tool_call_delta(
        self,
        index: int,
        *,
        tc_id: Optional[str] = None,
        name: Optional[str] = None,
        args_delta: str = "",
    ) -> StreamChunk:
        """按 index 累积一个工具调用分片。name 常在首片给出，args 跨多片追加。"""
        part = self._tool_calls.get(index)
        if part is None:
            part = _PartialToolCall()
            self._tool_calls[index] = part
            self._order.append(index)
        if tc_id:
            part.id = tc_id
        if name:
            part.name = name
        if args_delta:
            part.args_buf += args_delta
        return StreamChunk(
            kind="tool_call", index=index, name=name, args_delta=args_delta
        )

    def build_tool_calls(self) -> list[ToolCall]:
        """把累积的分片整合为完整 ToolCall 列表（arguments 整体 json.loads）。"""
        calls: list[ToolCall] = []
        for pos, idx in enumerate(self._order):
            part = self._tool_calls[idx]
            calls.append(
                ToolCall(
                    id=part.id or f"call_{pos}",
                    name=part.name,
                    arguments=_parse_arguments(part.args_buf or "{}"),
                )
            )
        return calls

    def finish(self, finish_reason: str = "stop", raw: Any = None) -> StreamChunk:
        """收尾：产出携带完整 LLMResponse 的 done chunk。"""
        tool_calls = self.build_tool_calls()
        resp = LLMResponse(
            content=self.content,
            reasoning=self.reasoning or None,
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else finish_reason,
            raw=raw,
        )
        return StreamChunk(kind="done", response=resp)
