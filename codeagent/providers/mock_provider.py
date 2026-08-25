"""Mock Provider：用脚本化的响应驱动 ReAct 循环，用于测试与离线 demo。

它不调用任何网络。通过一个『响应脚本』(scripts)按 Agent 名称提供预设的
LLMResponse 序列，从而可确定性地验证编排流程（含 task 派生）。
"""
from __future__ import annotations

from typing import Any, Callable

from ..types import LLMResponse, Message
from .base import LLMProvider


class MockProvider(LLMProvider):
    """按 (agent_name) 提供预设响应队列。

    scripts: dict[str, list[LLMResponse | Callable]]
      key 为 AgentConfig.name（如 'orchestrator' / 'explorer'）
      value 为该 Agent 每次 chat 依次返回的响应；元素可为 LLMResponse，
      或 Callable(messages)->LLMResponse 以便根据上下文动态返回。
    """

    def __init__(self, scripts: dict[str, list[Any]] | None = None) -> None:
        self.scripts = scripts or {}
        self._cursors: dict[str, int] = {}
        self.calls: list[dict[str, Any]] = []  # 记录调用，便于断言

    def chat(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
    ) -> LLMResponse:
        # 通过 system 消息里的 agent 名标识区分主/子 Agent 脚本
        agent_name = _detect_agent(messages)
        self.calls.append({"agent": agent_name, "model": model, "n_msgs": len(messages)})
        queue = self.scripts.get(agent_name, [])
        idx = self._cursors.get(agent_name, 0)
        if idx >= len(queue):
            # 脚本耗尽则给一个收尾响应，避免死循环
            return LLMResponse(content="（mock 脚本结束）", finish_reason="stop")
        item = queue[idx]
        self._cursors[agent_name] = idx + 1
        if isinstance(item, LLMResponse):
            return item
        if callable(item):
            return item(messages)
        raise TypeError(f"不支持的 mock 脚本项类型：{type(item)}")


def _detect_agent(messages: list[Message]) -> str:
    for m in messages:
        if m.role == "system" and m.name:
            return m.name
    # 回退：用 system 内容中的标记
    for m in messages:
        if m.role == "system" and m.content.startswith("[AGENT:"):
            return m.content.split("]", 1)[0][len("[AGENT:") :]
    return "unknown"
