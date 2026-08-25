"""核心抽象：AgentConfig / AgentContext。

关键理念：Agent = AgentLoop 内核 + AgentConfig 配置。
主 Agent 与子 Agent 共用同一套内核，仅配置(工具集/提示/是否可派生)不同。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from ..types import Message


@dataclass
class AgentConfig:
    """一个 Agent 的完整配置——决定它是主脑还是某类子脑。"""
    name: str
    system_prompt: str
    allowed_tools: list[str]
    model: str = "deepseek-v4-pro-0813"
    max_iterations: int = 50
    enable_thinking: bool = True
    can_spawn_subagent: bool = True
    context_token_budget: int = 120_000
    termination_check: Optional[Callable[["AgentContext"], bool]] = None


@dataclass
class AgentContext:
    """一个 Agent 运行时的隔离上下文——每个 Agent 实例独占一份。

    上下文隔离三规则：
      - 独立窗口：每个 context 独占 messages
      - 入口注入不继承：子 context 不复制父的 messages
      - 出口精炼不倾倒：子 Agent 只回传结论(见 AgentLoop.run 返回值)
    """
    messages: list[Message] = field(default_factory=list)
    todos: list[dict] = field(default_factory=list)     # 仅主 Agent 使用
    parent: Optional["AgentContext"] = None             # 子 Agent 指向父
    depth: int = 0                                      # 派生深度，限制递归

    def add(self, msg: Message) -> None:
        self.messages.append(msg)
