"""编排层：Orchestrator（主 Agent）+ 子 Agent 派生。

主 Agent 常驻，跑 ReAct 主循环；通过 task 工具按需派生独立上下文的子 Agent，
子 Agent 只回传精炼结论（出口精炼、不倾倒），实现上下文隔离。
"""
from __future__ import annotations

from typing import Callable, Optional

from ..context.manager import ContextManager
from ..context.memory import MemoryStore
from ..core.config import AgentConfig, AgentContext
from ..core.loop import AgentLoop
from ..infra.permissions import PermissionManager
from ..infra.tracing import JsonlTracer, new_run_id
from ..providers.base import LLMProvider
from ..tools.base import ToolRegistry
from ..types import Message
from .roles import SUBAGENT_TEMPLATES


class Orchestrator:
    def __init__(
        self,
        config: AgentConfig,
        provider: LLMProvider,
        registry: ToolRegistry,
        ctx_mgr: Optional[ContextManager] = None,
        *,
        workdir: str = ".",
        on_event: Optional[Callable[[str, dict], None]] = None,
        permissions: Optional[PermissionManager] = None,
        memory: Optional[MemoryStore] = None,
        sandbox_runner=None,
    ) -> None:
        self.config = config
        self.provider = provider
        self.registry = registry
        self.ctx_mgr = ctx_mgr or ContextManager(config.context_token_budget)
        self.workdir = workdir
        self.on_event = on_event
        self.permissions = permissions or PermissionManager()
        # 主/子 Agent 共享同一外部记忆（跨子任务沉淀知识）
        self.memory = memory
        # 代码验证的隔离执行后端，主/子 Agent 共享
        self.sandbox_runner = sandbox_runner
        self.context = AgentContext(depth=0)
        # trace：当前运行 id（run() 时刷新）；主/子 Agent 共享同一 run_id 串联整棵轨迹
        self.run_id: Optional[str] = None
        # 主 Agent 的 loop 持有 spawn 回调，使 task 工具能派生子 Agent
        self.loop = AgentLoop(
            config, provider, registry, self.ctx_mgr,
            workdir=workdir, spawn=self._spawn_subagent, on_event=on_event,
            permissions=self.permissions, memory=self.memory,
            sandbox_runner=self.sandbox_runner,
        )

    def run(self, user_input: str) -> str:
        """处理一轮用户输入，跑 ReAct 主循环直到任务完成。"""
        # trace：每次运行生成新 run_id，串联本次全部事件（主/子 Agent 共享）。
        # 若 on_event 是 JsonlTracer，则同步切换其落盘文件到新 run_id。
        self.run_id = new_run_id()
        self.loop.run_id = self.run_id
        if isinstance(self.on_event, JsonlTracer):
            self.on_event.start_run(self.run_id)
        self.context.add(Message(role="user", content=user_input))
        return self.loop.run(self.context)

    # ---- 子 Agent 派生（供 task 工具通过 ToolContext.spawn 调用） ----
    def _spawn_subagent(self, role: str, task_desc: str, expected_output: str = "") -> str:
        if role not in SUBAGENT_TEMPLATES:
            raise ValueError(f"未知子 Agent 角色：{role}")
        if not self.config.can_spawn_subagent:
            raise RuntimeError("当前 Agent 不允许派生子 Agent")

        sub_config: AgentConfig = SUBAGENT_TEMPLATES[role]
        # 入口注入、不继承：子上下文全新，只放入自包含的任务描述
        sub_ctx = AgentContext(parent=self.context, depth=self.context.depth + 1)
        injected = task_desc
        if expected_output:
            injected += f"\n\n【期望输出】{expected_output}"
        sub_ctx.add(Message(role="user", content=injected))

        # 子 Agent 是否可再派生由其 config 决定（模板中均为 False，限制递归）
        sub_spawn = self._spawn_subagent if sub_config.can_spawn_subagent else None
        sub_loop = AgentLoop(
            sub_config, self.provider, self.registry, self.ctx_mgr,
            workdir=self.workdir, spawn=sub_spawn, on_event=self.on_event,
            permissions=self.permissions, memory=self.memory,
            sandbox_runner=self.sandbox_runner,
            run_id=self.run_id,
        )
        # 出口精炼：只返回结论字符串给主 Agent（子上下文随之释放）
        return sub_loop.run(sub_ctx)
