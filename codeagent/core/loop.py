"""Agent 内核层：AgentLoop —— ReAct 主循环。

主 Agent 与子 Agent 共用此内核，仅由 AgentConfig / ToolContext 决定行为差异。
循环：Thought/Action(模型决策) -> 执行工具(Observation) -> 回喂 -> 直到模型不再调用工具或达上限。

工具调用编排（只读/元操作并行、含写/执行串行、失败隔离、结果按序回填）
与权限校验（PermissionManager 在执行前拦截）均在本层完成。
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional

from ..context.manager import ContextManager
from ..context.memory import MemoryStore
from ..infra.permissions import PermissionManager
from ..providers.base import LLMProvider
from ..tools.base import SideEffect, ToolContext, ToolRegistry
from ..tools.clip import clip_tool_result
from ..types import Message, ToolCall, ToolResult
from .config import AgentConfig, AgentContext

_MAX_PARALLEL_WORKERS = 4


class AgentLoop:
    def __init__(
        self,
        config: AgentConfig,
        provider: LLMProvider,
        registry: ToolRegistry,
        ctx_mgr: ContextManager,
        *,
        workdir: str = ".",
        spawn: Optional[Callable[[str, str, str], str]] = None,
        on_event: Optional[Callable[[str, dict], None]] = None,
        permissions: Optional[PermissionManager] = None,
        memory: Optional[MemoryStore] = None,
        sandbox_runner=None,
        run_id: Optional[str] = None,
    ) -> None:
        self.config = config
        self.provider = provider
        self.registry = registry
        self.ctx_mgr = ctx_mgr
        self.workdir = workdir
        self._spawn = spawn
        self.on_event = on_event or (lambda *_: None)
        # 无显式权限管理器时用默认 auto 模式（非交互→CONFIRM 视作拒绝，安全优先）
        self.permissions = permissions or PermissionManager()
        # 外部记忆（可为 None，表示不启用）
        self.memory = memory
        # 代码验证的隔离执行后端（可为 None，表示不启用 verify_code）
        self.sandbox_runner = sandbox_runner
        # trace：本次运行标识（贯穿主/子 Agent 的全部事件），depth 标记层级
        self.run_id = run_id
        # trace：当前 Agent 层级（主=0，子递增），run() 时按 ctx.depth 刷新
        self._depth = 0

    def _emit(self, kind: str, **data) -> None:
        # 统一为每条事件补全局字段：run_id + agent + depth，便于串联/隔离一次运行的轨迹。
        # depth 标记 Agent 层级（主 Agent=0，子 Agent 递增），离线读取器据此还原树状轨迹。
        base = {"agent": self.config.name, "depth": self._depth}
        if self.run_id is not None:
            base["run_id"] = self.run_id
        self.on_event(kind, {**base, **data})

    def run(self, ctx: AgentContext) -> str:
        """跑 ReAct 循环，返回该 Agent 的最终文本结论。"""
        # trace：记录当前 Agent 层级，供 _emit 给每条事件打上 depth（树状轨迹还原依据）
        self._depth = ctx.depth
        # 注入 system 提示（带 agent 名，供 Mock/日志识别）
        if not ctx.messages or ctx.messages[0].role != "system":
            ctx.messages.insert(
                0,
                Message(role="system", content=self.config.system_prompt, name=self.config.name),
            )

        tools_schema = self.registry.schemas_for(self.config.allowed_tools)
        sandbox = ToolContext(
            workdir=self.workdir, spawn=self._spawn, depth=ctx.depth,
            set_todos=lambda todos: setattr(ctx, "todos", todos),
            sandbox_runner=self.sandbox_runner,
        )

        # 任务开始时按最新用户输入检索外部记忆并注入一次
        self._inject_memory(ctx)

        for iteration in range(self.config.max_iterations):
            # 上下文预算检查，超阈值则 Compaction 压缩
            if self.ctx_mgr.needs_compaction(ctx.messages):
                before = len(ctx.messages)
                ctx.messages = self.ctx_mgr.compact(
                    ctx.messages,
                    summarizer=self._summarize,
                    on_summary=self._archive_summary,
                )
                self._emit("compaction", before=before, after=len(ctx.messages))

            self._emit("think_start", iteration=iteration)
            _t0 = time.monotonic()
            resp = self.provider.chat(
                ctx.messages,
                model=self.config.model,
                tools=tools_schema or None,
                enable_thinking=self.config.enable_thinking,
            )
            _latency_ms = round((time.monotonic() - _t0) * 1000, 2)
            # trace：记录一次 LLM 调用的耗时与 token 用量（成本核算/性能分析）
            self._emit(
                "llm_call",
                iteration=iteration,
                model=self.config.model,
                latency_ms=_latency_ms,
                finish_reason=resp.finish_reason,
                usage=(resp.usage.as_dict() if resp.usage is not None else None),
            )
            if resp.reasoning:
                self._emit("reasoning", text=resp.reasoning)

            # 记录 assistant 回复（含可能的 tool_calls）
            ctx.add(
                Message(
                    role="assistant",
                    content=resp.content,
                    reasoning=resp.reasoning,
                    tool_calls=resp.tool_calls,
                )
            )

            if not resp.wants_tool:
                # 不再调用工具 -> 任务结束，返回结论
                self._emit("final", content=resp.content)
                return resp.content

            # 整批工具调用编排（并行/串行 + 结果按序回喂）
            self._execute_batch(resp.tool_calls, ctx, sandbox)

            # 自定义终止条件
            if self.config.termination_check and self.config.termination_check(ctx):
                self._emit("terminated_by_check")
                break

        self._emit("max_iterations_reached")
        # 达到上限，返回最后一条 assistant 文本或提示
        for m in reversed(ctx.messages):
            if m.role == "assistant" and m.content:
                return m.content
        return "（未产生最终结论：已达最大迭代次数）"

    # ---- 工具调用编排 ----

    def _execute_batch(self, tool_calls: list[ToolCall], ctx: AgentContext,
                       sandbox: ToolContext) -> None:
        """执行一批 tool_calls：全只读/元操作则并行，否则串行；结果严格按原顺序回喂。"""
        parallelizable = len(tool_calls) > 1 and all(
            self._is_parallel_safe(tc.name) for tc in tool_calls
        )
        results: list[Optional[ToolResult]] = [None] * len(tool_calls)

        if parallelizable:
            with ThreadPoolExecutor(max_workers=_MAX_PARALLEL_WORKERS) as pool:
                futures = {
                    pool.submit(self._run_one, tc, sandbox): i
                    for i, tc in enumerate(tool_calls)
                }
                for fut in as_completed(futures):
                    results[futures[fut]] = fut.result()
        else:
            for i, tc in enumerate(tool_calls):
                results[i] = self._run_one(tc, sandbox)

        # 关键不变式：tool 消息与 tool_calls 一一对应且顺序一致
        for tc, res in zip(tool_calls, results):
            assert res is not None
            # 大结果按需裁剪，被裁内容归档到外部记忆可取回
            res = clip_tool_result(res, archive=self._archive_clip(tc.name))
            # trace：preview 供控制台轻量展示；content_full 落盘留全貌（审计可还原）
            self._emit("tool_result", tool=tc.name, tool_call_id=tc.id,
                       is_error=res.is_error, preview=res.content[:200],
                       content_full=res.content)
            ctx.add(Message(role="tool", content=res.content,
                            tool_call_id=tc.id, name=tc.name))

    def _is_parallel_safe(self, name: str) -> bool:
        tool = self.registry.get(name)
        if tool is None or name not in self.config.allowed_tools:
            return False
        return tool.side_effect in (SideEffect.READ_ONLY, SideEffect.META)

    def _run_one(self, tc: ToolCall, sandbox: ToolContext) -> ToolResult:
        """执行单个工具调用（含权限校验），返回 ToolResult。不直接写上下文，便于并行。"""
        self._emit("tool_call", tool=tc.name, tool_call_id=tc.id, args=tc.arguments)
        tool = self.registry.get(tc.name)
        if tool is None:
            return ToolResult(content=f"未知工具：{tc.name}", is_error=True)
        if tc.name not in self.config.allowed_tools:
            return ToolResult(content=f"当前 Agent 无权调用工具：{tc.name}", is_error=True)
        # 权限校验：写/执行受策略拦截
        allowed, reason = self.permissions.authorize(tool, tc.arguments)
        if not allowed:
            self._emit("permission_denied", tool=tc.name, reason=reason)
            return ToolResult(content=reason, is_error=True)
        try:
            return tool.execute(tc.arguments, sandbox=sandbox)
        except Exception as e:  # noqa: BLE001
            return ToolResult(content=f"工具执行异常：{e}", is_error=True)

    # ---- 上下文管理各机制的接入 ----

    def _inject_memory(self, ctx: AgentContext) -> None:
        """按最近一条 user 消息检索外部记忆，命中则作为 system 记忆注入。"""
        if self.memory is None or len(self.memory) == 0:
            return
        query = ""
        for m in reversed(ctx.messages):
            if m.role == "user" and m.content:
                query = m.content
                break
        if not query:
            return
        mem_msg = self.memory.as_injection(query)
        if mem_msg is None:
            return
        # 注入到 system 之后、其余消息之前，让相关记忆上浮显眼
        insert_at = 1 if (ctx.messages and ctx.messages[0].role == "system") else 0
        ctx.messages.insert(insert_at, mem_msg)
        self._emit("memory_injected", query=query[:80])

    def _summarize(self, middle: list[Message]) -> str:
        """用 provider 生成中段摘要；失败则降级为确定性摘要。"""
        transcript = "\n".join(
            f"{m.role}{('/' + m.name) if m.name else ''}: "
            f"{(m.content or '').strip()[:500]}"
            + (f" [调用:{', '.join(tc.name for tc in m.tool_calls)}]" if m.tool_calls else "")
            for m in middle
        )
        prompt = (
            "请用要点总结以下对话历史，保留关键结论、涉及的文件路径、待办与决定，"
            "省略寒暄与冗余细节。用简洁中文列点：\n\n" + transcript
        )
        try:
            resp = self.provider.chat(
                [Message(role="user", content=prompt)],
                model=self.config.model,
                tools=None,
                enable_thinking=False,
            )
            text = (resp.content or "").strip()
            if text:
                return text
        except Exception:  # noqa: BLE001
            pass
        return ContextManager._fallback_summarize(middle)

    def _archive_summary(self, summary_text: str) -> None:
        """把压缩摘要归档到外部记忆，形成『压缩不丢信息』闭环。"""
        if self.memory is not None:
            self.memory.add(summary_text, source="summary", tags=[self.config.name])

    def _archive_clip(self, tool_name: str) -> Optional[Callable[[str], None]]:
        """返回把被裁剪完整内容归档到外部记忆的回调（无记忆则返回 None）。"""
        if self.memory is None:
            return None
        return lambda full: self.memory.add(full, source=f"clip:{tool_name}")
