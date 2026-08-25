"""组装工厂：一行代码把各层拼成一个可运行的 Orchestrator。"""
from __future__ import annotations

from typing import Any, Callable, Optional

from .agents.orchestrator import Orchestrator
from .agents.roles import make_orchestrator_config
from .context.manager import ContextManager
from .context.memory import MemoryStore
from .infra.permissions import PermissionManager
from .infra.sandbox import get_sandbox_runner
from .infra.tracing import JsonlTracer
from .providers.base import LLMProvider
from .tools.bash_tool import BashTool
from .tools.base import ToolRegistry
from .tools.edit_tools import build_write_tools
from .tools.fs_tools import build_readonly_tools
from .tools.task_tool import TaskTool
from .tools.todo_tool import TodoWriteTool
from .tools.verify_tool import build_verify_tool


def build_registry() -> ToolRegistry:
    """注册完整工具集：只读 + 写 + bash + verify_code + todo_write + task。"""
    reg = ToolRegistry()
    for t in build_readonly_tools():
        reg.register(t)
    for t in build_write_tools():
        reg.register(t)
    reg.register(BashTool())
    reg.register(build_verify_tool())
    reg.register(TodoWriteTool())
    reg.register(TaskTool())
    return reg


def build_orchestrator(
    provider: LLMProvider,
    *,
    workdir: str = ".",
    model: str = "deepseek-v4-pro-0813",
    on_event: Optional[Callable[[str, dict], None]] = None,
    permission_mode: str = "auto",
    confirm_cb: Optional[Callable[[str, dict[str, Any]], bool]] = None,
    enable_memory: bool = False,
    memory_path: Optional[str] = None,
    context_token_budget: Optional[int] = None,
    compact_threshold: float = 0.8,
    keep_recent: int = 6,
    enable_sandbox: bool = False,
    sandbox_mode: str = "os",
    enable_trace: bool = False,
    trace_dir: str = "traces",
) -> Orchestrator:
    registry = build_registry()
    config = make_orchestrator_config(model=model)

    # OS 级隔离沙箱验证。启用后，verify_code 因运行在隔离环境而被权限层放行。
    # sandbox_mode: "os"(默认,按平台选 bwrap/seatbelt/pathguard,不可用降级 local) /
    #               "bwrap"/"seatbelt"/"pathguard"(强制,不可用报错) / "local"(不隔离)
    sandbox_runner = None
    sandbox_execute_tools: set[str] = set()
    if enable_sandbox:
        sandbox_runner = get_sandbox_runner(prefer=sandbox_mode)
        sandbox_execute_tools = {"verify_code"}

    permissions = PermissionManager(
        mode=permission_mode, confirm_cb=confirm_cb,
        sandbox_execute_tools=sandbox_execute_tools,
    )
    # 可配置的上下文预算/压缩阈值/近期保留条数
    ctx_mgr = ContextManager(
        context_token_budget or config.context_token_budget,
        compact_threshold=compact_threshold,
        keep_recent=keep_recent,
    )
    # 按需启用外部记忆（可落盘持久化）
    memory = MemoryStore(path=memory_path) if (enable_memory or memory_path) else None

    # trace：按需启用完整轨迹落盘。JsonlTracer 自身作为 on_event 传入，
    # Orchestrator.run 会识别它并在每次运行切换 run_id/文件；用户的 on_event
    # 作为 also_console 由 tracer 转发，二者并联互不影响。
    effective_on_event = on_event
    if enable_trace:
        effective_on_event = JsonlTracer(trace_dir=trace_dir, also_console=on_event)

    return Orchestrator(
        config, provider, registry,
        ctx_mgr=ctx_mgr,
        workdir=workdir, on_event=effective_on_event, permissions=permissions,
        memory=memory,
        sandbox_runner=sandbox_runner,
    )
