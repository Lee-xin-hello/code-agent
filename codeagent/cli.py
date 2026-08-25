"""交互式全屏 TUI —— 在终端里与 Agent 对话，让它帮你读代码、写代码、跑命令。

参考 opencode 的界面：消息带左侧色条、可折叠的 "Thought" 思考块、
底部独立输入框、最底一行状态栏（工作目录 / token 用量 / 快捷键）。

用法：
    python -m codeagent.cli                      # 默认：真实模型 + yolo + 当前目录
    python -m codeagent.cli --workdir path/to/proj
    python -m codeagent.cli --model qwen-plus
    python -m codeagent.cli --mode auto          # auto / strict / yolo
    python -m codeagent.cli --mock               # 无 key / 离线时用 MockProvider

REPL 内：直接输入自然语言指令回车；斜杠命令 /help /mode /clear /exit。
真实模型需先设置环境变量 DASHSCOPE_API_KEY。

实现要点：Textual 是异步 UI 事件循环，而 orch.run() 是同步阻塞 + on_event 同步回调。
因此把 orch.run 放到 worker 线程执行，on_event 里用 app.call_from_thread 把事件
安全地投递回 UI 线程刷新界面。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Optional

from .agents.orchestrator import Orchestrator
from .builder import build_orchestrator
from .providers.base import LLMProvider

try:
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import VerticalScroll
    from textual.widgets import Collapsible, Footer, Input, Static
except ImportError:  # pragma: no cover
    print("未安装 textual，请先 `pip install textual>=0.60`（或 pip install -r requirements.txt）。")
    sys.exit(1)


# ------------------------ 消息气泡组件 ------------------------
class Bubble(Static):
    """一条消息气泡：左侧色条 + 内容。role 决定配色。"""

    def __init__(self, text: str, role: str = "assistant") -> None:
        super().__init__(text)
        self.add_class("bubble")
        self.add_class(f"bubble-{role}")


class ToolLine(Static):
    """一行工具调用/结果的紧凑展示。"""

    def __init__(self, text: str, is_error: bool = False) -> None:
        super().__init__(text)
        self.add_class("toolline")
        if is_error:
            self.add_class("toolline-err")


class RunMark(Static):
    """每轮结束的小标记行：Build · 模型 · 耗时。"""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.add_class("runmark")


# ------------------------ 主 App ------------------------
class CodeAgentApp(App):
    CSS = """
    Screen { background: #0a0a0a; }

    #log { padding: 1 2; height: 1fr; }

    .bubble {
        margin: 1 0 0 0;
        padding: 0 2;
    }
    /* 用户消息：浅色块 + 左侧蓝条（对应图里顶部那条） */
    .bubble-user   { border-left: thick #4a90d9; color: #d8d8d8; background: #1b1b1b; }
    /* 助手消息：无背景，仅正文（贴近图里正文直接铺在底色上） */
    .bubble-assistant { color: #ededed; padding: 0 0; margin: 1 0 0 0; }
    .bubble-error  { border-left: thick #d9534f; color: #ff9a94; }
    .bubble-system { color: #8f8f8f; padding: 0 0; }

    /* Thought：更亮的橙，无背景，只留标题色 */
    Collapsible {
        margin: 1 0 0 0;
        border: none;
        background: transparent;
        padding: 0 0;
    }
    Collapsible > .collapsible--title { color: #f5a623; text-style: bold; }
    Collapsible Static { color: #9a9a9a; padding: 0 0 0 2; }

    /* 每轮结束标记行：Build · 模型 · 耗时 */
    .runmark { color: #6f6f6f; padding: 0 0; margin: 1 0 0 0; }

    .toolline { color: #7a7a7a; padding: 0 2; }
    .toolline-err { color: #d9534f; }

    #input-box {
        border: round #2a2a2a;
        background: #141414;
        margin: 0 1;
    }
    #input-box:focus { border: round #4a90d9; }

    #statusbar {
        height: 1;
        background: #0a0a0a;
        color: #6a6a6a;
        padding: 0 2;
    }
    """

    BINDINGS = [
        Binding("ctrl+c", "quit", "退出", priority=True),
        Binding("ctrl+l", "clear_ctx", "清空上下文"),
    ]

    def __init__(self, args: argparse.Namespace, provider: LLMProvider) -> None:
        super().__init__()
        self.args = args
        self.provider = provider
        self.orch: Orchestrator = self._build_orch()
        self.workdir_abs = os.path.abspath(args.workdir)
        # token 统计（累计最近一次 llm_call 的 usage 用于状态栏百分比）
        self._budget = self.orch.config.context_token_budget
        self._last_total_tokens = 0
        # 当前正在进行的思考块与计时
        self._think_widget: Optional[Collapsible] = None
        self._think_t0 = 0.0
        self._busy = False
        # 本轮（从提交到 final 结束）计时
        self._run_t0 = 0.0

    # ---------- 组装 orchestrator ----------
    def _build_orch(self) -> Orchestrator:
        return build_orchestrator(
            self.provider,
            workdir=self.args.workdir,
            model=self.args.model,
            on_event=self._on_event,
            permission_mode=self.args.mode,
            enable_memory=True,
            enable_sandbox=self.args.sandbox,
            enable_trace=self.args.trace,
            trace_dir=self.args.trace_dir,
        )

    # ---------- UI 布局 ----------
    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="log")
        yield Input(placeholder="输入指令，回车发送；/help 查看命令", id="input-box")
        yield Static(self._status_text(), id="statusbar")
        yield Footer()

    def on_mount(self) -> None:
        self.title = "codeagent"
        self.query_one("#input-box", Input).focus()
        self._add_bubble(
            "我是 codeagent，一个帮助你进行软件工程任务的 CLI 工具。请问你需要什么帮助？",
            role="assistant",
        )

    # ---------- 状态栏 ----------
    def _status_text(self) -> str:
        pct = 0
        if self._budget:
            pct = round(self._last_total_tokens / self._budget * 100)
        k = self._last_total_tokens / 1000
        left = f"{self.workdir_abs}"
        mid = f"{self.args.model} · {self.args.mode}"
        right = f"{k:.1f}K ({pct}%)   ctrl+l 清空 · ctrl+c 退出"
        return f"{left}    {mid}    {right}"

    def _refresh_status(self) -> None:
        self.query_one("#statusbar", Static).update(self._status_text())

    # ---------- 往日志区追加组件 ----------
    def _log(self):
        return self.query_one("#log", VerticalScroll)

    def _add_bubble(self, text: str, role: str = "assistant") -> None:
        self._log().mount(Bubble(text, role=role))
        self._log().scroll_end(animate=False)

    def _add_toolline(self, text: str, is_error: bool = False) -> None:
        self._log().mount(ToolLine(text, is_error=is_error))
        self._log().scroll_end(animate=False)

    # ---------- 事件回调（在 worker 线程被调用，需转回 UI 线程）----------
    def _on_event(self, kind: str, data: dict) -> None:
        # 从 worker 线程安全地更新 UI
        self.call_from_thread(self._handle_event, kind, data)

    def _handle_event(self, kind: str, data: dict) -> None:
        agent = data.get("agent", "?")
        if kind == "think_start":
            self._think_t0 = time.monotonic()
            self._think_widget = Collapsible(title="+ Thought", collapsed=True)
            self._log().mount(self._think_widget)
        elif kind == "reasoning":
            elapsed = time.monotonic() - self._think_t0 if self._think_t0 else 0.0
            if self._think_widget is not None:
                self._think_widget.title = f"+ Thought: {elapsed:.1f}s"
                self._think_widget.mount(Static(data.get("text", "")))
            self._log().scroll_end(animate=False)
        elif kind == "llm_call":
            usage = data.get("usage") or {}
            total = usage.get("total_tokens") or 0
            if total:
                self._last_total_tokens = total
                self._refresh_status()
        elif kind == "tool_call":
            self._add_toolline(f"■ {data.get('tool')} · {agent}  {data.get('args', {})}")
        elif kind == "tool_result":
            tag = "ERR" if data.get("is_error") else "OK"
            self._add_toolline(
                f"  └ [{tag}] {data.get('preview', '')[:120]}",
                is_error=bool(data.get("is_error")),
            )
        elif kind == "permission_denied":
            self._add_toolline(f"  └ 权限拒绝 {data.get('tool')}: {data.get('reason', '')}",
                               is_error=True)
        elif kind == "memory_injected":
            self._add_toolline(f"  · 注入记忆，查询: {data.get('query', '')}")
        elif kind == "compaction":
            self._add_toolline(f"  · 上下文压缩 {data.get('before')} -> {data.get('after')} 条")
        elif kind == "final":
            content = data.get("content", "")
            if content:
                self._add_bubble(content, role="assistant")

    # ---------- 输入提交 ----------
    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        inp = self.query_one("#input-box", Input)
        inp.value = ""
        if not text:
            return

        if text.startswith("/"):
            self._handle_slash(text)
            return

        if self._busy:
            self._add_bubble("上一条指令还在执行中，请稍候…", role="system")
            return

        self._add_bubble(text, role="user")
        self._busy = True
        self._run_t0 = time.monotonic()
        inp.disabled = True
        self._run_agent(text)

    # ---------- 斜杠命令 ----------
    def _handle_slash(self, text: str) -> None:
        cmd, *rest = text[1:].split(maxsplit=1)
        arg = rest[0].strip() if rest else ""
        if cmd in ("exit", "quit"):
            self.exit()
        elif cmd == "help":
            self._add_bubble(
                "命令：/help 帮助 · /cwd <路径> 切换工作目录(重置上下文) · "
                "/mode <auto|strict|yolo> 切权限(重置上下文) · "
                "/clear 清空上下文 · /exit 退出。其余输入作为指令发给 Agent。",
                role="system",
            )
        elif cmd == "cwd":
            self._handle_cwd(arg)
        elif cmd == "clear":
            self.action_clear_ctx()
        elif cmd == "mode":
            if arg not in ("auto", "strict", "yolo"):
                self._add_bubble("用法: /mode <auto|strict|yolo>", role="system")
                return
            self.args.mode = arg
            self.orch = self._build_orch()
            self._refresh_status()
            self._add_bubble(f"已切换权限模式为 {arg}（上下文已重置）。", role="system")
        else:
            self._add_bubble(f"未知命令: /{cmd}，输入 /help 查看。", role="system")

    def _handle_cwd(self, arg: str) -> None:
        if not arg:
            self._add_bubble(f"当前工作目录: {self.workdir_abs}\n用法: /cwd <路径>", role="system")
            return
        # 支持带引号的路径与 ~ 展开
        path = os.path.expanduser(arg.strip().strip('"').strip("'"))
        new_abs = os.path.abspath(path)
        if not os.path.isdir(new_abs):
            self._add_bubble(f"目录不存在或不是文件夹: {new_abs}", role="error")
            return
        self.args.workdir = new_abs
        self.workdir_abs = new_abs
        self.orch = self._build_orch()
        self._refresh_status()
        self._add_bubble(f"已切换工作目录到 {new_abs}（上下文已重置）。", role="system")

    def action_clear_ctx(self) -> None:
        self.orch = self._build_orch()
        self._log().remove_children()
        self._last_total_tokens = 0
        self._refresh_status()
        self._add_bubble("已清空上下文，开始新的一轮对话。", role="system")

    # ---------- 后台跑 Agent ----------
    def _run_agent(self, user_input: str) -> None:
        # run_worker + thread=True：在线程里跑同步阻塞的 orch.run，不卡住 UI
        self.run_worker(
            lambda: self._agent_worker(user_input),
            thread=True,
            exclusive=True,
            name="agent",
        )

    def _agent_worker(self, user_input: str) -> None:
        try:
            self.orch.run(user_input)
        except Exception as e:  # noqa: BLE001
            self.call_from_thread(
                self._add_bubble, f"运行出错: {type(e).__name__}: {e}", "error"
            )
        finally:
            self.call_from_thread(self._on_agent_done)

    def _on_agent_done(self) -> None:
        self._busy = False
        # 每轮结束的小标记行：Build · 模型 · 耗时
        elapsed = time.monotonic() - self._run_t0 if self._run_t0 else 0.0
        self._log().mount(RunMark(f"■ Build · {self.args.model} · {elapsed:.1f}s"))
        self._log().scroll_end(animate=False)
        inp = self.query_one("#input-box", Input)
        inp.disabled = False
        inp.focus()
        self._refresh_status()


# ------------------------ Provider 构造 ------------------------
def _build_provider(use_mock: bool) -> LLMProvider:
    if use_mock:
        from .providers.mock_provider import MockProvider
        return MockProvider(scripts={})

    from .providers.dashscope_provider import DashScopeProvider
    if not os.getenv("DASHSCOPE_API_KEY"):
        print("!! 未检测到环境变量 DASHSCOPE_API_KEY。")
        print("   PowerShell 设置： $env:DASHSCOPE_API_KEY=\"你的key\"")
        print("   或离线模式： python -m codeagent.cli --mock")
        sys.exit(1)
    return DashScopeProvider()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="codeagent.cli",
        description="交互式编程助手 TUI：全屏终端界面，与 Agent 对话让它帮你写代码。",
    )
    parser.add_argument("--workdir", default=".", help="Agent 的工作目录（默认当前目录）")
    parser.add_argument("--model", default="deepseek-v4-pro-0813", help="模型名")
    parser.add_argument(
        "--mode", default="yolo", choices=["auto", "strict", "yolo"],
        help="权限模式：auto(拦危险) / strict / yolo(全放行，默认)",
    )
    parser.add_argument("--mock", action="store_true", help="离线：用 MockProvider（无需 API Key）")
    parser.add_argument("--sandbox", action="store_true", help="启用 OS 级隔离沙箱验证")
    parser.add_argument("--trace", action="store_true", help="落盘执行轨迹（JSONL）")
    parser.add_argument("--trace-dir", default="traces", help="轨迹落盘目录")
    args = parser.parse_args()

    provider = _build_provider(args.mock)
    app = CodeAgentApp(args, provider)
    app.run()


if __name__ == "__main__":
    main()
