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
from typing import Any

from .agents.orchestrator import Orchestrator
from .builder import build_orchestrator
from .providers.base import LLMProvider

try:
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import VerticalScroll
    from textual.widgets import Collapsible, Footer, Input, Markdown, Static
except ImportError:  # pragma: no cover
    print("未安装 textual，请先 `pip install textual>=0.60`（或 pip install -r requirements.txt）。")
    sys.exit(1)


# ------------------------ 消息气泡组件 ------------------------
class Bubble(Static):
    """用户、系统或错误消息气泡；模型回答由 AssistantAnswer 渲染。"""

    def __init__(self, text: str, role: str = "system") -> None:
        super().__init__(text, markup=False)
        self.add_class("bubble")
        self.add_class(f"bubble-{role}")


class AssistantAnswer(Markdown):
    """支持标题、列表、引用、表格和代码块的模型回答。"""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.add_class("assistant-answer")


class ThoughtBlock(Collapsible):
    """运行时自动展开并计时，得到模型决策后自动折叠的思考块。"""

    def __init__(self) -> None:
        self._started_at = time.monotonic()
        self._finished = False
        self._timer: Any = None
        self._reasoning_parts: list[str] = []
        self._body_markdown = "*模型正在思考…*"
        self._body = Markdown(self._body_markdown, classes="thought-content")
        super().__init__(self._body, title="Thought · 0.0s", collapsed=False)
        self.add_class("thought-block")

    def on_mount(self) -> None:
        self._body.update(self._body_markdown)
        if not self._finished:
            self._timer = self.set_interval(0.1, self._refresh_elapsed)

    def _refresh_elapsed(self) -> None:
        if not self._finished:
            elapsed = time.monotonic() - self._started_at
            self.title = f"Thought · {elapsed:.1f}s"

    def append_reasoning(self, text: str) -> None:
        if text:
            self._reasoning_parts.append(text)
            self._body_markdown = "\n\n".join(self._reasoning_parts)
            if self._body.is_mounted:
                self._body.update(self._body_markdown)

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        if self._timer is not None:
            self._timer.pause()
        if not self._reasoning_parts:
            self._body_markdown = "*本轮未返回独立思考内容。*"
            if self._body.is_mounted:
                self._body.update(self._body_markdown)
        elapsed = time.monotonic() - self._started_at
        self.title = f"Thought · {elapsed:.1f}s"
        self.collapsed = True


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
        padding: 1 2;
    }
    /* 用户消息：深色块 + 左侧蓝条 */
    .bubble-user {
        border-left: thick #4a90e2;
        color: #e6e6e6;
        background: #171717;
    }
    .bubble-error  { border-left: thick #d9534f; color: #ff9a94; background: #1b1111; }
    .bubble-system { color: #8f8f8f; padding: 0 1; background: transparent; }

    /* 模型回答：Markdown 排版，正文不套气泡，突出内容层次 */
    .assistant-answer {
        margin: 1 0 0 0;
        padding: 0 1;
        color: #e8e8e8;
        background: transparent;
    }
    .assistant-answer MarkdownParagraph { margin: 0 0 1 0; }
    .assistant-answer MarkdownH1,
    .assistant-answer MarkdownH2,
    .assistant-answer MarkdownH3 {
        color: #f0f0f0;
        background: transparent;
        text-style: bold;
        margin: 1 0 0 0;
        padding: 0;
        content-align: left middle;
    }
    .assistant-answer MarkdownH1 { color: #72a7e8; }
    .assistant-answer MarkdownH2 { color: #8db8eb; }
    .assistant-answer MarkdownH3 { color: #a9c9ed; }
    .assistant-answer MarkdownFence {
        background: #131820;
        border-left: solid #4a90e2;
        margin: 1 0;
        padding: 0 1;
    }
    .assistant-answer MarkdownBlockQuote {
        background: #141414;
        border-left: solid #666666;
        color: #bdbdbd;
    }
    .assistant-answer MarkdownTable { margin: 1 0; }

    /* Thought：思考中展开并计时，结束后折叠；用户仍可点击标题重开 */
    .thought-block {
        margin: 1 0 0 0;
        border: none;
        background: transparent;
        padding: 0;
    }
    .thought-block > .collapsible--title {
        color: #f5a623;
        text-style: bold;
        padding: 0;
    }
    .thought-content {
        color: #a9a9a9;
        padding: 0 1 0 3;
        margin: 0;
    }
    .thought-content MarkdownParagraph { margin: 0 0 1 0; }
    .thought-content MarkdownFence { background: #151515; border-left: solid #555555; }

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
        # 每个主/子 Agent 当前活跃的思考块；按 (agent, depth) 隔离
        self._thoughts: dict[tuple[str, int], ThoughtBlock] = {}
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
        widget = AssistantAnswer(text) if role == "assistant" else Bubble(text, role=role)
        self._log().mount(widget)
        self._log().scroll_end(animate=False)

    def _add_toolline(self, text: str, is_error: bool = False) -> None:
        self._log().mount(ToolLine(text, is_error=is_error))
        self._log().scroll_end(animate=False)

    @staticmethod
    def _thought_key(data: dict) -> tuple[str, int]:
        return str(data.get("agent", "?")), int(data.get("depth", 0) or 0)

    def _begin_thought(self, data: dict) -> None:
        key = self._thought_key(data)
        previous = self._thoughts.get(key)
        if previous is not None:
            previous.finish()
        block = ThoughtBlock()
        self._thoughts[key] = block
        self._log().mount(block)
        self._log().scroll_end(animate=False)

    def _finish_thought(self, data: dict) -> None:
        block = self._thoughts.get(self._thought_key(data))
        if block is not None:
            block.finish()

    def _finish_all_thoughts(self) -> None:
        for block in self._thoughts.values():
            block.finish()

    # ---------- 事件回调（在 worker 线程被调用，需转回 UI 线程）----------
    def _on_event(self, kind: str, data: dict) -> None:
        # 从 worker 线程安全地更新 UI
        self.call_from_thread(self._handle_event, kind, data)

    def _handle_event(self, kind: str, data: dict) -> None:
        agent = data.get("agent", "?")
        if kind == "think_start":
            # 模型调用开始：立即显示展开状态，并在 UI 线程实时刷新耗时。
            self._begin_thought(data)
        elif kind == "reasoning":
            block = self._thoughts.get(self._thought_key(data))
            if block is not None:
                block.append_reasoning(str(data.get("text", "")))
            self._log().scroll_end(animate=False)
        elif kind == "llm_call":
            usage = data.get("usage") or {}
            total = usage.get("total_tokens") or 0
            if total:
                self._last_total_tokens = total
                self._refresh_status()
        elif kind == "tool_call":
            # 模型已给出本轮决策：保留 Thought 标题，但自动折叠正文。
            self._finish_thought(data)
            self._add_toolline(f"■ {data.get('tool')} · {agent}  {data.get('args', {})}")
        elif kind == "tool_result":
            tag = "ERR" if data.get("is_error") else "OK"
            self._add_toolline(
                f"  └ [{tag}] {data.get('preview', '')[:120]}",
                is_error=bool(data.get("is_error")),
            )
        elif kind == "permission_denied":
            self._finish_thought(data)
            self._add_toolline(f"  └ 权限拒绝 {data.get('tool')}: {data.get('reason', '')}",
                               is_error=True)
        elif kind == "memory_injected":
            self._add_toolline(f"  · 注入记忆，查询: {data.get('query', '')}")
        elif kind == "compaction":
            self._add_toolline(f"  · 上下文压缩 {data.get('before')} -> {data.get('after')} 条")
        elif kind == "final":
            # 最终回答到达：先收起该 Agent 的思考，再展示 Markdown 回答。
            self._finish_thought(data)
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
        self._finish_all_thoughts()
        self._thoughts.clear()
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
        # 异常或达到迭代上限时也确保没有 Thought 遗留在展开状态。
        self._finish_all_thoughts()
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
