"""demo.py —— 端到端演示：主 Agent 派生 explorer 子 Agent 并整合结论。

默认用 MockProvider（离线、确定性、不耗 API 额度），脚本化地模拟一次真实交互：
  用户: "这个项目里 Agent 的循环逻辑在哪实现？"
  主 Agent: 思考 -> 调用 task(explorer) 派生子 Agent
  explorer: grep 搜索 -> 读文件 -> 回传精炼结论(独立上下文)
  主 Agent: 拿到结论 -> 给用户最终答复

切换真实模型：设置环境变量 DASHSCOPE_API_KEY 后，运行 `python demo.py --real`。
"""
from __future__ import annotations

import os
import sys

# Windows 终端可能是 GBK，强制标准输出用 UTF-8，避免中文/符号编码错误
try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

from codeagent.builder import build_orchestrator
from codeagent.providers.mock_provider import MockProvider
from codeagent.types import LLMResponse, Message, ToolCall


def make_mock() -> MockProvider:
    """脚本化 mock：主 Agent 先派生 explorer，再依据结论收尾。"""
    orchestrator_script = [
        # 第1步：主 Agent 决定派生 explorer 子 Agent
        LLMResponse(
            reasoning="这是一次需要大范围搜索的任务，派生 explorer 隔离上下文更合适。",
            tool_calls=[ToolCall(
                id="call_1", name="task",
                arguments={
                    "role": "explorer",
                    "description": "在项目中定位 ReAct 主循环的实现文件与关键类/方法。",
                    "expected_output": "文件路径 + 关键类名/方法名",
                },
            )],
            finish_reason="tool_calls",
        ),
        # 第3步：拿到子 Agent 结论后，给用户最终答复（不再调用工具）
        LLMResponse(
            content="ReAct 主循环实现在 codeagent/core/loop.py 的 AgentLoop.run 方法中。",
            finish_reason="stop",
        ),
    ]

    explorer_script = [
        # 子 Agent 第1步：用 grep 搜索
        LLMResponse(
            reasoning="先用 grep 找 ReAct/loop 相关关键字。",
            tool_calls=[ToolCall(
                id="s1", name="grep",
                arguments={"pattern": "ReAct 主循环", "glob": "*.py"},
            )],
            finish_reason="tool_calls",
        ),
        # 子 Agent 第2步：读定位到的文件
        LLMResponse(
            tool_calls=[ToolCall(
                id="s2", name="read_file",
                arguments={"path": "codeagent/core/loop.py"},
            )],
            finish_reason="tool_calls",
        ),
        # 子 Agent 第3步：回传精炼结论（只回传结论，不倾倒中间过程）
        LLMResponse(
            content="定位结果：codeagent/core/loop.py -> 类 AgentLoop，方法 run() 实现了 "
                    "Thought/Action/Observation 的 ReAct 循环。",
            finish_reason="stop",
        ),
    ]

    return MockProvider(scripts={
        "orchestrator": orchestrator_script,
        "explorer": explorer_script,
    })


def main() -> None:
    use_real = "--real" in sys.argv
    stage3 = "--stage3" in sys.argv
    stage4 = "--stage4" in sys.argv
    stage5 = "--stage5" in sys.argv
    workdir = os.path.dirname(os.path.abspath(__file__))

    def printer(kind: str, data: dict) -> None:
        agent = data.get("agent", "?")
        if kind == "reasoning":
            print(f"  [{agent}] (think) {data['text']}")
        elif kind == "tool_call":
            print(f"  [{agent}] (call)  {data['tool']} {data.get('args', {})}")
        elif kind == "tool_result":
            tag = "ERR" if data.get("is_error") else "OK"
            print(f"  [{agent}] (obs)   {data['tool']} [{tag}] {data.get('preview','')[:80]}")
        elif kind == "permission_denied":
            print(f"  [{agent}] (deny)  {data['tool']}: {data.get('reason','')}")
        elif kind == "memory_injected":
            print(f"  [{agent}] (mem)   注入相关记忆，查询: {data.get('query','')}")
        elif kind == "compaction":
            print(f"  [{agent}] (compact) 上下文压缩 {data.get('before')} -> {data.get('after')} 条")
        elif kind == "final":
            print(f"  [{agent}] (final) {data['content']}")

    if stage5 and not use_real:
        _run_stage5_demo(workdir, printer)
        return

    if stage4 and not use_real:
        _run_stage4_demo(workdir, printer)
        return

    if stage3 and not use_real:
        _run_stage3_demo(workdir, printer)
        return

    if use_real:
        from codeagent.providers.dashscope_provider import DashScopeProvider
        provider = DashScopeProvider()
        print("== 使用真实 DashScope/DeepSeek Provider ==")
    else:
        provider = make_mock()
        print("== 使用 MockProvider（离线演示：派生 explorer） ==")

    orch = build_orchestrator(provider, workdir=workdir, on_event=printer)

    user_q = "这个项目里 Agent 的循环逻辑在哪实现？"
    print(f"\n用户: {user_q}\n")
    answer = orch.run(user_q)
    print(f"\n最终答复:\n{answer}")


def _run_stage3_demo(_workdir: str, printer) -> None:
    """演示：在临时沙箱里，主 Agent 并行读 + 派生 coder 子 Agent 改文件；
    并展示危险 bash 命令被权限层拦截。"""
    import tempfile

    print("== 使用 MockProvider（离线演示：工具系统与编排） ==")
    tmp = tempfile.mkdtemp(prefix="codeagent_stage3_")
    with open(os.path.join(tmp, "app.py"), "w", encoding="utf-8") as f:
        f.write("VERSION = '1.0'\n")
    with open(os.path.join(tmp, "readme.txt"), "w", encoding="utf-8") as f:
        f.write("demo project\n")

    orch_script = [
        # 第1步：一批只读调用 -> 并行执行（读两个文件）
        LLMResponse(
            reasoning="先并行读取两个文件了解现状。",
            tool_calls=[
                ToolCall("r1", "read_file", {"path": "app.py"}),
                ToolCall("r2", "read_file", {"path": "readme.txt"}),
            ],
            finish_reason="tool_calls",
        ),
        # 第2步：尝试危险命令 -> 被权限层拒绝（安全底线）
        LLMResponse(
            reasoning="尝试清理（故意触发危险命令拦截演示）。",
            tool_calls=[ToolCall("b1", "bash", {"command": "rm -rf /"})],
            finish_reason="tool_calls",
        ),
        # 第3步：派生 coder 子 Agent 改文件
        LLMResponse(
            tool_calls=[ToolCall("t1", "task", {
                "role": "coder",
                "description": "把 app.py 里的 VERSION 从 '1.0' 改成 '2.0'。",
                "expected_output": "改动摘要"})],
            finish_reason="tool_calls",
        ),
        LLMResponse(content="已并行读取文件、拦截危险命令，并通过 coder 将版本升级到 2.0。",
                    finish_reason="stop"),
    ]
    coder_script = [
        LLMResponse(
            reasoning="用 edit_file 做精确唯一替换。",
            tool_calls=[ToolCall("e1", "edit_file", {
                "path": "app.py", "old_str": "VERSION = '1.0'",
                "new_str": "VERSION = '2.0'"})],
            finish_reason="tool_calls"),
        LLMResponse(content="已将 app.py 的 VERSION 改为 '2.0'。", finish_reason="stop"),
    ]
    provider = MockProvider(scripts={"orchestrator": orch_script, "coder": coder_script})
    # auto 模式：只读放行、写放行、危险命令拒绝
    orch = build_orchestrator(provider, workdir=tmp, on_event=printer, permission_mode="auto")

    user_q = "了解一下项目，然后把版本号升级到 2.0。"
    print(f"\n沙箱目录: {tmp}")
    print(f"用户: {user_q}\n")
    answer = orch.run(user_q)
    print(f"\n最终答复:\n{answer}")
    with open(os.path.join(tmp, "app.py"), "r", encoding="utf-8") as f:
        print(f"\napp.py 现在的内容: {f.read().strip()}")


def _run_stage4_demo(workdir: str, printer) -> None:
    """演示：上下文管理机制。

    1) 预填一段较长历史，超过极小预算 -> 触发 Compaction 压缩（保 system/近期，折叠中段）；
    2) 摘要由 provider 生成并归档到外部记忆；
    3) 展示外部记忆按关键词检索并在任务开始注入。
    """
    print("== 使用 MockProvider（离线演示：上下文管理机制） ==")

    # 场景 A：超预算 -> 压缩 + 摘要归档
    provider_a = MockProvider(scripts={"orchestrator": [
        LLMResponse(reasoning="历史很长，压缩后再作答。",
                    content="已在压缩后的上下文上完成总结。", finish_reason="stop"),
        # 摘要生成走同一 provider（无 system 名 -> unknown 脚本），耗尽即降级
    ]})
    orch_a = build_orchestrator(
        provider_a, workdir=workdir, on_event=printer,
        enable_memory=True,
        context_token_budget=40, compact_threshold=0.2, keep_recent=2,
    )
    for i in range(10):
        orch_a.context.add(Message(
            role="user",
            content=f"这是第 {i} 条较早的历史消息，包含项目背景与决定 detail-{i} " * 3))

    print("\n[场景A] 超预算触发 Compaction + 摘要归档")
    print(f"压缩前上下文消息数: {len(orch_a.context.messages)}")
    ans_a = orch_a.run("请基于以上历史给出总结。")
    print(f"压缩后上下文消息数: {len(orch_a.context.messages)}")
    print(f"外部记忆条数(含压缩摘要): {len(orch_a.memory)}")
    print(f"最终答复: {ans_a}")

    # 场景 B：外部记忆检索注入
    provider_b = MockProvider(scripts={"orchestrator": [
        LLMResponse(content="已参考相关记忆作答。", finish_reason="stop"),
    ]})
    orch_b = build_orchestrator(provider_b, workdir=workdir,
                                on_event=printer, enable_memory=True)
    orch_b.memory.add("关键结论：Agent 的 ReAct 主循环在 codeagent/core/loop.py 的 AgentLoop.run 实现")
    orch_b.memory.add("权限模型在 infra/permissions.py，危险命令一律拒绝")
    print("\n[场景B] 外部记忆检索并注入")
    ans_b = orch_b.run("Agent 的主循环 run 逻辑在哪个文件？")
    injected = [m for m in orch_b.context.messages
                if m.role == "system" and m.name == "retrieved_memory"]
    print(f"注入的记忆消息: {injected[0].content if injected else '(无)'}")
    print(f"最终答复: {ans_b}")


def _run_stage5_demo(workdir: str, printer) -> None:
    """演示：LLM Provider 层能力（离线、零网络）。

    1) tokenizer：可插拔计数（含结构开销）；
    2) 错误分类 + 重试：致命不重试、可重试指数退避（注入假 sleep 零等待）；
    3) 协议归一：字符串/对象/非法 arguments、id 缺失补齐统一为 ToolCall；
    4) 流式：真流式分片 tool_calls 用 StreamAccumulator 拼装 + base 伪流式降级。
    """
    from codeagent.providers.base import LLMProvider
    from codeagent.providers.errors import (
        FatalError, RetryableError, classify_status, retry_call,
    )
    from codeagent.providers.protocol import StreamAccumulator, parse_tool_calls
    from codeagent.providers.tokenizer import ApproxTokenCounter, get_token_counter

    print("== 使用离线组件演示：Provider 层能力 ==")

    # 1) tokenizer
    print("\n[1] 可插拔 tokenizer")
    c = get_token_counter("gpt-4o-mini")
    msgs = [Message(role="system", content="你是助手"),
            Message(role="user", content="请阅读 codeagent/core/loop.py 并总结主循环")]
    print(f"  计数器类型: {type(c).__name__}")
    print(f"  两条消息估算 token: {c.count_messages(msgs)}")
    print(f"  纯近似(无结构开销)对比: {ApproxTokenCounter().count_text(msgs[1].content)}")

    # 2) 错误分类 + 重试
    print("\n[2] 错误分类 + 指数退避重试（假 sleep 零等待）")
    print(f"  429 -> {classify_status(429).__name__}; "
          f"401 -> {classify_status(401).__name__}; "
          f"418(未知) -> {classify_status(418).__name__}")
    slept: list[float] = []
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RetryableError("限流，稍后重试")
        return "第 3 次成功"

    out = retry_call(flaky, max_retries=3, base_delay=1.0, factor=2.0, jitter=0.0,
                     sleep=slept.append)
    print(f"  可重试故障 -> 尝试 {attempts['n']} 次后 {out}；退避序列={slept}")
    fatal_calls = {"n": 0}

    def auth_fail():
        fatal_calls["n"] += 1
        raise FatalError("401 鉴权失败")

    try:
        retry_call(auth_fail, max_retries=3, sleep=lambda _: None)
    except FatalError as e:
        print(f"  致命错误 -> 立即上抛不重试（调用 {fatal_calls['n']} 次）：{e}")

    # 3) 协议归一
    print("\n[3] function-calling 协议归一")
    raw = [
        {"id": "c1", "function": {"name": "read_file",
                                  "arguments": '{"path": "loop.py"}'}},  # JSON 字符串
        {"function": {"name": "grep", "arguments": {"q": "AgentLoop"}}},  # 已是 dict, id 缺失
        {"function": {"name": "bad", "arguments": "非法JSON"}},           # 解析失败 -> {}
    ]
    for tc in parse_tool_calls(raw):
        print(f"  {tc.id:>7} {tc.name:<10} args={tc.arguments}")

    # 4) 流式：真流式分片拼装 + 伪流式降级
    print("\n[4] 流式输出")
    acc = StreamAccumulator()
    printer("reasoning", {"agent": "stream", "text": "(增量)让我读文件"})
    acc.add_reasoning("让我读文件")
    for frag in ("读取", "文件", "并", "总结"):
        acc.add_content(frag)
        printer("reasoning", {"agent": "stream", "text": f"(增量content) {frag}"})
    # 分片 tool_call：name 首片给出，arguments 跨多片按 index 追加
    acc.add_tool_call_delta(0, tc_id="s0", name="read_file")
    acc.add_tool_call_delta(0, args_delta='{"path":')
    acc.add_tool_call_delta(0, args_delta=' "core/loop.py"}')
    done = acc.finish("tool_calls")
    r = done.response
    print(f"  真流式累积 -> content='{r.content}', reasoning='{r.reasoning}'")
    print(f"  分片拼装 tool_call -> {r.tool_calls[0].name} {r.tool_calls[0].arguments}")

    class _Stub(LLMProvider):
        def chat(self, messages, *, model, tools=None, enable_thinking=True):
            return LLMResponse(reasoning="R", content="整块结果", finish_reason="stop")

    kinds = [ch.kind for ch in _Stub().stream_chat([], model="m")]
    print(f"  base 伪流式降级(不支持真流式的后端) -> 产出序列 {kinds}")


if __name__ == "__main__":
    main()
