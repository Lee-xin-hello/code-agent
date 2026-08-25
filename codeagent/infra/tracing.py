"""执行轨迹（trace）落盘：把 AgentLoop 发出的事件流持久化成完整 trace。

设计目标（补齐此前 trace 的 5 个短板）：
  1. 无落盘        -> JsonlTracer 把每个事件按 JSONL 追加写到 traces/{run_id}.jsonl
  2. 无 run_id     -> 每次运行一个 run_id，所有事件带上，天然隔离/串联一次运行
  3. 无时间戳/耗时 -> 每条事件带 ts(ISO8601)+seq(自增序号)；llm_call 事件带 latency_ms
  4. 事件有损      -> tool_result 落盘写全文(content_full)，控制台仍用 preview(200 字)
  5. 无 token/成本 -> llm_call 带 usage；tracer 累计 total_tokens 并在 final 时汇总

与内核解耦：JsonlTracer 是一个 `on_event(kind, data)` 兼容的可调用对象，通过 builder
挂到 Orchestrator。它不改变任何控制流，只旁路记录。用 combine() 可与用户自己的
printer 等多个 on_event 处理器并联。
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

EventHandler = Callable[[str, dict], None]


def combine(*handlers: Optional[EventHandler]) -> EventHandler:
    """把多个 on_event 处理器合成一个：依次调用，互不影响（单个异常不阻断其余）。"""
    real = [h for h in handlers if h is not None]

    def _fan_out(kind: str, data: dict) -> None:
        for h in real:
            try:
                h(kind, data)
            except Exception:  # noqa: BLE001 - 单个消费者异常不应影响主流程/其他消费者
                pass

    return _fan_out


def new_run_id() -> str:
    """生成一次运行的 run_id：时间前缀 + 短随机，便于排序与肉眼区分。"""
    return datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]


class JsonlTracer:
    """把事件流写成 traces/{run_id}.jsonl 的落盘型 on_event 处理器。

    用法：
        tracer = JsonlTracer(trace_dir="traces")
        orch = build_orchestrator(provider, on_event=tracer, ...)
        # 运行若干次；每次 run 前调用 tracer.start_run() 切换 run_id（builder 已接好）
        ...
        print(tracer.trace_path, tracer.total_tokens)

    线程安全：_execute_batch 并行执行时会有多线程并发 emit，这里用锁保护写入与计数。
    """

    def __init__(
        self,
        trace_dir: str = "traces",
        *,
        run_id: Optional[str] = None,
        also_console: Optional[EventHandler] = None,
    ) -> None:
        self.trace_dir = trace_dir
        os.makedirs(self.trace_dir, exist_ok=True)
        self._lock = threading.Lock()
        self._also = also_console  # 可选：同时转发给控制台打印器
        self._seq = 0
        self.total_tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.run_id: str = run_id or new_run_id()
        self.trace_path = os.path.join(self.trace_dir, f"{self.run_id}.jsonl")
        # 记录当前 run 是否已写过起始锚点，避免构造时就凭空产生空文件；
        # 首次事件或 start_run() 时才落地 run_start。
        self._run_started = False

    # ---- 运行生命周期 ----

    def start_run(self, run_id: Optional[str] = None) -> str:
        """开启新一次运行：切换 run_id 与目标文件，重置计数与序号。"""
        with self._lock:
            self.run_id = run_id or new_run_id()
            self.trace_path = os.path.join(self.trace_dir, f"{self.run_id}.jsonl")
            self._seq = 0
            self.total_tokens = 0
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self._run_started = False
        self._ensure_run_start()
        return self.run_id

    def _ensure_run_start(self) -> None:
        """惰性写入本次 run 的起始锚点（仅一次）。"""
        need = False
        with self._lock:
            if not self._run_started:
                self._run_started = True
                need = True
        if need:
            self._write_record({"kind": "run_start", "data": {}})

    # ---- on_event 入口 ----

    def __call__(self, kind: str, data: dict) -> None:
        # 惰性写起始锚点：保证任何事件之前恰有一条 run_start（且不凭空造空文件）
        if kind != "run_start":
            self._ensure_run_start()
        # 累计 token（llm_call 事件携带 usage）
        if kind == "llm_call":
            usage = data.get("usage") or {}
            self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            self.total_tokens += int(usage.get("total_tokens", 0) or 0)
        # final 事件补一份累计汇总，便于直接读取本次运行成本
        record_data = dict(data)
        if kind == "final":
            record_data.setdefault("cumulative_tokens", {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
            })
        self._write_record({"kind": kind, "data": record_data})
        if self._also is not None:
            try:
                self._also(kind, data)
            except Exception:  # noqa: BLE001
                pass

    # ---- 内部：写一条 JSONL ----

    def _write_record(self, partial: dict[str, Any]) -> None:
        with self._lock:
            self._seq += 1
            record = {
                "run_id": self.run_id,
                "seq": self._seq,
                "ts": datetime.now(timezone.utc).isoformat(),
                "mono": round(time.monotonic(), 6),  # 单调时钟，算相邻耗时更稳
                **partial,
            }
            line = json.dumps(record, ensure_ascii=False, default=_json_default)
            with open(self.trace_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def _json_default(obj: Any) -> str:
    """兜底序列化：非常规对象转 repr，保证落盘不因个别字段失败。"""
    try:
        return repr(obj)
    except Exception:  # noqa: BLE001
        return "<unserializable>"


# =========================================================================== #
# 离线读取器：把 traces/{run_id}.jsonl 还原成一次运行的树状轨迹 + token 汇总
# =========================================================================== #
# JsonlTracer 是「写」端；下面是「读」端——完全离线、只读文件，与内核无耦合。
#
# 还原逻辑：
#   - 每条事件带 depth（主 Agent=0，子 Agent 递增）+ agent（角色名）。
#   - 主 Agent(depth=0) 通过 task 工具派生子 Agent：一次 task 的 tool_call 与其
#     tool_result 之间出现的 depth>0 事件，就是该子 Agent 的执行片段，挂为子 span。
#   - 由此把扁平的事件流还原成 Agent 调用的树（span 树）。
#   - token 消耗从 llm_call 事件的 usage 累加：既给全局总计，也按每个 span 分摊。


@dataclass
class TraceEvent:
    """一条 trace 记录（对应 JSONL 的一行）。"""
    kind: str
    seq: int
    ts: str
    mono: float
    agent: str
    depth: int
    run_id: str
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> "TraceEvent":
        data = rec.get("data", {}) or {}
        return cls(
            kind=rec.get("kind", ""),
            seq=int(rec.get("seq", 0) or 0),
            ts=rec.get("ts", ""),
            mono=float(rec.get("mono", 0.0) or 0.0),
            # agent/depth 早期版本可能落在 data 里，做兼容读取
            agent=rec.get("agent", data.get("agent", "")),
            depth=int(rec.get("depth", data.get("depth", 0)) or 0),
            run_id=rec.get("run_id", data.get("run_id", "")),
            data=data,
        )


@dataclass
class TokenUsage:
    """token 消耗小计。"""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0  # 该范围内的 LLM 调用次数

    def add(self, usage: Optional[dict[str, Any]]) -> None:
        self.llm_calls += 1
        if not usage:
            return
        self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        t = int(usage.get("total_tokens", 0) or 0)
        self.total_tokens += t or (
            int(usage.get("prompt_tokens", 0) or 0)
            + int(usage.get("completion_tokens", 0) or 0)
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
        }


@dataclass
class SpanNode:
    """一个 Agent 执行片段（span）在树中的节点。

    - 主 Agent 是根 span（depth=0）。
    - 子 Agent 由主 Agent 的一次 task 工具调用派生，挂为子 span。
    - self_tokens 只统计本 span 自身（不含子 span）的 LLM 消耗；
      total_tokens 通过 aggregate() 汇总为「自身 + 所有后代」。
    """
    agent: str
    depth: int
    events: list[TraceEvent] = field(default_factory=list)
    children: list["SpanNode"] = field(default_factory=list)
    # 由哪次 task 调用派生（根 span 为 None）
    spawned_by: Optional[str] = None       # 父 span 中触发它的 task tool_call_id
    task_role: Optional[str] = None        # task 的 role 参数（子 Agent 角色）
    self_tokens: TokenUsage = field(default_factory=TokenUsage)

    def aggregate_tokens(self) -> TokenUsage:
        """递归汇总：自身 + 所有后代 span 的 token 消耗。"""
        agg = TokenUsage(
            prompt_tokens=self.self_tokens.prompt_tokens,
            completion_tokens=self.self_tokens.completion_tokens,
            total_tokens=self.self_tokens.total_tokens,
            llm_calls=self.self_tokens.llm_calls,
        )
        for c in self.children:
            ct = c.aggregate_tokens()
            agg.prompt_tokens += ct.prompt_tokens
            agg.completion_tokens += ct.completion_tokens
            agg.total_tokens += ct.total_tokens
            agg.llm_calls += ct.llm_calls
        return agg

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "depth": self.depth,
            "task_role": self.task_role,
            "spawned_by": self.spawned_by,
            "event_count": len(self.events),
            "self_tokens": self.self_tokens.as_dict(),
            "total_tokens": self.aggregate_tokens().as_dict(),
            "children": [c.to_dict() for c in self.children],
        }


@dataclass
class RunTrace:
    """一次运行还原后的完整轨迹：事件序列 + 树状 span + token 汇总。"""
    run_id: str
    events: list[TraceEvent]
    root: SpanNode
    total_tokens: TokenUsage

    def render_tree(self) -> str:
        """把 span 树渲染成可读的缩进文本（含每层 token 消耗）。"""
        lines: list[str] = [f"run_id={self.run_id}  "
                            f"total_tokens={self.total_tokens.total_tokens} "
                            f"(prompt={self.total_tokens.prompt_tokens}, "
                            f"completion={self.total_tokens.completion_tokens}, "
                            f"llm_calls={self.total_tokens.llm_calls})"]

        def _walk(node: SpanNode, indent: int) -> None:
            agg = node.aggregate_tokens()
            role = f" role={node.task_role}" if node.task_role else ""
            pad = "  " * indent
            lines.append(
                f"{pad}└─ [{node.agent}] depth={node.depth}{role} "
                f"events={len(node.events)} "
                f"tokens={agg.total_tokens}(self={node.self_tokens.total_tokens})"
            )
            for c in node.children:
                _walk(c, indent + 1)

        _walk(self.root, 0)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "event_count": len(self.events),
            "total_tokens": self.total_tokens.as_dict(),
            "tree": self.root.to_dict(),
        }


class TraceReader:
    """离线读取 trace_dir 中的 JSONL，还原成 RunTrace（树状轨迹 + token 汇总）。

    用法：
        reader = TraceReader("traces")
        for rid in reader.list_runs():
            trace = reader.load_run(rid)
            print(trace.render_tree())

        latest = reader.load_latest()   # 最近一次运行
    """

    def __init__(self, trace_dir: str = "traces") -> None:
        self.trace_dir = trace_dir

    # ---- 发现/列举 ----

    def list_runs(self) -> list[str]:
        """列出目录下所有 run_id（按文件名排序；new_run_id 的时间前缀使其近似时间序）。"""
        if not os.path.isdir(self.trace_dir):
            return []
        ids = [
            fn[: -len(".jsonl")]
            for fn in os.listdir(self.trace_dir)
            if fn.endswith(".jsonl")
        ]
        return sorted(ids)

    def latest_run_id(self) -> Optional[str]:
        runs = self.list_runs()
        return runs[-1] if runs else None

    # ---- 读取 ----

    def _read_events(self, run_id: str) -> list[TraceEvent]:
        path = os.path.join(self.trace_dir, f"{run_id}.jsonl")
        events: list[TraceEvent] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # 跳过损坏行，尽力还原
                events.append(TraceEvent.from_record(rec))
        # 按 seq 稳定排序（并行 emit 时写入顺序可能与 seq 略有出入）
        events.sort(key=lambda e: e.seq)
        return events

    def load_run(self, run_id: str) -> RunTrace:
        """加载指定 run_id 并还原成 RunTrace。"""
        events = self._read_events(run_id)
        root = self._build_tree(events)
        total = self._sum_tokens(events)
        rid = run_id
        if events:
            rid = events[0].run_id or run_id
        return RunTrace(run_id=rid, events=events, root=root, total_tokens=total)

    def load_latest(self) -> Optional[RunTrace]:
        rid = self.latest_run_id()
        return self.load_run(rid) if rid is not None else None

    # ---- 树还原 ----

    def _build_tree(self, events: list[TraceEvent]) -> SpanNode:
        """按 depth + task 边界把扁平事件还原成 span 树。

        策略（用栈维护当前活跃 span 链）：
          - 遇到 depth==0 的事件 -> 归入根 span。
          - 主 Agent 的 task tool_call（depth==0 且 tool=='task'）-> 预备一个子 span，
            记住其 role / tool_call_id；下一批 depth>0 的事件即属于该子 span。
          - 用「当前 depth」与栈顶 span 的 depth 比较来 push/pop，形成嵌套。
        这样即便 task 内部再派生（多层 depth），也能层层挂好。
        """
        root_agent = "orchestrator"
        # run_start 无 agent，取第一个带 agent 的事件作为根 Agent 名
        for ev in events:
            if ev.agent:
                root_agent = ev.agent
                break
        root = SpanNode(agent=root_agent, depth=0)
        stack: list[SpanNode] = [root]
        # 暂存主 Agent 最近一次 task 调用信息（供其派生的子 span 认领）
        pending_task: dict[int, dict[str, Any]] = {}

        for ev in events:
            # 记录主 Agent 的 task 调用，作为子 span 的“出生证明”
            if ev.kind == "tool_call" and ev.data.get("tool") == "task":
                args = ev.data.get("args", {}) or {}
                pending_task[ev.depth] = {
                    "tool_call_id": ev.data.get("tool_call_id"),
                    "role": args.get("subagent_name") or args.get("role")
                            or args.get("name"),
                }

            # 调整栈：让栈顶 span 的 depth 与当前事件 depth 对齐
            cur = stack[-1]
            if ev.depth > cur.depth:
                # 进入更深层 -> 新建子 span（认领父层最近的 task 信息）
                parent = cur
                info = pending_task.get(ev.depth - 1, {})
                child = SpanNode(
                    agent=ev.agent,
                    depth=ev.depth,
                    spawned_by=info.get("tool_call_id"),
                    task_role=info.get("role") or ev.agent,
                )
                parent.children.append(child)
                stack.append(child)
                cur = child
            else:
                # 回到同层或更浅层 -> 弹栈到匹配 depth
                while len(stack) > 1 and stack[-1].depth > ev.depth:
                    stack.pop()
                cur = stack[-1]
                # 同 depth 但换了 agent（新的一次子任务）-> 另起一个兄弟 span
                if (
                    ev.depth > 0
                    and cur.agent != ev.agent
                    and cur.depth == ev.depth
                ):
                    parent = stack[-2] if len(stack) >= 2 else root
                    info = pending_task.get(ev.depth - 1, {})
                    sibling = SpanNode(
                        agent=ev.agent,
                        depth=ev.depth,
                        spawned_by=info.get("tool_call_id"),
                        task_role=info.get("role") or ev.agent,
                    )
                    parent.children.append(sibling)
                    stack[-1] = sibling
                    cur = sibling

            cur.events.append(ev)
            # 累计该 span 自身的 token
            if ev.kind == "llm_call":
                cur.self_tokens.add(ev.data.get("usage"))

        return root

    # ---- token 汇总 ----

    @staticmethod
    def _sum_tokens(events: list[TraceEvent]) -> TokenUsage:
        total = TokenUsage()
        for ev in events:
            if ev.kind == "llm_call":
                total.add(ev.data.get("usage"))
        return total


def load_run(trace_dir: str, run_id: str) -> RunTrace:
    """便捷函数：加载指定 run。"""
    return TraceReader(trace_dir).load_run(run_id)


def load_latest(trace_dir: str) -> Optional[RunTrace]:
    """便捷函数：加载最近一次 run。"""
    return TraceReader(trace_dir).load_latest()
