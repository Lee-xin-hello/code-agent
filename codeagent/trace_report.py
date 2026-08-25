"""trace 报告 CLI：把一次运行的 trace 渲染成「耗时瀑布 + 成本报表」（纯文本）。

依赖 infra.tracing 的离线读取器（TraceReader/RunTrace），只读不改任何状态。

用法（命令行）：
    # 最近一次运行
    python -m codeagent.trace_report --latest
    # 指定 run_id
    python -m codeagent.trace_report --run-id 20260825_141532_8c829f07
    # 换 trace 目录
    python -m codeagent.trace_report --latest --trace-dir mytraces
    # 列出所有 run
    python -m codeagent.trace_report --list
    # 可配置单价（每 1K token 的美元价；prompt:completion）：
    #   通配默认价
    python -m codeagent.trace_report --latest --price 0.0005:0.0015
    #   按模型指定（可多次），并保留一个默认价
    python -m codeagent.trace_report --latest \\
        --price qwen-plus=0.0008:0.002 --price default=0.0005:0.0015

单价单位统一为「美元 / 1K token」，prompt 与 completion 可分别定价。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Optional

from .infra.tracing import RunTrace, TraceEvent, TraceReader

_DEFAULT_KEY = "default"


# --------------------------------------------------------------------------- #
# 可配置单价
# --------------------------------------------------------------------------- #
@dataclass
class Price:
    """某模型的单价：美元 / 1K token，prompt 与 completion 分开。"""
    prompt_per_1k: float = 0.0
    completion_per_1k: float = 0.0

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens / 1000.0 * self.prompt_per_1k
            + completion_tokens / 1000.0 * self.completion_per_1k
        )


@dataclass
class PriceTable:
    """按模型名索引的单价表；未命中的模型回落到 default（默认全 0，即不计价）。"""
    by_model: dict[str, Price] = field(default_factory=dict)
    default: Price = field(default_factory=Price)

    def price_for(self, model: Optional[str]) -> Price:
        if model and model in self.by_model:
            return self.by_model[model]
        return self.default

    def cost(self, model: Optional[str], prompt_tokens: int,
             completion_tokens: int) -> float:
        return self.price_for(model).cost(prompt_tokens, completion_tokens)

    @property
    def has_pricing(self) -> bool:
        """是否配置了任何非零单价（否则报表里成本列会标注『未配置』）。"""
        prices = list(self.by_model.values()) + [self.default]
        return any(p.prompt_per_1k or p.completion_per_1k for p in prices)


def parse_price_spec(specs: Optional[list[str]]) -> PriceTable:
    """解析命令行 --price 参数为 PriceTable。

    支持两种写法（可混用、可多次）：
      - "0.0005:0.0015"                 -> 设为 default 单价
      - "model=0.0005:0.0015"           -> 设为该模型单价（model=='default' 亦可）
    冒号左为 prompt、右为 completion（美元 / 1K token）。
    """
    table = PriceTable()
    if not specs:
        return table
    for spec in specs:
        model = _DEFAULT_KEY
        body = spec
        if "=" in spec:
            model, body = spec.split("=", 1)
            model = model.strip()
        if ":" not in body:
            raise ValueError(
                f"无效单价 '{spec}'，应为 'prompt:completion' 或 'model=prompt:completion'"
            )
        p_str, c_str = body.split(":", 1)
        price = Price(prompt_per_1k=float(p_str), completion_per_1k=float(c_str))
        if model == _DEFAULT_KEY:
            table.default = price
        else:
            table.by_model[model] = price
    return table


# --------------------------------------------------------------------------- #
# 从 trace 事件里抽取「步骤」用于耗时瀑布
# --------------------------------------------------------------------------- #
@dataclass
class Step:
    """瀑布里的一行：一个可计时的步骤（LLM 调用或工具调用）。"""
    label: str          # 展示名，如 "llm_call(qwen)" / "read_file"
    depth: int
    agent: str
    ms: float           # 耗时（毫秒）


def _tool_durations(events: list[TraceEvent]) -> dict[str, float]:
    """用 tool_call 与其配对 tool_result 的 mono 差，估算每个工具调用耗时（毫秒）。

    以 tool_call_id 配对；缺失配对则跳过（不计耗时）。
    """
    starts: dict[str, float] = {}
    durations: dict[str, float] = {}
    for ev in events:
        tcid = ev.data.get("tool_call_id")
        if ev.kind == "tool_call" and tcid:
            starts[tcid] = ev.mono
        elif ev.kind == "tool_result" and tcid and tcid in starts:
            durations[tcid] = max(0.0, (ev.mono - starts[tcid]) * 1000.0)
    return durations


def extract_steps(trace: RunTrace) -> list[Step]:
    """把事件流抽成瀑布步骤：每次 llm_call（用 latency_ms）+ 每个工具调用（用 mono 差）。"""
    durations = _tool_durations(trace.events)
    steps: list[Step] = []
    for ev in trace.events:
        if ev.kind == "llm_call":
            model = ev.data.get("model") or ""
            short = model.split("/")[-1] if model else "?"
            steps.append(Step(
                label=f"llm_call({short})",
                depth=ev.depth,
                agent=ev.agent,
                ms=float(ev.data.get("latency_ms", 0.0) or 0.0),
            ))
        elif ev.kind == "tool_call":
            tcid = ev.data.get("tool_call_id")
            ms = durations.get(tcid, 0.0) if tcid else 0.0
            steps.append(Step(
                label=str(ev.data.get("tool", "tool")),
                depth=ev.depth,
                agent=ev.agent,
                ms=ms,
            ))
    return steps


# --------------------------------------------------------------------------- #
# 渲染：耗时瀑布（纯文本条形图）
# --------------------------------------------------------------------------- #
def render_waterfall(trace: RunTrace, *, bar_width: int = 30) -> str:
    """把步骤按顺序画成文本条形图，条长正比于耗时，直观看出哪步最慢。"""
    steps = extract_steps(trace)
    lines = ["== 耗时瀑布 (waterfall) =="]
    if not steps:
        lines.append("(无可计时步骤)")
        return "\n".join(lines)

    max_ms = max((s.ms for s in steps), default=0.0) or 1.0
    total_ms = sum(s.ms for s in steps)
    label_w = min(40, max(len(f"{'  ' * s.depth}{s.label}") for s in steps))
    slowest = max(steps, key=lambda s: s.ms)

    for s in steps:
        name = f"{'  ' * s.depth}{s.label}"
        filled = int(round(s.ms / max_ms * bar_width)) if max_ms else 0
        bar = "#" * filled + "-" * (bar_width - filled)
        mark = "  <= slowest" if s is slowest and s.ms > 0 else ""
        lines.append(f"{name:<{label_w}} |{bar}| {s.ms:8.2f} ms{mark}")

    lines.append("-" * (label_w + bar_width + 18))
    lines.append(f"{'total (sum of steps)':<{label_w}} {'':>{bar_width + 2}} {total_ms:8.2f} ms")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 渲染：成本报表（按 Agent / 模型汇总 token 与费用）
# --------------------------------------------------------------------------- #
@dataclass
class _CostRow:
    key: str            # "agent | model"
    agent: str
    model: str
    calls: int = 0
    prompt: int = 0
    completion: int = 0
    total: int = 0
    cost: float = 0.0


def _collect_cost_rows(trace: RunTrace, prices: PriceTable) -> list[_CostRow]:
    """按 (agent, model) 聚合所有 llm_call 的 token 与费用。"""
    rows: dict[str, _CostRow] = {}
    for ev in trace.events:
        if ev.kind != "llm_call":
            continue
        model = ev.data.get("model") or "?"
        key = f"{ev.agent}|{model}"
        row = rows.setdefault(key, _CostRow(key=key, agent=ev.agent, model=model))
        usage = ev.data.get("usage") or {}
        p = int(usage.get("prompt_tokens", 0) or 0)
        c = int(usage.get("completion_tokens", 0) or 0)
        t = int(usage.get("total_tokens", 0) or 0) or (p + c)
        row.calls += 1
        row.prompt += p
        row.completion += c
        row.total += t
        row.cost += prices.cost(model, p, c)
    return sorted(rows.values(), key=lambda r: (r.agent, r.model))


def render_cost_report(trace: RunTrace, prices: PriceTable) -> str:
    """成本报表：逐 (agent, model) 一行，末尾汇总。未配置单价时成本列标注提示。"""
    rows = _collect_cost_rows(trace, prices)
    lines = ["== 成本报表 (cost report) =="]
    if not rows:
        lines.append("(无 LLM 调用)")
        return "\n".join(lines)

    priced = prices.has_pricing
    header = f"{'agent':<16}{'model':<18}{'calls':>6}{'prompt':>9}{'compl':>8}{'total':>8}{'cost($)':>12}"
    lines.append(header)
    lines.append("-" * len(header))

    tot_calls = tot_p = tot_c = tot_t = 0
    tot_cost = 0.0
    for r in rows:
        cost_str = f"{r.cost:.6f}" if priced else "n/a"
        lines.append(
            f"{r.agent[:15]:<16}{r.model[:17]:<18}{r.calls:>6}"
            f"{r.prompt:>9}{r.completion:>8}{r.total:>8}{cost_str:>12}"
        )
        tot_calls += r.calls
        tot_p += r.prompt
        tot_c += r.completion
        tot_t += r.total
        tot_cost += r.cost

    lines.append("-" * len(header))
    total_cost_str = f"{tot_cost:.6f}" if priced else "n/a"
    lines.append(
        f"{'TOTAL':<16}{'':<18}{tot_calls:>6}"
        f"{tot_p:>9}{tot_c:>8}{tot_t:>8}{total_cost_str:>12}"
    )
    if not priced:
        lines.append("(未配置单价：用 --price 传入，例如 --price 0.0005:0.0015)")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 组合完整报告
# --------------------------------------------------------------------------- #
def render_report(trace: RunTrace, prices: PriceTable) -> str:
    """完整报告 = 树状轨迹 + 耗时瀑布 + 成本报表。"""
    parts = [
        trace.render_tree(),
        "",
        render_waterfall(trace),
        "",
        render_cost_report(trace, prices),
    ]
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m codeagent.trace_report",
        description="把一次运行的 trace 渲染成耗时瀑布 + 成本报表（纯文本）。",
    )
    p.add_argument("--trace-dir", default="traces",
                   help="trace 落盘目录（默认 traces）")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--latest", action="store_true", help="报告最近一次运行")
    g.add_argument("--run-id", help="报告指定 run_id")
    g.add_argument("--list", action="store_true", help="列出所有 run_id 后退出")
    p.add_argument(
        "--price", action="append", metavar="[MODEL=]P:C",
        help="单价（美元/1K token）；prompt:completion。可多次，或 model=prompt:completion。",
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    reader = TraceReader(args.trace_dir)

    if args.list:
        runs = reader.list_runs()
        if not runs:
            print(f"(目录 {args.trace_dir} 下没有 trace)")
        else:
            print(f"{len(runs)} 个 run（{args.trace_dir}）：")
            for r in runs:
                print(f"  {r}")
        return 0

    try:
        prices = parse_price_spec(args.price)
    except ValueError as e:
        print(f"错误：{e}")
        return 2

    if args.run_id:
        trace = reader.load_run(args.run_id)
    else:
        # 默认（含 --latest）都取最近一次
        trace = reader.load_latest()
        if trace is None:
            print(f"(目录 {args.trace_dir} 下没有 trace，无法生成报告)")
            return 1

    print(render_report(trace, prices))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
