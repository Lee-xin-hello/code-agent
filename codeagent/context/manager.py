"""上下文与记忆层：管理 Agent 上下文的 token 预算与自动压缩。

核心能力：
  - Token 预算：estimate_tokens + needs_compaction（比例阈值预警）
  - Compaction 压缩：保 system、保近期 N 条、折叠中段为上浮摘要，
    严守「不拆散 assistant(tool_calls)↔tool 结果」的 function-calling 不变式。
  - 计数可插拔：缺省用字符近似口径（零依赖、可离线）；
    注入 TokenCounter（见 providers/tokenizer.py）即可精算。

外部记忆见 memory.py；工具结果裁剪见 tools/clip.py。
"""
from __future__ import annotations

from typing import Callable, Optional

from ..providers.tokenizer import TokenCounter
from ..types import Message

# 摘要生成器签名：给定中段消息，返回一段摘要文本
Summarizer = Callable[[list[Message]], str]


class ContextManager:
    """管理单个 Agent 上下文的 token 预算与压缩。"""

    def __init__(
        self,
        token_budget: int = 120_000,
        *,
        compact_threshold: float = 0.8,
        keep_recent: int = 6,
        counter: Optional[TokenCounter] = None,
    ) -> None:
        self.token_budget = token_budget
        self.compact_threshold = compact_threshold  # 超此比例触发压缩
        self.keep_recent = keep_recent               # 压缩时保留的近期消息条数
        # 可插拔 tokenizer：缺省 counter=None 时用「字符近似口径」
        # （合计字符再整除，无结构开销，零依赖、可离线）；
        # 传入 get_token_counter(model) 或任意 TokenCounter 即可启用真实/自定义分词。
        self.counter: Optional[TokenCounter] = counter

    # ---- Token 预算 ----

    def estimate_tokens(self, messages: list[Message]) -> int:
        """估算 token 数。

        - 注入了 counter：委托给可插拔的 TokenCounter（含结构开销/真实分词）。
        - 未注入（默认）：合计字符后整除 2 的近似口径，零依赖。
        """
        if self.counter is not None:
            return self.counter.count_messages(messages)
        chars = 0
        for m in messages:
            chars += len(m.content or "")
            if m.reasoning:
                chars += len(m.reasoning)
            for tc in m.tool_calls:
                chars += len(str(tc.arguments)) + len(tc.name)
        return chars // 2

    def needs_compaction(self, messages: list[Message]) -> bool:
        """是否接近预算上限、需要压缩。"""
        return self.estimate_tokens(messages) > int(self.token_budget * self.compact_threshold)

    # ---- Compaction 摘要压缩 ----

    def compact(
        self,
        messages: list[Message],
        summarizer: Optional[Summarizer] = None,
        on_summary: Optional[Callable[[str], None]] = None,
    ) -> list[Message]:
        """把中段历史折叠为一条上浮摘要，保留 system 与最近 keep_recent 条原文。

        - summarizer: 生成摘要的函数（通常接模型）；缺省用确定性降级摘要。
        - on_summary: 摘要生成后的回调（供把摘要归档到外部记忆）。
        - 不变式：绝不拆散 assistant(tool_calls) 与其对应的 tool 结果消息。
        """
        n = len(messages)
        # 太短无需压缩（首条 system + 近期条数还没超过阈值）
        if n <= self.keep_recent + 1:
            return messages

        has_system = bool(messages) and messages[0].role == "system"
        head = messages[:1] if has_system else []

        cut = n - self.keep_recent            # 近期起点
        # 边界修正：若近期首条是 tool，则向前吸附其配对的 assistant，避免拆散
        cut = self._safe_cut(messages, cut, len(head))
        middle = messages[len(head):cut]
        recent = messages[cut:]

        if not middle:
            return messages

        summary_text = (summarizer or self._fallback_summarize)(middle)
        if on_summary is not None:
            on_summary(summary_text)

        summary_msg = Message(
            role="system",
            name="context_summary",
            content=f"【历史摘要】(已折叠 {len(middle)} 条早期消息)\n{summary_text}",
        )
        return head + [summary_msg] + recent

    @staticmethod
    def _safe_cut(messages: list[Message], cut: int, low: int) -> int:
        """把切点向前移动，直到近期块的首条不是 tool（保证不与其 assistant 拆散）。"""
        while cut > low and messages[cut].role == "tool":
            cut -= 1
        return cut

    @staticmethod
    def _fallback_summarize(middle: list[Message]) -> str:
        """无模型时的确定性摘要：抽取要点（角色 + 内容/工具首行）。"""
        lines: list[str] = []
        for m in middle:
            if m.role == "assistant" and m.tool_calls:
                calls = ", ".join(tc.name for tc in m.tool_calls)
                lines.append(f"- 助手调用工具: {calls}")
            elif m.role == "tool":
                first = (m.content or "").strip().splitlines()
                head = first[0] if first else ""
                lines.append(f"- 工具[{m.name}]结果: {head[:80]}")
            elif m.content:
                first = m.content.strip().splitlines()[0]
                lines.append(f"- {m.role}: {first[:100]}")
        return "\n".join(lines) if lines else "（无可摘要内容）"
