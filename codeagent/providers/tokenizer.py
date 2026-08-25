"""可插拔 Token 计数器。

两种实现：
  - ApproxTokenCounter：零依赖近似（中英混合 ~2 字符/token + 每条结构开销）
  - TiktokenCounter：安装了 tiktoken 时精算，构造失败自动回退 Approx

ContextManager 通过依赖注入使用 TokenCounter，缺省仍是 Approx（零依赖、可离线）。
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import Message

# 每条消息在真实计费里的固定包裹开销（role、分隔符、function 名等）经验值
_PER_MESSAGE_OVERHEAD = 4


class TokenCounter(ABC):
    """token 计数策略。"""

    @abstractmethod
    def count_text(self, text: str) -> int:
        """统计一段纯文本的 token 数。"""
        raise NotImplementedError

    def count_messages(self, messages: list[Message]) -> int:
        """统计整组消息的 token 数，含每条固定结构开销与 tool_calls。"""
        total = 0
        for m in messages:
            total += _PER_MESSAGE_OVERHEAD
            total += self.count_text(m.content or "")
            if m.reasoning:
                total += self.count_text(m.reasoning)
            if m.name:
                total += self.count_text(m.name)
            for tc in m.tool_calls:
                total += self.count_text(tc.name)
                total += self.count_text(str(tc.arguments))
        return total


class ApproxTokenCounter(TokenCounter):
    """零依赖近似：中英文混合按 ~2 字符/token；空文本记 0。

    即「合计字符 // 2」口径（额外加结构开销；
    结构开销可通过 per_message_overhead=0 关闭）。
    """

    def __init__(self, chars_per_token: float = 2.0) -> None:
        self.chars_per_token = chars_per_token

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        return int(len(text) / self.chars_per_token)


class TiktokenCounter(TokenCounter):
    """基于 tiktoken 的精确计数；未安装或加载失败时由工厂回退到 Approx。"""

    def __init__(self, model: str) -> None:
        import tiktoken  # 延迟导入，未安装时抛 ImportError 由工厂捕获

        try:
            self._enc = tiktoken.encoding_for_model(model)
        except KeyError:
            # 未知模型名用通用编码
            self._enc = tiktoken.get_encoding("cl100k_base")

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        return len(self._enc.encode(text))


def get_token_counter(model: str = "") -> TokenCounter:
    """工厂：能加载真实分词器就用 tiktoken，否则优雅降级到近似计数。"""
    try:
        return TiktokenCounter(model)
    except Exception:  # noqa: BLE001  未安装/加载失败均降级，绝不影响主流程
        return ApproxTokenCounter()
