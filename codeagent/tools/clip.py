"""工具结果按需裁剪。

从源头控制单条 Observation 体积：大结果保头尾、折中段；错误结果不裁剪。
被裁剪的完整内容可交由外部记忆归档、后续按需取回。
"""
from __future__ import annotations

from typing import Callable, Optional

from ..types import ToolResult

DEFAULT_MAX_CHARS = 8000
DEFAULT_MAX_LINES = 400
_HEAD_RATIO = 0.6   # 截断时头部保留比例（头比尾多，因头部通常更重要）


def clip_tool_result(
    result: ToolResult,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_lines: int = DEFAULT_MAX_LINES,
    archive: Optional[Callable[[str], None]] = None,
) -> ToolResult:
    """裁剪过大的工具结果。

    - 错误结果(is_error)：不裁剪，完整回喂供模型纠错。
    - 超字符/行数上限：保头尾、折中段，中段替换为「已截断」提示。
    - archive: 可选回调，把被截断的完整内容归档（供外部记忆取回）。
    """
    if result.is_error:
        return result

    text = result.content or ""
    n_chars = len(text)
    n_lines = text.count("\n") + 1
    if n_chars <= max_chars and n_lines <= max_lines:
        return result

    if archive is not None:
        archive(text)

    # 优先按行裁剪（更符合代码/日志的可读性），行数不超但字符超时按字符裁
    if n_lines > max_lines:
        lines = text.splitlines()
        head_n = int(max_lines * _HEAD_RATIO)
        tail_n = max_lines - head_n
        omitted = n_lines - head_n - tail_n
        clipped = "\n".join(lines[:head_n])
        clipped += f"\n... [已截断 {omitted} 行，完整内容已归档，可用 read_file/检索取回] ...\n"
        clipped += "\n".join(lines[-tail_n:])
    else:
        head_n = int(max_chars * _HEAD_RATIO)
        tail_n = max_chars - head_n
        omitted = n_chars - head_n - tail_n
        clipped = (
            text[:head_n]
            + f"\n... [已截断 {omitted} 字符，完整内容已归档，可用 read_file/检索取回] ...\n"
            + text[-tail_n:]
        )
    return ToolResult(content=clipped, is_error=False)
