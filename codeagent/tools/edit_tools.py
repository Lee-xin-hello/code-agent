"""写操作文件工具：write_file / edit_file。

- write_file：覆盖/新建文件，返回 diff 预览。
- edit_file：精确替换，要求 old_str 在文件中唯一匹配（唯一锚点契约），
  抵抗脆弱的行号定位；old_str 不存在或多处匹配则拒绝，让模型重读后重试。

所有路径都被限制在 ToolContext.workdir 内（写入边界）。
"""
from __future__ import annotations

import difflib
import os
from typing import Any

from ..types import ToolResult
from .base import SideEffect, Tool, ToolContext
from .fs_tools import _safe_path


def _make_diff(old: str, new: str, path: str) -> str:
    diff = difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
        n=2,
    )
    text = "".join(diff)
    if len(text) > 2000:
        text = text[:2000] + "\n...(diff 已截断)"
    return text or "(无变化)"


class WriteFileTool(Tool):
    name = "write_file"
    description = "覆盖写入或新建文件（会创建缺失的父目录）。返回变更 diff 预览。"
    side_effect = SideEffect.WRITE
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作目录的文件路径"},
            "content": {"type": "string", "description": "要写入的完整文件内容"},
        },
        "required": ["path", "content"],
    }

    def execute(self, args: dict[str, Any], *, sandbox: ToolContext) -> ToolResult:
        try:
            p = _safe_path(sandbox.workdir, args["path"])
            new_content = args["content"]
            old_content = ""
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8", errors="replace") as f:
                    old_content = f.read()
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(new_content)
            action = "更新" if old_content else "新建"
            diff = _make_diff(old_content, new_content, args["path"])
            return ToolResult(content=f"已{action}文件 {args['path']}\n{diff}")
        except Exception as e:  # noqa: BLE001
            return ToolResult(content=f"写入失败：{e}", is_error=True)


class EditFileTool(Tool):
    name = "edit_file"
    description = (
        "对文件做精确替换：把 old_str 替换为 new_str。要求 old_str 在文件中唯一出现；"
        "若不存在或出现多次则拒绝（请补充上下文使其唯一，或先读文件确认）。new_str 为空即删除该片段。"
    )
    side_effect = SideEffect.WRITE
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作目录的文件路径"},
            "old_str": {"type": "string", "description": "要被替换的原文（须唯一匹配）"},
            "new_str": {"type": "string", "description": "替换后的新文本，空串表示删除"},
        },
        "required": ["path", "old_str", "new_str"],
    }

    def execute(self, args: dict[str, Any], *, sandbox: ToolContext) -> ToolResult:
        try:
            p = _safe_path(sandbox.workdir, args["path"])
            old_str = args["old_str"]
            new_str = args.get("new_str", "")
            if not os.path.exists(p):
                return ToolResult(content=f"文件不存在：{args['path']}", is_error=True)
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            count = content.count(old_str)
            if count == 0:
                return ToolResult(
                    content=f"未找到要替换的内容（old_str 不存在于 {args['path']}），请先读文件确认。",
                    is_error=True,
                )
            if count > 1:
                return ToolResult(
                    content=f"old_str 在 {args['path']} 中出现 {count} 次，非唯一。请补充上下文使其唯一。",
                    is_error=True,
                )
            new_content = content.replace(old_str, new_str, 1)
            with open(p, "w", encoding="utf-8") as f:
                f.write(new_content)
            diff = _make_diff(content, new_content, args["path"])
            return ToolResult(content=f"已编辑文件 {args['path']}\n{diff}")
        except Exception as e:  # noqa: BLE001
            return ToolResult(content=f"编辑失败：{e}", is_error=True)


def build_write_tools() -> list[Tool]:
    return [WriteFileTool(), EditFileTool()]
