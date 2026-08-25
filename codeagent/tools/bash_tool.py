"""bash 执行工具。

在 workdir 内执行 shell 命令，带超时防挂起；受 PermissionManager 拦截
（危险命令拒绝、执行需确认）。stdout/stderr 合并截断后作为 Observation 回喂。
"""
from __future__ import annotations

import os
import subprocess
from typing import Any

from ..types import ToolResult
from .base import SideEffect, Tool, ToolContext

_MAX_OUTPUT = 4000
_DEFAULT_TIMEOUT = 30


class BashTool(Tool):
    name = "bash"
    description = "在工作目录内执行一条 shell 命令，返回合并后的标准输出/错误。带超时保护。"
    side_effect = SideEffect.EXECUTE
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "要执行的 shell 命令"},
            "timeout": {"type": "integer", "description": f"超时秒数，默认 {_DEFAULT_TIMEOUT}"},
        },
        "required": ["command"],
    }

    def execute(self, args: dict[str, Any], *, sandbox: ToolContext) -> ToolResult:
        command = args.get("command", "")
        if not command.strip():
            return ToolResult(content="空命令", is_error=True)
        timeout = int(args.get("timeout", _DEFAULT_TIMEOUT))
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=os.path.realpath(sandbox.workdir),
                capture_output=True,
                text=True,
                timeout=timeout,
                encoding="utf-8",
                errors="replace",
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            if len(out) > _MAX_OUTPUT:
                out = out[:_MAX_OUTPUT] + f"\n...(输出已截断，退出码 {proc.returncode})"
            out = out.strip() or f"(无输出，退出码 {proc.returncode})"
            return ToolResult(content=out, is_error=proc.returncode != 0)
        except subprocess.TimeoutExpired:
            return ToolResult(content=f"命令超时（>{timeout}s）已终止", is_error=True)
        except Exception as e:  # noqa: BLE001
            return ToolResult(content=f"执行失败：{e}", is_error=True)
