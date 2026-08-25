"""代码验证工具 verify_code：在 OS 级隔离沙箱内运行 Python 做验证。

让 Agent 在『OS 级隔离沙箱』中运行 Python 做验证——跑脚本、跑 pytest 或跑内联代码，
拿到 stdout/stderr 与退出码作为 Observation，据此判断代码是否正确、能否收敛。

隔离由平台原生原语提供（不依赖 Docker）：Linux=bubblewrap、macOS=Seatbelt、
Windows=PathGuard（只读副本+Job Object+软断网）。共性：源码只读、限时；
断网 Linux/macOS 为内核级、Windows 为应用层软断网。

与 bash 工具的区别：
  - bash：在宿主机 workdir 直接执行任意 shell 命令，副作用大、需权限确认；
  - verify_code：只在 OS 级隔离沙箱内跑 Python，源码只读、限资源，
    因此在『沙箱模式』下可安全放行，专为『验证』这一高频且安全的场景服务。

三种模式（由参数决定，互斥优先级：code > pytest > script）：
  - code   : 直接执行一段 Python 源码（写入沙箱 /tmp 后 python 运行）
  - pytest : 运行 pytest（可选 target 指定文件/目录，默认当前目录）
  - script : 运行 workdir 内的某个 .py 文件（可带 args）
"""
from __future__ import annotations

import base64
from typing import Any

from ..types import ToolResult
from .base import SideEffect, Tool, ToolContext

_DEFAULT_TIMEOUT = 30
_MAX_TIMEOUT = 120


class VerifyCodeTool(Tool):
    name = "verify_code"
    description = (
        "在 OS 级隔离沙箱内运行 Python 进行验证（源码只读、限资源，Linux/macOS 断网）。用于自查代码是否正确。"
        "三选一：传 code 执行一段内联 Python；传 pytest=true 跑测试（可用 target 指定路径）；"
        "传 script 运行工作目录内的某个 .py 文件（可带 args）。返回 stdout/stderr 与退出码。"
    )
    side_effect = SideEffect.EXECUTE
    parameters = {
        "type": "object",
        "properties": {
            "code": {"type": "string",
                     "description": "要执行的内联 Python 源码（最高优先级）"},
            "pytest": {"type": "boolean",
                       "description": "为 true 时运行 pytest"},
            "target": {"type": "string",
                       "description": "pytest 的目标文件/目录（相对工作目录），默认整个目录"},
            "script": {"type": "string",
                       "description": "要运行的 .py 文件路径（相对工作目录）"},
            "args": {"type": "array", "items": {"type": "string"},
                     "description": "传给 script 的命令行参数"},
            "timeout": {"type": "integer",
                        "description": f"超时秒数，默认 {_DEFAULT_TIMEOUT}，上限 {_MAX_TIMEOUT}"},
        },
    }

    def execute(self, args: dict[str, Any], *, sandbox: ToolContext) -> ToolResult:
        runner = getattr(sandbox, "sandbox_runner", None)
        if runner is None:
            return ToolResult(
                content="未配置隔离沙箱后端（sandbox_runner）。请在构建 Orchestrator 时启用"
                        " enable_sandbox=True 或提供 sandbox_runner。",
                is_error=True,
            )

        timeout = min(int(args.get("timeout", _DEFAULT_TIMEOUT)), _MAX_TIMEOUT)
        argv, label = self._build_argv(args)
        if argv is None:
            return ToolResult(
                content="verify_code 需要 code / pytest / script 三者之一。",
                is_error=True,
            )

        result = runner.run(argv, workdir=sandbox.workdir, timeout=timeout)

        if result.error is not None:  # 后端自身故障（非被测代码错误）
            return ToolResult(content=f"[沙箱后端错误] {result.error}", is_error=True)

        prefix = f"[sandbox={result.backend}] {label} 退出码={result.exit_code}"
        if result.backend == "local":
            prefix += "（注意：OS 级沙箱不可用，已降级为非隔离本地执行）"
        elif result.backend == "pathguard":
            prefix += "（Windows 进程级隔离：源码只读副本+资源限制+软断网[应用层拦截 socket]）"
        body = f"{prefix}\n{'-' * 40}\n{result.output}"
        # 退出码非 0 视为验证未通过（is_error=True 让模型据此改代码）
        return ToolResult(content=body, is_error=not result.ok)

    @staticmethod
    def _build_argv(args: dict[str, Any]) -> tuple[list[str] | None, str]:
        """把参数翻译成沙箱内执行的 argv（不经 shell）。返回 (argv, 人类可读标签)。"""
        code = args.get("code")
        if code:
            # 用 base64 传源码，避免引号/换行在参数层被破坏；在沙箱内解码执行
            b64 = base64.b64encode(code.encode("utf-8")).decode("ascii")
            runner = (
                "import base64,sys;"
                f"exec(compile(base64.b64decode('{b64}').decode('utf-8'),"
                "'<verify>','exec'))"
            )
            return ["python", "-c", runner], "内联代码"

        if args.get("pytest"):
            argv = ["python", "-m", "pytest", "-q"]
            target = args.get("target")
            if target:
                argv.append(str(target))
            return argv, f"pytest{(' ' + str(target)) if args.get('target') else ''}"

        script = args.get("script")
        if script:
            argv = ["python", str(script)]
            extra = args.get("args") or []
            if isinstance(extra, list):
                argv.extend(str(a) for a in extra)
            return argv, f"运行脚本 {script}"

        return None, ""


def build_verify_tool() -> Tool:
    return VerifyCodeTool()
