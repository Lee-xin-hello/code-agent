"""权限与安全模型。

在工具『执行前』拦截：副作用越大，控制越严。三档模式 + 危险命令黑名单
构成双重安全防线之一（另一条是文件工具的 _safe_path 路径边界）。
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Any, Callable, Optional

from ..tools.base import SideEffect, Tool


class PermissionDecision(Enum):
    ALLOW = "allow"        # 直接放行
    CONFIRM = "confirm"    # 需用户确认（CLI 层承接；非交互环境由回调决定）
    DENY = "deny"          # 直接拒绝（安全底线）


#: 危险命令模式黑名单——无论何种模式一律拒绝
_DANGEROUS_PATTERNS = [
    r"\brm\s+-rf?\b",                 # rm -rf / rm -r
    r"\brm\s+.*-[a-z]*f",             # rm 各种带 -f 组合
    r"\bmkfs\b",                      # 格式化
    r"\bdd\s+if=",                    # 磁盘 dd
    r":\(\)\s*\{.*\|.*&\s*\}\s*;",    # fork 炸弹 :(){ :|:& };:
    r"\bgit\s+push\s+.*--force",      # 强推
    r"\bgit\s+push\s+.*-f\b",
    r"\bshutdown\b|\breboot\b",       # 关机重启
    r">\s*/dev/sd",                   # 写裸设备
    r"\bchmod\s+-R\s+777\s+/",        # 根目录放权
]
_DANGEROUS_RE = [re.compile(p, re.IGNORECASE) for p in _DANGEROUS_PATTERNS]


class PermissionManager:
    """权限管理器。

    mode:
      - auto  (默认): 只读/元→放行；写→放行；执行→确认；危险命令→拒绝
      - strict:       只读/元→放行；写→确认；执行→确认；危险命令→拒绝
      - yolo:         全放行（危险命令仍拒绝，构成不可逾越的安全底线）

    confirm_cb: 承接 CONFIRM 决策的回调 (tool_name, args)->bool。
      为 None 时（如测试/非交互），CONFIRM 视作拒绝，保证默认安全。

    sandbox_execute_tools: 运行在『强隔离沙箱』内的执行类工具名集合（如 verify_code）。
      因其源码只读挂载、断网、限资源，隔离本身即安全边界，故可直接放行，
      无需人工确认——这让 Agent 能自主验证代码。危险命令黑名单仍对其生效。
    """

    def __init__(self, mode: str = "auto",
                 confirm_cb: Optional[Callable[[str, dict[str, Any]], bool]] = None,
                 sandbox_execute_tools: Optional[set[str]] = None) -> None:
        if mode not in ("auto", "strict", "yolo"):
            raise ValueError(f"未知权限模式：{mode}")
        self.mode = mode
        self.confirm_cb = confirm_cb
        self.sandbox_execute_tools = sandbox_execute_tools or set()

    def is_dangerous(self, command: str) -> bool:
        return any(r.search(command or "") for r in _DANGEROUS_RE)

    def check(self, tool: Tool, args: dict[str, Any]) -> PermissionDecision:
        se = tool.side_effect
        if se in (SideEffect.READ_ONLY, SideEffect.META):
            return PermissionDecision.ALLOW

        if se is SideEffect.EXECUTE:
            if self.is_dangerous(args.get("command", "")):
                return PermissionDecision.DENY
            # 隔离沙箱内的执行工具：隔离即安全，直接放行
            if tool.name in self.sandbox_execute_tools:
                return PermissionDecision.ALLOW
            if self.mode == "yolo":
                return PermissionDecision.ALLOW
            return PermissionDecision.CONFIRM

        # WRITE
        if self.mode == "strict":
            return PermissionDecision.CONFIRM
        return PermissionDecision.ALLOW

    def authorize(self, tool: Tool, args: dict[str, Any]) -> tuple[bool, str]:
        """综合决策：返回 (是否允许执行, 拒绝原因)。

        CONFIRM 时调用 confirm_cb；无回调则默认拒绝（安全优先）。
        """
        decision = self.check(tool, args)
        if decision is PermissionDecision.ALLOW:
            return True, ""
        if decision is PermissionDecision.DENY:
            return False, f"操作被安全策略拒绝（危险命令或越权）：{tool.name}"
        # CONFIRM
        if self.confirm_cb is not None and self.confirm_cb(tool.name, args):
            return True, ""
        return False, f"操作需要确认但未获批准：{tool.name}"
