"""todo_write 工具：维护显式 TODO 列表，使模型规划显式化、可追踪。

属于 META 副作用——不触碰外部世界，只更新主 Agent 上下文里的 todos 状态。
TODO 存于 ToolContext（由编排层挂载 AgentContext.todos）。
"""
from __future__ import annotations

from typing import Any

from ..types import ToolResult
from .base import SideEffect, Tool, ToolContext

_VALID_STATUS = {"pending", "in_progress", "completed", "cancelled"}


class TodoWriteTool(Tool):
    name = "todo_write"
    description = (
        "创建或更新显式 TODO 列表以规划多步任务。每个 todo 含 id / status / content。"
        "status 取值：pending / in_progress / completed / cancelled。同一时刻只应有一个 in_progress。"
    )
    side_effect = SideEffect.META
    parameters = {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "description": "TODO 项数组",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "status": {"type": "string", "enum": sorted(_VALID_STATUS)},
                        "content": {"type": "string"},
                    },
                    "required": ["id", "status", "content"],
                },
            }
        },
        "required": ["todos"],
    }

    def execute(self, args: dict[str, Any], *, sandbox: ToolContext) -> ToolResult:
        todos = args.get("todos", [])
        if not isinstance(todos, list) or not todos:
            return ToolResult(content="todos 不能为空", is_error=True)
        normalized = []
        for t in todos:
            status = t.get("status", "pending")
            if status not in _VALID_STATUS:
                return ToolResult(content=f"非法 status：{status}", is_error=True)
            normalized.append({
                "id": str(t.get("id", "")),
                "status": status,
                "content": str(t.get("content", "")),
            })
        # 挂载到 sandbox 上，由编排层同步回 AgentContext.todos
        sandbox.set_todos(normalized)
        lines = [f"  [{t['status']}] {t['content']}" for t in normalized]
        return ToolResult(content="TODO 已更新：\n" + "\n".join(lines))
