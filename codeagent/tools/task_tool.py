"""task 工具：派生子 Agent。

对模型透明——模型只是调用一个叫 task 的工具；底层由 ToolContext.spawn_subagent
拦截并实例化独立上下文的子 Agent，只回传精炼结论。
"""
from __future__ import annotations

from typing import Any

from ..types import ToolResult
from .base import SideEffect, Tool, ToolContext

# 可派生的子 Agent 角色枚举
TASK_SCHEMA_ENUM = ["explorer", "coder", "reviewer"]


class TaskTool(Tool):
    name = "task"
    side_effect = SideEffect.META
    description = (
        "派生一个拥有独立上下文的子 Agent 来完成一个明确、自包含的子任务"
        "（如大范围代码搜索、结构梳理）。适用于会产生大量中间结果、"
        "但主流程只关心最终结论的场景。子 Agent 完成后只返回精炼结论。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "role": {
                "type": "string",
                "enum": TASK_SCHEMA_ENUM,
                "description": "子 Agent 角色。explorer=探索定位代码；coder=改代码；reviewer=跑测试/审查",
            },
            "description": {
                "type": "string",
                "description": "对子任务的完整、自包含描述。子 Agent 看不到主对话历史，必须包含足够上下文。",
            },
            "expected_output": {
                "type": "string",
                "description": "期望子 Agent 返回什么形式的结论。",
            },
        },
        "required": ["role", "description"],
    }

    def execute(self, args: dict[str, Any], *, sandbox: ToolContext) -> ToolResult:
        role = args.get("role")
        description = args.get("description", "")
        expected = args.get("expected_output", "")
        if role not in TASK_SCHEMA_ENUM:
            return ToolResult(content=f"未知子 Agent 角色：{role}", is_error=True)
        try:
            conclusion = sandbox.spawn_subagent(role, description, expected)
            return ToolResult(content=conclusion)
        except Exception as e:  # noqa: BLE001
            return ToolResult(content=f"子 Agent 执行失败：{e}", is_error=True)
