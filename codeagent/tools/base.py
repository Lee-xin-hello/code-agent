"""工具层。

Tool 抽象接口 + ToolRegistry 注册表。工具是模型的『手脚』，
每个工具通过 JSON Schema 向模型自描述，模型据此决定调用。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

from ..types import ToolResult


class SideEffect(Enum):
    """工具副作用等级——驱动编排(并行/串行)与权限决策。"""

    READ_ONLY = "read_only"   # 只读：可安全并行（read/list/grep/glob）
    WRITE = "write"           # 写文件：需权限，串行执行（write_file/edit_file）
    EXECUTE = "execute"       # 执行命令：最高风险，需确认（bash）
    META = "meta"             # 元操作：不触碰外部世界（todo_write/task）


class Tool(ABC):
    """工具抽象接口。子类需提供 name / description / parameters(JSON Schema) / execute。"""

    name: str = ""
    description: str = ""
    #: JSON Schema，描述参数结构，供模型理解如何调用
    parameters: dict[str, Any] = {"type": "object", "properties": {}}
    #: 副作用等级，决定能否并行执行以及权限拦截策略
    side_effect: SideEffect = SideEffect.READ_ONLY

    @abstractmethod
    def execute(self, args: dict[str, Any], *, sandbox: "ToolContext") -> ToolResult:
        """执行工具。sandbox 提供工作目录、派生子 Agent 的回调等运行时能力。"""
        raise NotImplementedError

    def schema(self) -> dict[str, Any]:
        """生成暴露给模型的 function-calling schema。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolContext:
    """工具执行时的运行时上下文（沙箱）。

    - workdir：文件操作的根目录边界（写入边界）
    - spawn：派生子 Agent 的回调，供 task 工具使用（解耦工具层与编排层）
    - sandbox_runner：隔离执行后端，供 verify_code 工具在容器/子进程内跑代码
    """

    def __init__(self, workdir: str, spawn=None, depth: int = 0, set_todos=None,
                 sandbox_runner=None):
        self.workdir = workdir
        self._spawn = spawn
        self.depth = depth
        self._set_todos = set_todos
        # 代码验证的隔离执行后端（None 表示未配置，verify_code 会报清晰错误）
        self.sandbox_runner = sandbox_runner

    def spawn_subagent(self, role: str, description: str, expected_output: str = "") -> str:
        if self._spawn is None:
            raise RuntimeError("当前上下文不允许派生子 Agent")
        return self._spawn(role, description, expected_output)

    def set_todos(self, todos: list[dict[str, Any]]) -> None:
        """由 todo_write 工具调用，把 TODO 同步回所属 Agent 的上下文。"""
        if self._set_todos is not None:
            self._set_todos(todos)


class ToolRegistry:
    """工具注册表：注册、查询、按名字集合筛选、批量生成 schema。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError("工具必须有 name")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def schemas_for(self, allowed: list[str]) -> list[dict[str, Any]]:
        """只为某 Agent allowed_tools 中存在的工具生成 schema。"""
        return [self._tools[n].schema() for n in allowed if n in self._tools]
