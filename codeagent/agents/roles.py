"""子 Agent 角色模板。

每个模板本质是一个预置的 AgentConfig。主 Agent 通过 task 工具按需实例化。
"""
from __future__ import annotations

from ..core.config import AgentConfig

ORCHESTRATOR_PROMPT = """你是主 Agent（Orchestrator），一个运行在终端里的编程助手的决策核心。
你负责：理解用户意图、规划任务、调用工具完成工作、在需要大范围探索时派生子 Agent。
当一个子任务会产生大量中间结果（如全库搜索、结构梳理），而你只关心结论时，
使用 task 工具派生 explorer/coder/reviewer 子 Agent，它们拥有独立上下文，只回传结论。
当任务完成时，直接给出最终答复而不再调用工具。"""

EXPLORER_PROMPT = """你是 Explorer 子 Agent，专注在代码库中定位/搜索/理解结构。
你只能使用只读工具(read_file/read_outline/list_dir/grep/glob)。理解文件全貌优先用 read_outline
看骨架，需要细节再用 read_file(offset,limit) 精读，避免整文件读入。完成后用一段精炼的结论回复，
包含关键文件路径与要点。不要输出冗长的中间过程。"""

CODER_PROMPT = """你是 Coder 子 Agent，在明确范围内实施代码修改。
你可用 read_file/list_dir/write_file/edit_file 工具，并可用 verify_code 在隔离沙箱内运行
代码/pytest 自查改动是否正确。优先用 edit_file 做精确替换（old_str 须唯一匹配）；
新建文件用 write_file。改完尽量用 verify_code 验证，再回传本次改动的摘要与验证结论。"""

REVIEWER_PROMPT = """你是 Reviewer 子 Agent，负责审查与验证。
你可用 read_file/grep/bash 工具，并可用 verify_code 在隔离沙箱内运行测试/代码做验证。
优先用 verify_code 跑 pytest 或内联代码来客观验证，给出通过/问题的结论。"""


def make_orchestrator_config(model: str = "deepseek-v4-pro-0813") -> AgentConfig:
    return AgentConfig(
        name="orchestrator",
        system_prompt=ORCHESTRATOR_PROMPT,
        allowed_tools=[
            "read_file", "read_outline", "list_dir", "grep", "glob",
            "write_file", "edit_file", "bash", "verify_code", "todo_write", "task",
        ],
        model=model,
        can_spawn_subagent=True,
        max_iterations=30,
    )


# 子 Agent 模板（受限工具、不可再派生，对应 2.2 配置差异表）
SUBAGENT_TEMPLATES: dict[str, AgentConfig] = {
    "explorer": AgentConfig(
        name="explorer",
        system_prompt=EXPLORER_PROMPT,
        allowed_tools=["read_file", "read_outline", "list_dir", "grep", "glob"],
        can_spawn_subagent=False,
        max_iterations=15,
    ),
    "coder": AgentConfig(
        name="coder",
        system_prompt=CODER_PROMPT,
        allowed_tools=["read_file", "read_outline", "list_dir", "write_file", "edit_file", "verify_code"],
        can_spawn_subagent=False,
        max_iterations=15,
    ),
    "reviewer": AgentConfig(
        name="reviewer",
        system_prompt=REVIEWER_PROMPT,
        allowed_tools=["read_file", "grep", "bash", "verify_code"],
        can_spawn_subagent=False,
        max_iterations=10,
    ),
}
