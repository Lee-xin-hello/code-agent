"""codeagent —— 参考 Claude Code 的多 Agent 编排式 Coding Agent。

分层架构：
  ① CLI 交互层        -> codeagent/cli.py / demo.py
  ② 编排层            -> agents/
  ③ Agent 内核层      -> core/loop.py
  ④ 工具层            -> tools/
  ⑤ 上下文与记忆层    -> context/
  ⑥ LLM Provider 层   -> providers/
  ⑦ 基础设施层        -> infra/（权限/沙箱/轨迹）
"""

__all__ = ["__version__"]
__version__ = "0.2.0"
