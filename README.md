# codeagent

一个运行在终端里的多 Agent 编排式编程助手（Coding Agent），设计参考 Claude Code：你用自然语言描述需求，Agent 自主完成「理解代码库 → 规划任务 → 读写/编辑文件 → 执行命令 → 沙箱内验证 → 汇报」的完整闭环。

- **ReAct 主循环**：思考 → 调用工具 → 观察结果 → 再思考，模型动态决策而非固定流程
- **多 Agent 编排**：主 Agent（Orchestrator）按需派生 explorer / coder / reviewer 子 Agent，各自独立上下文，只回传精炼结论
- **全屏 TUI**：基于 [Textual](https://github.com/Textualize/textual) 的终端界面，气泡对话、Thought 折叠、工具轨迹实时展示
- **安全防线**：三档权限模式 + 危险命令黑名单 + 文件路径边界（禁止越出工作目录）
- **OS 级沙箱验证**：不依赖 Docker，Agent 可在隔离沙箱内跑 Python / pytest 自查改动
- **上下文可持续**：Token 预算、历史自动压缩、工具结果裁剪、外部记忆检索四重协同，长会话不爆窗口
- **可插拔 Provider**：DashScope / OpenAI 兼容端点 / Mock（离线）任意切换，上层零改动
- **完整轨迹落盘**：每次运行生成 JSONL trace，可离线回放、生成耗时瀑布与成本报表

## 目录

- [安装](#安装)
- [快速开始](#快速开始)
- [CLI 参数](#cli-参数)
- [工具集](#工具集)
- [权限模式](#权限模式)
- [沙箱验证](#沙箱验证)
- [上下文管理](#上下文管理)
- [执行轨迹与成本分析](#执行轨迹与成本分析)
- [作为库使用](#作为库使用)
- [项目结构](#项目结构)

## 安装

要求 Python 3.10+。

```bash
git clone <你的仓库地址>
cd codeagent
python -m venv .venv

# Windows
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Linux / macOS
.venv/bin/python -m pip install -r requirements.txt
```

调用真实模型需设置 API Key：

```bash
set DASHSCOPE_API_KEY=sk-xxx        # Windows (cmd)
$env:DASHSCOPE_API_KEY = "sk-xxx"   # PowerShell
export DASHSCOPE_API_KEY=sk-xxx     # Linux / macOS
```

没有 Key 也能跑：`--mock` 使用离线 MockProvider，或运行 `demo.py`。

## 快速开始

### 交互式 TUI（推荐）

```bash
python -m codeagent.cli --workdir D:\your-project
```

进入全屏界面后直接对话，例如「帮我看看这个项目的结构，然后给 utils 加个单元测试」。TUI 内置斜杠命令：

| 命令 | 作用 |
| --- | --- |
| `/help` | 查看帮助 |
| `/mode` | 切换权限模式（auto / strict / yolo） |
| `/cwd <路径>` | 切换工作目录（不必退出重启） |
| `/clear` | 清空对话 |
| `/exit` | 退出 |

### 离线演示

```bash
python demo.py           # 离线（MockProvider）：主 Agent 派生 explorer 搜索并整合结论
python demo.py --real    # 真实模型
python demo.py --stage3  # 工具编排/权限拦截演示
python demo.py --stage4  # 上下文压缩/外部记忆演示
python demo.py --stage5  # Provider 层（重试/流式/协议归一）演示
```

### Windows 快速启动

仓库附带 `agent.ps1`，可在任意目录一键启动（默认开启沙箱与轨迹落盘）：

```powershell
D:\codeagent\agent.ps1                 # 用当前目录作为工作目录
D:\codeagent\agent.ps1 D:\your-project # 显式指定工作目录
```

> 脚本内硬编码了本机安装路径（`$AgentHome`），换机器请先修改。

## CLI 参数

```
python -m codeagent.cli [OPTIONS]

--workdir PATH    Agent 的工作目录（默认当前目录）
--model NAME      模型名（默认 deepseek-v4-pro-0813）
--mode MODE       权限模式：auto / strict / yolo（默认 yolo）
--mock            离线模式：使用 MockProvider，无需 API Key
--sandbox         启用 OS 级隔离沙箱（verify_code 可用）
--trace           落盘执行轨迹（JSONL）
--trace-dir PATH  轨迹落盘目录（默认 traces/）
```

## 工具集

| 工具 | 副作用 | 说明 |
| --- | --- | --- |
| `read_file` | 只读 | 分页读文件：支持 `offset`/`limit`，带行号与续读提示，避免大文件撑爆上下文 |
| `read_outline` | 只读 | 用 AST 抽取 Python 文件骨架（类/函数签名 + 行号），几十行看清一个 2000 行文件 |
| `list_dir` / `glob` | 只读 | 列目录 / 按通配递归找文件 |
| `grep` | 只读 | 按正则搜文件内容 |
| `write_file` / `edit_file` | 写 | 新建/覆盖文件；精确替换（要求 old_str 唯一匹配，抵抗行号漂移），返回 diff 预览 |
| `bash` | 执行 | 在工作目录内执行 shell 命令（带超时、输出截断、黑名单拦截） |
| `verify_code` | 执行 | 在 OS 级隔离沙箱内跑内联 Python / pytest / 脚本，自查改动 |
| `todo_write` | 元操作 | 维护显式 TODO 列表，规划多步任务 |
| `task` | 元操作 | 派生子 Agent（explorer / coder / reviewer） |

一批只读/元操作工具会自动**并行执行**；含写/执行则串行保证副作用顺序。单个工具失败不影响同批其他调用，失败结果照常回喂给模型自行纠错。

## 权限模式

| 模式 | 只读/元 | 写文件 | 执行命令 | 危险命令 |
| --- | --- | --- | --- | --- |
| `auto` | 放行 | 放行 | 确认 | 拒绝 |
| `strict` | 放行 | 确认 | 确认 | 拒绝 |
| `yolo` | 放行 | 放行 | 放行 | 拒绝 |

危险命令（`rm -rf`、`git push --force`、fork 炸弹等）在任何模式下都**无条件拒绝**；所有文件工具的路径被限制在工作目录内，阻止目录穿越。

## 沙箱验证

启用 `--sandbox` 后，`verify_code` 在 OS 原生隔离环境中运行代码（不依赖 Docker），因「隔离即安全」而无需人工确认，Agent 得以自主「改代码 → 验证 → 修正」闭环：

| 平台 | 后端 | 隔离手段 |
| --- | --- | --- |
| Linux | Bubblewrap | namespace 全隔离、源码只读挂载、内核级断网 |
| macOS | Seatbelt | SBPL 策略默认拒绝一切、仅放行必要项、拒网 |
| Windows | PathGuard | 临时只读副本 + Job Object 资源限制 + 应用层软断网 |
| 兜底 | Local | 无 OS 沙箱时降级为本地子进程（仅超时保护，明确标注非隔离） |

## 上下文管理

长会话下上下文窗口是稀缺资源，四重机制协同保证「不溢出且不丢信息」：

1. **Token 预算**：每轮检查占用，超阈值（默认 80%）触发压缩
2. **Compaction 压缩**：保 system 与近期消息原文，中段历史折叠为一条上浮摘要（严守 assistant↔tool 配对不变式）
3. **结果裁剪**：单条工具结果超过 400 行 / 8000 字符时保头尾折中段，被裁内容归档可取回；错误结果不裁剪
4. **外部记忆**：压缩摘要与被裁内容归档到 MemoryStore，任务开始时按关键词检索注入

## 执行轨迹与成本分析

`--trace` 开启后，每次运行生成一份轨迹文件（默认 `traces/{run_id}.jsonl`；Windows 快速启动脚本 `agent.ps1` 默认落盘到 `log/`），记录全部事件：模型思考、LLM 调用耗时与 token 用量、每次工具调用及其完整结果、上下文压缩、子 Agent 派生——主/子 Agent 通过同一 run_id 串联成完整轨迹。

### 查看报告（推荐）：耗时瀑布 + 成本报表

用内置的 `trace_report` 把一次运行渲染成纯文本报告：

```bash
python -m codeagent.trace_report --trace-dir log --list                        # 列出所有历史运行
python -m codeagent.trace_report --trace-dir log --latest                      # 最近一次的完整报告
python -m codeagent.trace_report --trace-dir log --run-id 20260825_170910_...  # 指定某次运行
python -m codeagent.trace_report --trace-dir log --latest --price 0.001:0.002  # 按单价计算成本
```

`--price` 格式为 `prompt:completion`（美元 / 1K token），可多次传入或按模型区分（`--price deepseek-v4-pro-0813=0.001:0.002`）。

报告示例（节选）：

```
run_id=20260825_170910_a3df8608  total_tokens=174685 (prompt=170874, completion=3811, llm_calls=11)

== 耗时瀑布 (waterfall) ==
llm_call(deepseek-v4-pro-0813) |##----------------------------|  1871.53 ms
list_dir                       |------------------------------|     3.69 ms
read_file                      |------------------------------|    37.22 ms
llm_call(deepseek-v4-pro-0813) |######------------------------|  6042.58 ms
bash                           |------------------------------|    61.75 ms
llm_call(deepseek-v4-pro-0813) |##############################| 29321.76 ms  <= slowest
------------------------------------------------------------------------------
total (sum of steps)                                            76984.13 ms

== 成本报表 (cost report) ==
agent           model              calls   prompt   compl   total     cost($)
-----------------------------------------------------------------------------
orchestrator    deepseek-v4-pro-0     11   170874    3811  174685         n/a
-----------------------------------------------------------------------------
TOTAL                                 11   170874    3811  174685         n/a
```

一眼可见：哪一步 LLM 调用最慢（自动标记 `<= slowest`）、token 花在哪、按单价折算花了多少钱——适合事后分析与性能调优。

### 查看原始 JSONL（逐事件审计)

轨迹是标准 JSONL，每行一个事件（`reasoning` / `tool_call` / `tool_result` 含完整原文 / `llm_call` 含 usage / `final` 等），可直接打开排查「当时工具返回了什么、模型想了什么」。

> **Windows 提示**：PowerShell 5.1 下运行 `trace_report` 建议加 `-X utf8` 避免中文乱码：
> `python -X utf8 -m codeagent.trace_report --trace-dir log --latest`

## 作为库使用

```python
from codeagent.builder import build_orchestrator
from codeagent.providers.dashscope_provider import DashScopeProvider

orch = build_orchestrator(
    DashScopeProvider(),          # 或 OpenAIProvider / MockProvider
    workdir="D:/your-project",
    model="deepseek-v4-pro-0813",
    permission_mode="auto",
    enable_sandbox=True,          # 启用 OS 级沙箱验证
    enable_trace=True,
    trace_dir="traces",
)

answer = orch.run("这个项目的入口在哪？给 main 加上命令行参数解析")
print(answer)

# 多轮对话：上下文累积，直接继续 run
answer2 = orch.run("再给它加上 --verbose 选项")
```

## 项目结构

```
codeagent/
├── core/
│   ├── loop.py            ReAct 主循环（AgentLoop）
│   └── config.py          Agent 配置与运行时上下文
├── agents/
│   ├── orchestrator.py    主 Agent 编排 + 子 Agent 派生
│   └── roles.py           角色模板（explorer / coder / reviewer）
├── tools/
│   ├── base.py            Tool 抽象 / ToolRegistry / 副作用分级
│   ├── fs_tools.py        只读工具（read_file 分页 / read_outline / grep / glob）
│   ├── edit_tools.py      写工具（write / edit 精确替换，含路径边界）
│   ├── bash_tool.py       命令执行
│   ├── verify_tool.py     沙箱内代码验证
│   ├── todo_tool.py       显式 TODO
│   ├── task_tool.py       子 Agent 派生
│   └── clip.py            工具结果裁剪
├── context/
│   ├── manager.py         Token 预算 + Compaction 压缩
│   └── memory.py          外部记忆（存储/检索/注入/持久化）
├── providers/
│   ├── base.py            LLMProvider 端口 + 流式默认降级
│   ├── protocol.py        function-calling 协议归一 + 流式累积器
│   ├── errors.py          错误分类 + 指数退避重试
│   ├── tokenizer.py       可插拔 TokenCounter
│   ├── mock_provider.py   离线脚本化后端（测试/demo）
│   ├── dashscope_provider.py
│   └── openai_provider.py
├── infra/
│   ├── permissions.py     权限模型（模式 + 危险命令黑名单）
│   ├── sandbox.py         OS 级沙箱后端（bwrap / seatbelt / pathguard / local）
│   └── tracing.py         JSONL 轨迹落盘
├── cli.py                 交互式 TUI（Textual）
├── trace_report.py        轨迹回放：耗时瀑布 + 成本报表
├── builder.py             组装工厂：一行构建可运行的 Orchestrator
└── types.py               公共数据类型（Message / ToolCall / ToolResult / LLMResponse）
```

## 扩展

- **加工具**：继承 `Tool`，实现 `execute` 并声明 `side_effect`，注册进 `ToolRegistry`——循环/权限/Provider 均无需改动
- **换模型后端**：实现 `LLMProvider`（`chat` 必需，`stream_chat` 可选）
- **换 tokenizer**：向 `ContextManager` 注入 `TokenCounter`
- **加子 Agent 角色**：在 `SUBAGENT_TEMPLATES` 里加一个 `AgentConfig`
- **订阅运行事件**：向 `build_orchestrator` 传 `on_event` 回调
