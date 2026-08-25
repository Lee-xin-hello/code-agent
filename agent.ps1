# codeagent 快速启动脚本
#
# 用法（在任意目录）：
#   D:\coding_agent\agent.ps1                 # 用"当前所在目录"作为工作目录
#   D:\coding_agent\agent.ps1 D:\某个项目      # 显式指定工作目录
#   D:\coding_agent\agent.ps1 --mock          # 透传其它参数给 CLI
#   D:\coding_agent\agent.ps1 D:\proj --mode auto --model qwen-plus
#
# 说明：
#   - agent 代码固定从 $AgentHome 加载，与你当前所在目录无关；
#   - 第一个"不以 - 开头"的参数会被当作工作目录；未提供则用当前目录 (Get-Location)；
#   - 其余参数原样透传给 codeagent.cli。
#   - 默认开启执行轨迹(trace)并落盘到 D:\coding_agent\log；
#     如需自定义可显式传 --trace-dir <路径>，脚本会尊重你的设置。
#   - 默认开启隔离沙箱(--sandbox)，让 verify_code 可用（写完代码能自动验证）。

param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Args
)

$AgentHome = "D:\coding_agent"
$Python = Join-Path $AgentHome ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Host "找不到虚拟环境 Python: $Python" -ForegroundColor Red
    Write-Host "请先在 $AgentHome 下创建 venv 并安装依赖：" -ForegroundColor Yellow
    Write-Host "  python -m venv .venv; .venv\Scripts\python.exe -m pip install -r requirements.txt"
    exit 1
}

# 拆分：第一个非 - 开头的参数作为 workdir，其余透传
$Workdir = $null
$Passthrough = @()
foreach ($a in $Args) {
    if (($null -eq $Workdir) -and ($a -notlike '-*')) {
        $Workdir = $a
    } else {
        $Passthrough += $a
    }
}
if ($null -eq $Workdir) {
    $Workdir = (Get-Location).Path
}

# 默认开启 trace 并固定落盘目录（除非用户显式传了对应参数，则尊重用户）
$DefaultTraceDir = Join-Path $AgentHome "log"
if ($Passthrough -notcontains '--trace') {
    $Passthrough += '--trace'
}
if ($Passthrough -notcontains '--trace-dir') {
    $Passthrough += @('--trace-dir', $DefaultTraceDir)
}
# 确保 log 目录存在
$UsedTraceDir = $DefaultTraceDir
$idx = [Array]::IndexOf($Passthrough, '--trace-dir')
if (($idx -ge 0) -and ($idx + 1 -lt $Passthrough.Count)) {
    $UsedTraceDir = $Passthrough[$idx + 1]
}
if (-not (Test-Path $UsedTraceDir)) {
    New-Item -ItemType Directory -Path $UsedTraceDir -Force | Out-Null
}

# 默认开启隔离沙箱验证（verify_code 可用），除非用户已显式传入
if ($Passthrough -notcontains '--sandbox') {
    $Passthrough += '--sandbox'
}

# 让 Python 能找到 codeagent 包
$env:PYTHONPATH = $AgentHome

& $Python -m codeagent.cli --workdir $Workdir @Passthrough
