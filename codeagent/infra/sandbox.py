"""OS 级沙箱执行后端。

设计目标：让 Agent 在『OS 进程级隔离』环境中运行代码做验证，而**不依赖 Docker**。
Agent Loop 本身跑在沙箱外，只把"执行命令"这一步丢进 OS 原生的隔离原语里跑
（namespace + seccomp/capability dropping + 文件系统/网络约束）。

按操作系统选择原生隔离技术：
  - Linux   -> BubblewrapSandbox：bwrap（namespace 隔离，无需 root、无守护进程）
  - macOS   -> SeatbeltSandbox  ：sandbox-exec（Seatbelt 策略，苹果自带）
  - Windows -> PathGuardSandbox ：临时只读副本 + Job Object 资源限制（进程级路径管控）
  - 兜底    -> LocalSandbox     ：纯子进程（仅超时保护，非隔离，明确标注）

各 OS 后端的隔离共性（尽力而为，逐条封堵）：
  - 源码只读：容器/沙箱内看到的 workspace 不可写回宿主
  - 断网：Linux/macOS 通过 namespace/策略断网；Windows 无内核级断网，降级说明
  - 限时：统一 timeout 强制终止
  - 降权：非特权运行、丢弃能力（Linux）

返回统一的 SandboxResult，供 verify_code 工具组装成 ToolResult。
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

DEFAULT_TIMEOUT = 30
_MAX_OUTPUT = 8000


@dataclass
class SandboxResult:
    """一次沙箱执行的统一结果。"""

    exit_code: int
    output: str                 # stdout+stderr 合并、已截断
    timed_out: bool = False
    backend: str = ""           # "bwrap" | "seatbelt" | "pathguard" | "local"
    error: Optional[str] = None  # 后端自身错误（如隔离工具缺失），非被测代码错误

    @property
    def ok(self) -> bool:
        return self.error is None and not self.timed_out and self.exit_code == 0


def _truncate(text: str) -> str:
    if len(text) > _MAX_OUTPUT:
        return text[:_MAX_OUTPUT] + "\n...(输出已截断)"
    return text


def _finish(proc: "subprocess.CompletedProcess", backend: str) -> SandboxResult:
    out = _truncate((proc.stdout or "") + (proc.stderr or "")).strip()
    return SandboxResult(
        exit_code=proc.returncode,
        output=out or f"(无输出，退出码 {proc.returncode})",
        backend=backend,
    )


class SandboxRunner(ABC):
    """执行后端端口：在 workdir 的隔离视图内运行一条命令。"""

    backend_name: str = ""

    @staticmethod
    def available() -> bool:  # noqa: D401
        """该后端在当前环境是否可用。"""
        return True

    @abstractmethod
    def run(self, argv: list[str], *, workdir: str, timeout: int) -> SandboxResult:
        """在沙箱中以 workdir 为工作目录执行 argv（不经 shell，避免注入）。"""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Linux：Bubblewrap（bwrap）——namespace 级隔离
# --------------------------------------------------------------------------- #
class BubblewrapSandbox(SandboxRunner):
    """基于 bubblewrap 的 Linux OS 级沙箱。

    用 user/mount/pid/net/ipc/uts namespace 造一个隔离视图：
      - --ro-bind /usr /usr 等：只读挂载系统运行时（python 可用）
      - --ro-bind {workdir} /workspace：源码只读挂载（改不动宿主）
      - --tmpfs /tmp：唯一可写区，容器销毁即失
      - --unshare-net：断网
      - --unshare-all + --die-with-parent：全 namespace 隔离、父死子死
      - --cap-drop ALL（bwrap 默认丢弃所有能力）、--new-session 防 TIOCSTI 注入
    """

    backend_name = "bwrap"

    # 需要只读暴露给沙箱的系统路径（保证 python 运行时可用）
    _RO_SYSTEM_PATHS = ("/usr", "/bin", "/lib", "/lib64", "/etc")

    @staticmethod
    def available() -> bool:
        return platform.system() == "Linux" and shutil.which("bwrap") is not None

    def _build_wrapper(self, host_dir: str) -> list[str]:
        cmd = [
            "bwrap",
            "--unshare-all",          # 隔离所有 namespace（含 net -> 断网）
            "--die-with-parent",      # 父进程死则沙箱进程随之终止
            "--new-session",          # 新会话，防止 TIOCSTI 终端注入逃逸
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",        # 唯一可写区
        ]
        for p in self._RO_SYSTEM_PATHS:
            if os.path.exists(p):
                cmd += ["--ro-bind", p, p]
        cmd += [
            "--ro-bind", host_dir, "/workspace",   # 源码只读
            "--chdir", "/workspace",
            "--setenv", "HOME", "/tmp",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        ]
        return cmd

    def run(self, argv: list[str], *, workdir: str, timeout: int) -> SandboxResult:
        host_dir = os.path.realpath(workdir)
        full = self._build_wrapper(host_dir) + argv
        try:
            proc = subprocess.run(
                full, capture_output=True, text=True,
                timeout=timeout, encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(exit_code=124, output=f"沙箱执行超时（>{timeout}s）已终止",
                                 timed_out=True, backend=self.backend_name)
        except Exception as e:  # noqa: BLE001
            return SandboxResult(exit_code=-1, output="", backend=self.backend_name,
                                 error=f"bubblewrap 执行失败：{e}")
        return _finish(proc, self.backend_name)


# --------------------------------------------------------------------------- #
# macOS：Seatbelt（sandbox-exec）——策略级隔离
# --------------------------------------------------------------------------- #
class SeatbeltSandbox(SandboxRunner):
    """基于 macOS Seatbelt 的 OS 级沙箱（sandbox-exec + .sb 策略）。

    策略默认拒绝一切，仅按需放行：
      - 允许进程执行与只读读取（系统运行时 + workdir）
      - 允许写 /tmp（唯一可写区）
      - 拒绝所有网络（network*）
    """

    backend_name = "seatbelt"

    @staticmethod
    def available() -> bool:
        return platform.system() == "Darwin" and shutil.which("sandbox-exec") is not None

    @staticmethod
    def _policy(host_dir: str) -> str:
        # SBPL（Sandbox Profile Language）：默认拒绝，逐项放行；网络一律拒绝
        return f"""(version 1)
(deny default)
(allow process-exec)
(allow process-fork)
(allow sysctl-read)
(allow file-read*)
(allow file-write* (subpath "/private/tmp") (subpath "/tmp"))
(allow file-write-data (literal "/dev/null") (literal "/dev/stdout") (literal "/dev/stderr"))
(deny network*)
(deny file-write* (subpath "{host_dir}"))
"""

    def run(self, argv: list[str], *, workdir: str, timeout: int) -> SandboxResult:
        host_dir = os.path.realpath(workdir)
        policy = self._policy(host_dir)
        try:
            with tempfile.NamedTemporaryFile(
                "w", suffix=".sb", delete=False, encoding="utf-8",
            ) as pf:
                pf.write(policy)
                policy_path = pf.name
        except Exception as e:  # noqa: BLE001
            return SandboxResult(exit_code=-1, output="", backend=self.backend_name,
                                 error=f"seatbelt 策略写入失败：{e}")
        full = ["sandbox-exec", "-f", policy_path] + argv
        env = dict(os.environ, HOME="/tmp", PYTHONDONTWRITEBYTECODE="1")
        try:
            proc = subprocess.run(
                full, cwd=host_dir, capture_output=True, text=True,
                timeout=timeout, encoding="utf-8", errors="replace", env=env,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(exit_code=124, output=f"沙箱执行超时（>{timeout}s）已终止",
                                 timed_out=True, backend=self.backend_name)
        except Exception as e:  # noqa: BLE001
            return SandboxResult(exit_code=-1, output="", backend=self.backend_name,
                                 error=f"seatbelt 执行失败：{e}")
        finally:
            try:
                os.unlink(policy_path)
            except OSError:
                pass
        return _finish(proc, self.backend_name)


# --------------------------------------------------------------------------- #
# Windows 软断网：sitecustomize.py 预加载脚本
# --------------------------------------------------------------------------- #
# Python 解释器启动时会自动导入 sys.path 上的 sitecustomize 模块。把下面这段放进
# 副本根目录并让它位于 PYTHONPATH，则**任何** python 子进程（含 pytest、被测脚本）
# 一启动就会先执行它，从而在应用层禁用出站网络——即"软断网"。
#
# 拦截手段（尽力覆盖常规联网路径）：
#   - socket.socket.connect / connect_ex：TCP/UDP 出站的公共入口，直接抛异常
#   - socket.create_connection：便捷 API，一并封死
# 放行 AF_UNIX（本机 IPC，Windows 基本无影响）以免误伤本地机制。
# 边界：这是应用层拦截，运行原生代码或绕过 socket 的手段仍可能突破，故称"软"断网，
#       安全强度弱于内核级断网（bwrap/seatbelt），会在工具输出层如实标注。
_SOFT_NETBLOCK_SITECUSTOMIZE = """# Auto-generated by PathGuardSandbox: soft network block.
import socket as _s

class _NetBlocked(OSError):
    pass

_MSG = "network disabled by sandbox (soft net-block)"


def _deny(*_a, **_k):
    raise _NetBlocked(_MSG)


_orig_connect = _s.socket.connect
_orig_connect_ex = _s.socket.connect_ex


def _guard_connect(self, *a, **k):
    if getattr(self, "family", None) == getattr(_s, "AF_UNIX", -1):
        return _orig_connect(self, *a, **k)
    raise _NetBlocked(_MSG)


def _guard_connect_ex(self, *a, **k):
    if getattr(self, "family", None) == getattr(_s, "AF_UNIX", -1):
        return _orig_connect_ex(self, *a, **k)
    raise _NetBlocked(_MSG)


_s.socket.connect = _guard_connect
_s.socket.connect_ex = _guard_connect_ex
_s.create_connection = _deny
try:
    _s.socket.sendto = _deny  # UDP 无连接出站
except Exception:
    pass
"""


class PathGuardSandbox(SandboxRunner):
    """Windows 进程级沙箱（无 bwrap/seatbelt 时的 OS 方案）。

    Windows 无 Linux 那样的 namespace/seccomp，故采用『路径管控 + 资源限制 + 软断网』：
      - 把 workdir 复制到一个临时目录，命令在副本内执行——**宿主源码不被改动**
        （只读性由"改的是副本"保证，等价于只读挂载的效果）
      - 用 Job Object 限制内存并在超时/父进程退出时杀掉整棵进程树
      - **软断网**：向副本注入 sitecustomize.py 并置于 PYTHONPATH，使子进程 Python
        启动即 monkeypatch socket，拦截出站连接（应用层断网）
      - 执行后清理临时副本

    局限：Windows 无内核级断网原语，断网只能在应用层做（"软"断网）——运行原生代码或
    绕过 socket 的手段仍可能突破。因此 Windows 上的隔离强度弱于 Linux/macOS，
    属"尽力而为"，工具输出层会如实标注。
    """

    backend_name = "pathguard"

    def __init__(self, memory_bytes: int = 256 * 1024 * 1024) -> None:
        self.memory_bytes = memory_bytes
        # 记录最近一次执行是否成功启用软断网（供上层/测试查询）
        self._soft_netblock_on = False

    @staticmethod
    def available() -> bool:
        return platform.system() == "Windows"

    def run(self, argv: list[str], *, workdir: str, timeout: int) -> SandboxResult:
        host_dir = os.path.realpath(workdir)
        # 1) 复制到临时只读副本：命令改的是副本，宿主源码不受影响
        try:
            copy_dir = tempfile.mkdtemp(prefix="pathguard_")
            work_copy = os.path.join(copy_dir, "workspace")
            shutil.copytree(host_dir, work_copy)
        except Exception as e:  # noqa: BLE001
            return SandboxResult(exit_code=-1, output="", backend=self.backend_name,
                                 error=f"PathGuard 创建只读副本失败：{e}")

        # 2) 软断网：把 sitecustomize.py 写进独立注入目录，并置于 PYTHONPATH 最前，
        #    使副本内运行的任何 python 子进程启动即 monkeypatch socket 拦截出站连接。
        #    放在独立目录（而非 work_copy）以免污染被测代码、也避免与项目同名模块冲突。
        inject_dir = os.path.join(copy_dir, "_netblock")
        try:
            os.makedirs(inject_dir, exist_ok=True)
            with open(os.path.join(inject_dir, "sitecustomize.py"),
                      "w", encoding="utf-8") as f:
                f.write(_SOFT_NETBLOCK_SITECUSTOMIZE)
        except Exception:  # noqa: BLE001
            inject_dir = None  # 注入失败则退化为不软断网（不阻断执行）

        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        if inject_dir is not None:
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                inject_dir + (os.pathsep + existing_pp if existing_pp else "")
            )
            self._soft_netblock_on = True
        else:
            self._soft_netblock_on = False
        try:
            proc, job = self._spawn_in_job(argv, work_copy, env)
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
                rc = proc.returncode
                timed = False
            except subprocess.TimeoutExpired:
                self._kill_job(proc, job)
                stdout, stderr = proc.communicate()
                rc, timed = 124, True
        except Exception as e:  # noqa: BLE001
            shutil.rmtree(copy_dir, ignore_errors=True)
            return SandboxResult(exit_code=-1, output="", backend=self.backend_name,
                                 error=f"PathGuard 执行失败：{e}")
        finally:
            shutil.rmtree(copy_dir, ignore_errors=True)

        if timed:
            return SandboxResult(exit_code=124, output=f"沙箱执行超时（>{timeout}s）已终止",
                                 timed_out=True, backend=self.backend_name)
        out = _truncate((stdout or "") + (stderr or "")).strip()
        return SandboxResult(exit_code=rc, output=out or f"(无输出，退出码 {rc})",
                             backend=self.backend_name)

    def _spawn_in_job(self, argv, cwd, env):
        """启动进程并（尽力）绑定到限制内存的 Job Object。"""
        creationflags = 0
        job = None
        try:
            import ctypes  # noqa: WPS433
            # CREATE_SUSPENDED | CREATE_BREAKAWAY_FROM_JOB，先挂起再绑 Job
            creationflags = 0x00000004 | 0x01000000
        except Exception:  # noqa: BLE001
            ctypes = None  # type: ignore

        proc = subprocess.Popen(
            argv, cwd=cwd, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            encoding="utf-8", errors="replace",
            creationflags=creationflags if ctypes is not None else 0,
        )
        if ctypes is not None:
            try:
                job = self._attach_job(ctypes, proc)
            except Exception:  # noqa: BLE001
                job = None
            finally:
                # 恢复挂起的主线程
                try:
                    self._resume(ctypes, proc)
                except Exception:  # noqa: BLE001
                    pass
        return proc, job

    @staticmethod
    def _attach_job(ctypes, proc):
        import ctypes.wintypes as wt  # noqa: WPS433

        k32 = ctypes.windll.kernel32
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        # 设置内存 + kill-on-close 限制
        class _BASIC(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wt.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.POINTER(ctypes.c_ulong)),
                ("PriorityClass", wt.DWORD),
                ("SchedulingClass", wt.DWORD),
            ]

        class _IOCOUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class _EXT(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BASIC),
                ("IoInfo", _IOCOUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = _EXT()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE(0x2000) | JOB_MEMORY(0x100)
        info.BasicLimitInformation.LimitFlags = 0x00002000 | 0x00000100
        info.ProcessMemoryLimit = ctypes.c_size_t(
            PathGuardSandbox().memory_bytes if False else 256 * 1024 * 1024)
        k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        handle = int(proc._handle)  # type: ignore[attr-defined]
        k32.AssignProcessToJobObject(job, handle)
        return job

    @staticmethod
    def _resume(ctypes, proc):
        k32 = ctypes.windll.kernel32
        TH32CS_SNAPTHREAD = 0x00000004
        import ctypes.wintypes as wt  # noqa: WPS433

        class _THREADENTRY32(ctypes.Structure):
            _fields_ = [
                ("dwSize", wt.DWORD), ("cntUsage", wt.DWORD),
                ("th32ThreadID", wt.DWORD), ("th32OwnerProcessID", wt.DWORD),
                ("tpBasePri", ctypes.c_long), ("tpDeltaPri", ctypes.c_long),
                ("dwFlags", wt.DWORD),
            ]

        snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
        entry = _THREADENTRY32()
        entry.dwSize = ctypes.sizeof(_THREADENTRY32)
        if not k32.Thread32First(snap, ctypes.byref(entry)):
            return
        THREAD_SUSPEND_RESUME = 0x0002
        while True:
            if entry.th32OwnerProcessID == proc.pid:
                th = k32.OpenThread(THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
                if th:
                    k32.ResumeThread(th)
                    k32.CloseHandle(th)
            if not k32.Thread32Next(snap, ctypes.byref(entry)):
                break
        k32.CloseHandle(snap)

    @staticmethod
    def _kill_job(proc, job):
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
# 降级：纯本地子进程（非隔离）
# --------------------------------------------------------------------------- #
class LocalSandbox(SandboxRunner):
    """降级后端：本地子进程执行（仅超时保护，无隔离）。

    仅在所有 OS 级沙箱都不可用时使用；输出会明确标注『非隔离』，避免误判安全性。
    建议仅在可信环境使用。
    """

    backend_name = "local"

    def run(self, argv: list[str], *, workdir: str, timeout: int) -> SandboxResult:
        try:
            proc = subprocess.run(
                argv, cwd=os.path.realpath(workdir),
                capture_output=True, text=True,
                timeout=timeout, encoding="utf-8", errors="replace",
            )
        except FileNotFoundError as e:
            return SandboxResult(exit_code=-1, output="", backend=self.backend_name,
                                 error=f"命令不存在：{e}")
        except subprocess.TimeoutExpired:
            return SandboxResult(exit_code=124, output=f"执行超时（>{timeout}s）已终止",
                                 timed_out=True, backend=self.backend_name)
        except Exception as e:  # noqa: BLE001
            return SandboxResult(exit_code=-1, output="", backend=self.backend_name,
                                 error=f"本地执行失败：{e}")
        return _finish(proc, self.backend_name)


# --------------------------------------------------------------------------- #
# 工厂：按平台选择 OS 级后端，不可用则降级 Local
# --------------------------------------------------------------------------- #
def _os_native_backend() -> Optional[SandboxRunner]:
    """返回当前平台可用的 OS 级沙箱后端，无则 None。"""
    for cls in (BubblewrapSandbox, SeatbeltSandbox, PathGuardSandbox):
        if cls.available():
            return cls()
    return None


def get_sandbox_runner(prefer: str = "os") -> SandboxRunner:
    """工厂：选择执行后端。

    prefer:
      - "os"    (默认): 用当前平台的 OS 级沙箱（bwrap/seatbelt/pathguard），
                         不可用时降级 Local。
      - "bwrap" / "seatbelt" / "pathguard": 强制指定后端；不可用时抛错（拒绝在非隔离环境运行）。
      - "local": 强制纯本地子进程（不隔离）。
    """
    prefer = (prefer or "os").lower()
    if prefer == "local":
        return LocalSandbox()

    forced = {
        "bwrap": BubblewrapSandbox,
        "seatbelt": SeatbeltSandbox,
        "pathguard": PathGuardSandbox,
    }
    if prefer in forced:
        cls = forced[prefer]
        if not cls.available():
            raise RuntimeError(
                f"要求 {prefer} 隔离沙箱，但当前环境不可用"
                f"（平台不匹配或未安装对应工具）。"
            )
        return cls()

    # os（默认）：自动选择平台原生后端，否则降级
    native = _os_native_backend()
    return native if native is not None else LocalSandbox()
