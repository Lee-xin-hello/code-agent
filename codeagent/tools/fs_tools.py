"""基础只读文件工具：read / list / grep / glob / read_outline。

所有路径都被限制在 ToolContext.workdir 内（写入/读取边界）。
"""
from __future__ import annotations

import ast
import fnmatch
import os
import re
from typing import Any

from ..types import ToolResult
from .base import SideEffect, Tool, ToolContext

# read_file 分页默认：一次最多读多少行（小文件一把读完，大文件按页取）
DEFAULT_READ_LIMIT = 500


def _safe_path(workdir: str, rel: str) -> str:
    """把相对路径解析到 workdir 内，阻止越界(路径穿越)。"""
    base = os.path.realpath(workdir)
    target = os.path.realpath(os.path.join(base, rel))
    if not (target == base or target.startswith(base + os.sep)):
        raise ValueError(f"路径越界，禁止访问 workdir 之外：{rel}")
    return target


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "按行读取文件文本内容，支持分页。路径相对工作目录。\n"
        "默认从第 1 行起最多读 500 行；大文件请配合 offset 翻页续读，"
        "或先用 grep/read_outline 定位目标行号再按 offset 精读，避免把整个大文件读进上下文。\n"
        "返回内容带行号前缀（形如 ` 12: code`），并在末尾提示总行数与续读方式。"
    )
    side_effect = SideEffect.READ_ONLY
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作目录的文件路径"},
            "offset": {
                "type": "integer",
                "description": "起始行号（从 1 计），默认 1。用于大文件翻页/精读。",
            },
            "limit": {
                "type": "integer",
                "description": f"最多读取的行数，默认 {DEFAULT_READ_LIMIT}。",
            },
        },
        "required": ["path"],
    }

    def execute(self, args: dict[str, Any], *, sandbox: ToolContext) -> ToolResult:
        try:
            p = _safe_path(sandbox.workdir, args["path"])
            offset = int(args.get("offset", 1) or 1)
            limit = int(args.get("limit", DEFAULT_READ_LIMIT) or DEFAULT_READ_LIMIT)
            if offset < 1:
                offset = 1
            if limit < 1:
                limit = DEFAULT_READ_LIMIT

            with open(p, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            total = len(lines)
            rel = args["path"]

            if total == 0:
                return ToolResult(content=f"【{rel}】(空文件，共 0 行)")
            if offset > total:
                return ToolResult(
                    content=(
                        f"【{rel}】offset={offset} 越界：文件共 {total} 行。"
                        f"请用 1 到 {total} 之间的 offset。"
                    ),
                    is_error=True,
                )

            start = offset                      # 1-based 起始行
            end = min(offset + limit - 1, total)  # 1-based 结束行（含）
            width = len(str(end))
            body = "".join(
                f"{str(i).rjust(width)}: {lines[i - 1].rstrip(chr(10)).rstrip(chr(13))}\n"
                for i in range(start, end + 1)
            )

            header = f"【{rel} 第 {start}-{end} 行 / 共 {total} 行】\n"
            if end < total:
                remaining = total - end
                footer = (
                    f"\n--- [还有 {remaining} 行未显示。"
                    f"续读：read_file(path=\"{rel}\", offset={end + 1}, limit={limit})；"
                    f"或先用 grep/read_outline 定位行号再精读] ---"
                )
            else:
                footer = f"\n--- [已到文件末尾，共 {total} 行] ---"
            return ToolResult(content=header + body + footer)
        except Exception as e:  # noqa: BLE001
            return ToolResult(content=f"读取失败：{e}", is_error=True)


class ListDirTool(Tool):
    name = "list_dir"
    description = "列出指定目录下的文件与子目录。"
    side_effect = SideEffect.READ_ONLY
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作目录的目录路径，默认为根"},
        },
    }

    def execute(self, args: dict[str, Any], *, sandbox: ToolContext) -> ToolResult:
        try:
            rel = args.get("path", ".")
            p = _safe_path(sandbox.workdir, rel)
            entries = []
            for name in sorted(os.listdir(p)):
                full = os.path.join(p, name)
                entries.append(name + ("/" if os.path.isdir(full) else ""))
            return ToolResult(content="\n".join(entries) or "(空目录)")
        except Exception as e:  # noqa: BLE001
            return ToolResult(content=f"列目录失败：{e}", is_error=True)


class GlobTool(Tool):
    name = "glob"
    description = "按文件名通配模式(如 **/*.py)递归查找文件，返回匹配的相对路径列表。"
    side_effect = SideEffect.READ_ONLY
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "通配模式，如 *.py 或 **/*.md"},
        },
        "required": ["pattern"],
    }

    def execute(self, args: dict[str, Any], *, sandbox: ToolContext) -> ToolResult:
        try:
            pattern = args["pattern"]
            base = os.path.realpath(sandbox.workdir)
            matched: list[str] = []
            for root, _dirs, files in os.walk(base):
                for fn in files:
                    rel = os.path.relpath(os.path.join(root, fn), base).replace(os.sep, "/")
                    if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(fn, pattern):
                        matched.append(rel)
            matched.sort()
            return ToolResult(content="\n".join(matched) or "(无匹配)")
        except Exception as e:  # noqa: BLE001
            return ToolResult(content=f"glob 失败：{e}", is_error=True)


class GrepTool(Tool):
    name = "grep"
    description = "在文件内容中按正则搜索，返回匹配的 文件:行号:内容。"
    side_effect = SideEffect.READ_ONLY
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "正则表达式"},
            "glob": {"type": "string", "description": "限定搜索的文件通配，默认所有文本文件"},
        },
        "required": ["pattern"],
    }

    def execute(self, args: dict[str, Any], *, sandbox: ToolContext) -> ToolResult:
        try:
            regex = re.compile(args["pattern"])
            file_glob = args.get("glob", "*")
            base = os.path.realpath(sandbox.workdir)
            hits: list[str] = []
            for root, _dirs, files in os.walk(base):
                for fn in files:
                    if not (fnmatch.fnmatch(fn, file_glob) or file_glob == "*"):
                        continue
                    full = os.path.join(root, fn)
                    rel = os.path.relpath(full, base).replace(os.sep, "/")
                    try:
                        with open(full, "r", encoding="utf-8", errors="ignore") as f:
                            for i, line in enumerate(f, 1):
                                if regex.search(line):
                                    hits.append(f"{rel}:{i}:{line.rstrip()}")
                    except OSError:
                        continue
            return ToolResult(content="\n".join(hits) or "(无匹配)")
        except Exception as e:  # noqa: BLE001
            return ToolResult(content=f"grep 失败：{e}", is_error=True)


def build_readonly_tools() -> list[Tool]:
    return [ReadFileTool(), ListDirTool(), GlobTool(), GrepTool(), ReadOutlineTool()]


# ---- 结构骨架：用 AST 抽取签名，用少量 token 建立"文件地图"（不读实现体） ----

_INDENT_UNIT = "  "


class ReadOutlineTool(Tool):
    name = "read_outline"
    description = (
        "抽取 Python 文件的结构骨架：类、函数、方法的签名与所在行号（不含实现体），"
        "并附 docstring 首行。用极少 token 建立文件『地图』，理解文件全貌时优先用它，"
        "确定要看某处实现时再用 read_file(offset, limit) 精读那几行。"
        "仅支持 .py 文件；非 Python 文件请改用 read_file。"
    )
    side_effect = SideEffect.READ_ONLY
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "相对工作目录的 .py 文件路径"},
        },
        "required": ["path"],
    }

    def execute(self, args: dict[str, Any], *, sandbox: ToolContext) -> ToolResult:
        try:
            rel = args["path"]
            p = _safe_path(sandbox.workdir, rel)
            if not rel.endswith(".py"):
                return ToolResult(
                    content=f"read_outline 仅支持 .py 文件：{rel}。请改用 read_file。",
                    is_error=True,
                )
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                source = f.read()
            total = source.count("\n") + 1 if source else 0
            try:
                tree = ast.parse(source)
            except SyntaxError as e:
                return ToolResult(
                    content=f"语法错误，无法解析 {rel}（第 {e.lineno} 行：{e.msg}）。可用 read_file 直接查看。",
                    is_error=True,
                )

            lines: list[str] = [f"【{rel} 结构骨架 / 共 {total} 行】"]
            body = self._walk(tree.body, depth=0)
            if body:
                lines.extend(body)
            else:
                lines.append("(未发现类/函数定义；可能是脚本或纯数据模块，用 read_file 查看)")
            lines.append(
                "--- [仅签名，无实现体。要看某项实现："
                "read_file(path, offset=该行号, limit=N)] ---"
            )
            return ToolResult(content="\n".join(lines))
        except Exception as e:  # noqa: BLE001
            return ToolResult(content=f"read_outline 失败：{e}", is_error=True)

    def _walk(self, nodes: list[ast.stmt], depth: int) -> list[str]:
        """深度优先遍历，抽取 class/def/async def 的签名行；类内递归取方法。"""
        out: list[str] = []
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                bases = ", ".join(self._expr(b) for b in node.bases)
                sig = f"class {node.name}" + (f"({bases})" if bases else "")
                out.append(self._line(node.lineno, depth, sig, node))
                out.extend(self._walk(node.body, depth + 1))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                sig = f"{prefix} {node.name}({self._format_args(node.args)})"
                ret = self._expr(node.returns) if node.returns is not None else ""
                if ret:
                    sig += f" -> {ret}"
                out.append(self._line(node.lineno, depth, sig, node))
        return out

    def _line(self, lineno: int, depth: int, sig: str, node: ast.AST) -> str:
        doc = ast.get_docstring(node) if isinstance(
            node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ) else None
        indent = _INDENT_UNIT * depth
        text = f"{str(lineno).rjust(5)}: {indent}{sig}"
        if doc:
            first = doc.strip().splitlines()[0].strip()
            if first:
                text += f"    # {first[:60]}"
        return text

    def _format_args(self, a: ast.arguments) -> str:
        parts: list[str] = []
        pos = list(getattr(a, "posonlyargs", [])) + list(a.args)
        n_def = len(a.defaults)
        n_pos = len(pos)
        for i, arg in enumerate(pos):
            s = arg.arg
            # 对齐默认值：defaults 对应位置参数的尾部
            def_idx = i - (n_pos - n_def)
            if def_idx >= 0:
                s += "=" + self._expr(a.defaults[def_idx])
            parts.append(s)
        if a.vararg:
            parts.append("*" + a.vararg.arg)
        elif a.kwonlyargs:
            parts.append("*")
        for arg, default in zip(a.kwonlyargs, a.kw_defaults):
            s = arg.arg
            if default is not None:
                s += "=" + self._expr(default)
            parts.append(s)
        if a.kwarg:
            parts.append("**" + a.kwarg.arg)
        return ", ".join(parts)

    @staticmethod
    def _expr(node: ast.AST | None) -> str:
        """把表达式节点还原为简短源码；失败则给占位符，保证不抛异常。"""
        if node is None:
            return ""
        try:
            return ast.unparse(node)
        except Exception:  # noqa: BLE001
            return "..."
