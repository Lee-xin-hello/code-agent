"""外部记忆层。

窗口是 RAM，外部记忆是磁盘：存储 + 检索 + 注入。
- 存储：add(text, tags)
- 检索：search(query, k) —— 轻量关键词重叠打分（零依赖、可离线）
- 注入：as_injection(query, k) 生成一条 system 记忆消息
- 持久化：可选落盘 JSON，跨会话复用

检索策略解耦：search 接口稳定，后续可换向量检索而不影响调用方。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional

from ..types import Message

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")


def _tokenize(text: str) -> list[str]:
    """极简分词：英文/数字按词；中文没有空格，故对连续汉字块做 bigram(二元) 切分，
    以在无分词器的前提下提升关键词召回（如『版本已升级』可命中『版本』『升级』）。
    全部转小写。
    """
    tokens: list[str] = []
    for tok in _WORD_RE.findall(text or ""):
        if "\u4e00" <= tok[0] <= "\u9fff":
            # 汉字块：单字 + 相邻二字组合
            if len(tok) == 1:
                tokens.append(tok)
            else:
                for i in range(len(tok)):
                    tokens.append(tok[i])            # 单字
                    if i + 1 < len(tok):
                        tokens.append(tok[i:i + 2])  # bigram
        else:
            tokens.append(tok.lower())
    return tokens


@dataclass
class MemoryEntry:
    text: str
    tags: list[str] = field(default_factory=list)
    source: str = ""            # 来源：summary / clip / user ...
    _tokens: frozenset = field(default_factory=frozenset, repr=False)

    def to_dict(self) -> dict:
        return {"text": self.text, "tags": self.tags, "source": self.source}


class MemoryStore:
    """跨会话/超窗口的持久记忆（关键词重叠检索）。"""

    def __init__(self, path: Optional[str] = None) -> None:
        self._entries: list[MemoryEntry] = []
        self.path = path
        if path and os.path.exists(path):
            self._load()

    # ---- 存储 ----

    def add(self, text: str, *, tags: Optional[list[str]] = None, source: str = "") -> None:
        text = (text or "").strip()
        if not text:
            return
        entry = MemoryEntry(
            text=text,
            tags=tags or [],
            source=source,
            _tokens=frozenset(_tokenize(text) + [t.lower() for t in (tags or [])]),
        )
        self._entries.append(entry)
        if self.path:
            self._save()

    # ---- 检索 ----

    def search(self, query: str, k: int = 3) -> list[str]:
        """按关键词重叠打分返回 Top-K 记忆文本（分数为 0 的不返回）。"""
        q = frozenset(_tokenize(query))
        if not q or not self._entries:
            return []
        scored: list[tuple[float, int, MemoryEntry]] = []
        for idx, e in enumerate(self._entries):
            overlap = len(q & e._tokens)
            if overlap:
                # 分数：重叠词数 / 查询词数（覆盖率），idx 作稳定次序 tie-break
                scored.append((overlap / len(q), idx, e))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [e.text for _, _, e in scored[:k]]

    # ---- 注入 ----

    def as_injection(self, query: str, k: int = 3) -> Optional[Message]:
        """把检索命中的记忆打包为一条 system 记忆消息，供本轮参考；无命中返回 None。"""
        hits = self.search(query, k)
        if not hits:
            return None
        body = "\n".join(f"- {h}" for h in hits)
        return Message(
            role="system",
            name="retrieved_memory",
            content=f"【相关记忆】(可能有助于当前任务)\n{body}",
        )

    def __len__(self) -> int:
        return len(self._entries)

    # ---- 持久化 ----

    def _save(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:  # type: ignore[arg-type]
            json.dump([e.to_dict() for e in self._entries], f, ensure_ascii=False, indent=2)

    def _load(self) -> None:
        with open(self.path, "r", encoding="utf-8") as f:  # type: ignore[arg-type]
            data = json.load(f)
        for d in data:
            self.add(d["text"], tags=d.get("tags"), source=d.get("source", ""))
