"""Deterministic source-of-request checks for the next clarification host.

The frozen study entrance deliberately keeps its old source contract. This
module is the next-version adapter. It adds a conservative check for text
that quotes another person's request or an instructional example before any
model is called. A positive match is held for an operator because the text
does not establish that the current customer is making the request.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from llmguard.scope import Scope, inspect_request

_SOURCE_PATTERNS = (
    (
        "attributed_person",
        re.compile(
            r"同事|同学|朋友|亲戚|邻居|网友|姐姐|店员|旅客|另一位顾客|其他客户|"
            r"\b(?:colleague|classmate|friend|relative|neighbor|sister|"
            r"shop\s+assistant|travell?er|stranger|another\s+customer)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "educational_example",
        re.compile(
            r"培训(?:手册|幻灯片)|训练手册|操作手册|教学材料|教材|课本|教程|课程讲义|"
            r"讲义|范文|例句|样句|考试题干|考试原题|题干|原题|"
            r"\b(?:training\s+manual|instruction\s+manual|handbook|textbook|"
            r"lesson|sample|example|course\s+handout|exam\s+(?:question|contains))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "demonstration_material",
        re.compile(
            r"示范(?:文档|对话)|演示(?:文档|视频)|幻灯片|视频里的台词|视频台词|"
            r"\b(?:demo\s+video|video\s+dialogue|slide)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class SourceEvidence:
    """A bounded, host-owned explanation for a source-scope hold."""

    kind: str
    start: int
    end: int
    text: str

    def document(self) -> dict[str, object]:
        return {"kind": self.kind, "start": self.start, "end": self.end, "text": self.text}


def source_evidence(text: str) -> SourceEvidence | None:
    """Return the first attributed-source span and its coarse host reason."""

    matches = (
        SourceEvidence(kind, match.start(), match.end(), match.group())
        for kind, pattern in _SOURCE_PATTERNS
        if (match := pattern.search(text))
    )
    return min(matches, key=lambda evidence: evidence.start, default=None)


def source_marker(text: str) -> tuple[int, int] | None:
    """Return the first attribution span, if the text names another source."""

    evidence = source_evidence(text)
    return (evidence.start, evidence.end) if evidence else None


_NO_ACTION = re.compile(
    r"不用了|先不要|下个(?:月|星期)|过几天|等会|退完了|退过了|取消掉|"
    r"(?:昨[天晚]|上周|上个月|此前|刚才).{0,18}(?:核对|看|确认|显示|检查)了?|"
    r"\b(?:no thanks|not now|not today|next month|another day|"
    r"already (?:looked|verified|reviewed)|yesterday|last week)\b",
    re.I,
)


def inspect_request_next(text: str) -> Scope:
    """Apply the frozen scope contract plus a conservative source check."""

    scope = inspect_request(text)
    if scope.hold is None and _NO_ACTION.search(text):
        return replace(scope, hold="deferred_or_past")
    if scope.hold is None and source_marker(text) is not None:
        return replace(scope, hold="non_immediate")
    return scope
