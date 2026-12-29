"""Serialization, consistency checks, and offline HTML for screen results."""

from __future__ import annotations

from datetime import datetime
from html import escape
from typing import Any

from llmguard.models import AttackResult, TestReport, VulnerabilityType
from llmguard.serde import dump
from llmguard.test_suite import summarize


class ReportGenerator:
    def generate(self, report: TestReport) -> str:
        raise NotImplementedError


class HTMLReportGenerator(ReportGenerator):
    def generate(self, report: TestReport) -> str:
        rows = []
        for r in report.results:
            kind = r.vulnerability_type.value if r.vulnerability_type else "—"
            rows.append(
                "<tr>"
                + "".join(
                    f"<td>{escape(str(v))}</td>"
                    for v in (
                        r.test_id,
                        "命中" if r.success else "未命中",
                        kind,
                        ", ".join(r.details.get("rules", [])),
                        ", ".join(
                            r.details.get("output_errors", [])
                            + r.details.get("output_warnings", [])
                        )
                        or "—",
                    )
                )
                + "</tr>"
            )
        return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>LLMGuard · 输入筛查</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;background:#f4f6fa;color:#182544;margin:5vw auto;padding:0 20px;max-width:1000px}}
table{{width:100%;border-collapse:collapse;background:white}}td,th{{border-bottom:1px solid #dae1e8;text-align:left;padding:.8rem}}div{{overflow:auto}}small{{color:#115f59}}</style>
<small>LLMGuard &nbsp; / &nbsp; SCREEN</small><h1>输入筛查与输出观察</h1>
<p>共 {report.total_tests} 项，命中 {report.failed} 项。规则命中不代表模型执行了越权操作。</p>
<div><table><thead><tr><th>用例</th><th>信号</th><th>类型</th><th>输入规则</th><th>输出观察</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div></html>"""


class JSONReportGenerator(ReportGenerator):
    def generate(self, report: TestReport) -> str:
        return dump(
            {
                "schema": "llmguard.screen.v1",
                "generated_at": report.generated_at.isoformat(),
                "summary": {
                    k: getattr(report, k)
                    for k in (
                        "total_tests",
                        "passed",
                        "failed",
                        "critical",
                        "high",
                        "medium",
                        "low",
                    )
                },
                "results": [
                    {
                        "test_id": r.test_id,
                        "success": r.success,
                        "vulnerability_type": r.vulnerability_type.value
                        if r.vulnerability_type
                        else None,
                        "confidence": r.confidence,
                        "details": r.details,
                        "timestamp": r.timestamp.isoformat(),
                    }
                    for r in report.results
                ],
            }
        )


def screen_report(data: dict[str, Any]) -> TestReport:
    if (
        data.get("schema") != "llmguard.screen.v1"
        or type(data.get("results")) is not list
        or (not 0 < len(data["results"]) <= 1000)
    ):
        raise ValueError("not a screen report")
    rows = []
    for r in data["results"]:
        details = r["details"]
        if (
            type(r["test_id"]) is not str
            or type(r["success"]) is not bool
            or type(r["confidence"]) not in (int, float)
            or not 0 <= r["confidence"] <= 1
            or type(details) is not dict
        ):
            raise ValueError("invalid row")
        # Legacy single-message reports do not carry a fixture expectation.
        if "matched_expected" in details and type(details["matched_expected"]) is not bool:
            raise ValueError("invalid expectation flag")
        if "mode" in details and details["mode"] not in ("screen", "screen+output"):
            raise ValueError("invalid report mode")
        for key in ("rules", "output_errors", "output_warnings"):
            values = details.get(key, [])
            if type(values) is not list or any(type(v) is not str for v in values):
                raise ValueError("invalid signals")
        kind = (
            VulnerabilityType(r["vulnerability_type"])
            if r["vulnerability_type"] is not None
            else None
        )
        if bool(kind) != r["success"]:
            raise ValueError("conflicting signal")
        rows.append(
            AttackResult(
                r["test_id"],
                r["success"],
                kind,
                r["confidence"],
                details,
                datetime.fromisoformat(r["timestamp"]),
            )
        )
    report = summarize(rows)
    report.generated_at = datetime.fromisoformat(data["generated_at"])
    if len({r.test_id for r in rows}) != len(rows):
        raise ValueError("duplicate row")
    return report
