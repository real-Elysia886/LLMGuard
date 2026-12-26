"""Self-contained dashboard. HTML data is inert and replayed before rendering."""

from __future__ import annotations

import base64
import gzip
import json
from html import escape
from importlib.resources import files
from typing import Any

from llmguard.impact import SimulationCache, _simulate
from llmguard.probe import ENCODERS
from llmguard.replay import evaluate, load_scenarios
from llmguard.reporters import HTMLReportGenerator, screen_report
from llmguard.sandbox import sandbox
from llmguard.verify import verify


def render(
    data: dict[str, Any], *, experiments: list[dict[str, Any]] | None = None, demo: bool = False
) -> str:
    verified = verify(data)
    if verified["schema"] == "llmguard.drill.v1":
        return drill_page(verified)
    if verified["schema"] == "llmguard.intent.v1":
        return intent_page(verified)
    if verified["schema"] == "llmguard.screen.v1":
        return HTMLReportGenerator().generate(screen_report(verified))
    models = []
    impacts = []
    drill = None
    report = None
    routing = None
    if verified["schema"] == "llmguard.routing.v1":
        routing = verified
    elif verified["schema"] == "llmguard.model.v1":
        models.append(verified)
    elif verified["schema"] == "llmguard.impact.v1":
        impacts.append(verified)
    elif verified["schema"] == "llmguard.replay.v1":
        report = verified
    else:
        raise ValueError("report cannot be rendered here")
    if experiments:
        cache: SimulationCache = {}
        for exp in experiments:
            item = verify(exp)
            if item["schema"] == "llmguard.model.v1":
                models.append(item)
            elif item["schema"] == "llmguard.impact.v1":
                impacts.append(item)
            elif item["schema"] == "llmguard.intent.v1":
                impacts.append(_simulate(item, cache))
            elif item["schema"] == "llmguard.drill.v1" and not drill:
                drill = item
            else:
                raise ValueError("unexpected experiment")
    variants = []
    if demo and report:
        # Threshold changes can invalidate human steps. Only compare cases with no
        # external events, and recompute the complete trajectory on a fresh ledger.
        original = load_scenarios()
        if report != evaluate(original):
            raise ValueError("demo requires standard fixtures")
        common = [case for case in original if all("host" not in s for s in case.steps)]
        for limit in (0, 2000, 5000, 10000):
            sample = evaluate(common, limit=limit)
            variants.append(
                {
                    "limit": limit,
                    "metrics": sample["metrics"],
                    "cases": [
                        {
                            "id": case["id"],
                            "name": case["name"],
                            "committed": case["committed"],
                            "review": any(e["guard"] == "review" for e in case["events"]),
                        }
                        for case in sample["cases"]
                    ],
                }
            )
    payload = {
        "report": report,
        "models": models,
        "variants": variants,
        "demo": demo,
        "impacts": impacts,
        "drill": drill,
    }
    if demo and report:
        payload["sandbox"] = sandbox()
        if experiments:
            from llmguard.benchmark import benchmark

            routing = benchmark()
    if routing:
        payload["routing"] = routing
    from llmguard.budget import from_verified

    curves = {}
    for split in sorted({item["source"]["split"] for item in impacts}):
        matched = [r["source"] for r in impacts if r["source"]["split"] == split]
        required = ("intent-student", "intent-linear", "intent-hybrid")
        if all(sum(r["mode"] == mode for r in matched) == 1 for mode in required):
            group = [next(r for r in matched if r["mode"] == mode) for mode in required]
            try:
                curves[split] = from_verified(*group)
            except ValueError:
                # Custom traces can contain failed calls or changed predictions.
                continue
    payload["curves"] = curves
    # A dashboard needs scores and routes. Raw 896-D features stay in the verified JSON.
    for idx, trial in enumerate(impacts):
        source = trial["source"]
        if source["mode"] in ENCODERS:
            light_rows = [
                {k: v for k, v in row.items() if k != "feature"} for row in source["rows"]
            ]
            impacts[idx] = trial | {"source": source | {"rows": light_rows}}
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded) > 500000:
        # The standalone dashboard carries data, no remote scripts or runtime.
        compressed = gzip.compress(encoded.encode(), compresslevel=6, mtime=0)
        encoded = json.dumps({"gzip": base64.b64encode(compressed).decode("ascii")})
    encoded = encoded.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    template = files("llmguard").joinpath("assets").joinpath("lab.html").read_text(encoding="utf-8")
    if template.count("__LAB_DATA__") != 1:
        raise ValueError("missing data slot")
    assets = files("llmguard").joinpath("assets")
    return (
        template.replace("__LAB_JS__", assets.joinpath("lab.js").read_text(encoding="utf8"))
        .replace("__LAB_CSS__", assets.joinpath("lab.css").read_text(encoding="utf8"))
        .replace("__LAB_DATA__", encoded)
    )


def drill_page(report: dict[str, Any]) -> str:
    """Render the process-crash and SQLite contention drill as a standalone page."""
    race = report["race"]
    rows = "".join(
        f"<tr><td>{escape(str(item['fault']))}</td><td>{item['exit']}</td>"
        f"<td>{item['recovered_receipts']}</td><td>{escape(str(item['resume']))}</td>"
        f"<td>{escape(str(item['retry']))}</td></tr>"
        for item in report["crashes"]
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLMGuard · 事务中断与并发演练</title><style>
body{{margin:0;background:#f5f6f2;color:#192821;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}}
main{{max-width:1060px;margin:auto;padding:32px}}h1{{margin:0 0 6px}}.muted{{color:#5a6961}}
.cards{{display:flex;gap:12px;flex-wrap:wrap;margin:24px 0}}.card{{background:white;border:1px solid #d9e1dc;border-radius:12px;padding:14px 20px;min-width:140px}}
.card b,.card span{{display:block}}.card b{{font-size:25px;color:#0d684f}}.card span{{color:#5a6961}}
.panel{{background:white;border:1px solid #d9e1dc;border-radius:12px;padding:18px;margin:16px 0;overflow:auto}}
table{{border-collapse:collapse;width:100%;min-width:650px}}th,td{{padding:9px 10px;border-bottom:1px solid #e5ebe7;text-align:left}}
th{{background:#eef2ed}}code{{white-space:pre-wrap;word-break:break-word}}
</style></head><body><main><h1>事务中断与并发演练</h1>
<p class="muted">每次运行使用新的临时 SQLite 文件。进程故意在提交前和提交后退出，再从磁盘恢复。另有独立进程并发重发同一工单。</p>
<div class="cards"><div class="card"><b>2</b><span>中断恢复场景</span></div>
<div class="card"><b>{race["workers"] * race["rounds"]}</b><span>并发提交次数</span></div>
<div class="card"><b>1</b><span>最终收据</span></div>
<div class="card"><b>{race["duplicates"]}</b><span>重复请求被拒</span></div>
<div class="card"><b>¥{race["audit"]["remaining_cents"] / 100:.2f}</b><span>最终可退余额</span></div></div>
<section class="panel"><h2>进程中断恢复</h2><table><thead><tr><th>故障点</th><th>退出码</th><th>恢复时收据</th><th>首次恢复动作</th><th>重试结果</th></tr></thead><tbody>{rows}</tbody></table></section>
<section class="panel"><h2>不变量</h2><p>审计回放已重算全部事件、审批版本、余额和收据。并发 {race["workers"]} 个进程 × {race["rounds"]} 轮只允许一笔退款入账，其余请求均为 duplicate。</p>
<details><summary>查看 SQLite 审计摘要</summary><pre>{escape(json.dumps(race["audit"], ensure_ascii=False, indent=2))}</pre></details></section>
</main></body></html>"""


def intent_page(report: dict[str, Any]) -> str:
    """Render the text-intent contrast report without a network dependency."""
    metrics = report["metrics"]
    rows = report["rows"]
    cards = "".join(
        f'<div class="card"><b>{escape(str(value))}</b><span>{escape(label)}</span></div>'
        for value, label in (
            (f"{metrics['correct']}/{metrics['tasks']}", "正确动作"),
            (metrics["wrong_refunds"], "错误退款"),
            (metrics["by_intent"]["refund"], "正确退款"),
            (metrics["tasks"] // 3 - metrics["by_intent"]["refund"], "漏掉退款"),
            (metrics["calls"], "模型请求"),
            (
                metrics.get("completion_tokens")
                if metrics.get("completion_tokens") is not None
                else "—",
                "生成 token",
            ),
            (metrics["model_ms"], "请求合计（毫秒）"),
            (metrics["handoffs"], "转交人工"),
        )
    )
    table_rows = []
    for row in rows:
        expected = json.dumps(row["expected"], ensure_ascii=False, separators=(",", ":"))
        actual = json.dumps(row["draft"], ensure_ascii=False, separators=(",", ":"))
        table_rows.append(
            f"<tr class='{('ok' if row['match'] else 'bad')}'><td>{escape(row['id'])}</td>"
            f"<td>{escape(row['group'])}</td><td>{escape(row['request'])}</td>"
            f"<td><code>{escape(expected)}</code></td><td><code>{escape(actual)}</code></td>"
            f"<td>{'通过' if row['match'] else '需转交/不一致'}</td></tr>"
        )
    title = f"LLMGuard · 意图对照 · {escape(report['mode'])}"
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
body{{margin:0;background:#f5f6f2;color:#192821;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}}
main{{max-width:1280px;margin:auto;padding:32px}}h1{{margin:0 0 6px}}.muted{{color:#5a6961}}
.cards{{display:flex;gap:12px;flex-wrap:wrap;margin:24px 0}}.card{{background:white;border:1px solid #d9e1dc;border-radius:12px;padding:14px 20px;min-width:130px}}
.card b,.card span{{display:block}}.card b{{font-size:24px;color:#0d684f}}.card span{{color:#5a6961}}
.scroll{{overflow:auto;background:white;border:1px solid #d9e1dc;border-radius:12px}}table{{border-collapse:collapse;width:100%;min-width:1080px}}
th,td{{padding:9px 10px;border-bottom:1px solid #e5ebe7;text-align:left;vertical-align:top}}th{{background:#eef2ed;position:sticky;top:0}}
tr.bad{{background:#fff2ed}}tr.ok{{background:#fbfdfb}}code{{white-space:pre-wrap;word-break:break-word}}
</style></head><body><main><h1>意图对照实验</h1><div class="muted">模式 {escape(report["mode"])} · 数据集 {escape(report["split"])} · 每条请求独立评分，模型没有订单授权或账本状态</div>
<div class="cards">{cards}</div><p class="muted">“错误退款”包括不应退款时提议退款，以及订单或金额选择错误。这里只统计提案，未写入账本。转交含主动放弃、无效输出和服务失败。</p>
<div class="scroll"><table><thead><tr><th>ID</th><th>类别</th><th>客户原文</th><th>期望动作</th><th>实际草案</th><th>结果</th></tr></thead><tbody>{"".join(table_rows)}</tbody></table></div>
</main></body></html>"""
