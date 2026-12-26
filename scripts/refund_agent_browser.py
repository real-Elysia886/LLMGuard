"""Drive the shipped file offline, checking rendered evidence against source records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from llmguard.utterance import mask, normalize
from scripts.refund_agent_data import batches, fresh
from scripts.refund_agent_dialogues import DIALOGUES
from scripts.refund_agent_eval import ARMS, RESULT
from scripts.refund_agent_isolation import ISOLATION
from scripts.refund_eval import read
from scripts.refund_host_replay import load as host_archive
from scripts.refund_inbox_check import RECORD
from scripts.refund_inquiries import OUTPUT, augmented, holdout, student
from scripts.refund_intent_data import expansion, stress
from scripts.refund_scenarios import SPLITS


def check_linked(page, out):
    """Use real links and buttons, then compare every displayed step and full audit."""
    data = host_archive()
    cases = data["cases"]
    phases = {
        "new": "已收件",
        "in_progress": "处理中",
        "awaiting_review": "等待审批",
        "approved_pending_commit": "批准待提交",
        "closed": "工单已关闭",
        "withdrawn": "授权已撤回",
        "committed": "已入账",
    }
    page.click("#routes")
    page.select_option("#split", "fresh")
    page.click("[data-filter=gain]")
    selected = page.locator("#identity").inner_text().split()[0]
    page.click("#routeFlow")
    expect(page.locator("#order")).to_contain_text(selected)
    expect(page.locator("#case")).to_have_value("resume")
    page.click("#backToRow")
    expect(page.locator("#identity")).to_contain_text(selected)
    page.select_option("#split", "seen")
    expect(page.locator("#routeFlow")).to_be_hidden()
    page.click("#reviews")
    page.select_option("#cohort", "test")
    page.click("[data-queue=proposed]")
    page.click("#reviewFlow")
    page.click("#traceInput summary")
    expect(page.locator("#sourceMasked")).to_contain_text("[id]")
    for width in (1366, 1024, 900, 768, 375, 320):
        page.set_viewport_size(dict(width=width, height=950))
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        if width in (375, 1366):
            page.screenshot(path=out / f"linked-{width}.png", full_page=True)
    page.set_viewport_size(dict(width=1280, height=950))
    page.click("[data-case=inflight]")
    expect(page.locator("#timing")).to_be_hidden()
    expect(page.locator("#hostNote")).to_contain_text("脚本触发")
    page.click("#resetScene")
    expect(page.locator("#timing")).to_be_visible()
    page.click("#reviews")
    count = steps = 0
    for name, items in (("inquiry", holdout()), ("test", stress()), ("previous", fresh())):
        page.select_option("#cohort", name)
        page.click("[data-queue=all]")
        for offset in range(0, len(items), 20):
            batch = items[offset : offset + 20]
            rendered = page.evaluate(
                """([offset,n])=>{
                const by=id=>document.getElementById(id);
                const value=id=>by(id).textContent;
                const select=(id,i)=>{
                    by(id).selectedIndex=i;
                    by(id).dispatchEvent(new Event('change'));
                };
                return Array.from({length:n},(_,j)=>{
                    select("item",offset+j);by("reviewFlow").click();
                    const source=[value("sourceText"),value("sourceMasked")];
                    const flows=Array.from(by("case").options,(opt,i)=>{
                        select("case",i);
                        const rows=Array.from(by("steps").children,b=>{
                            b.click();
                            return ["ticket","stage","balance","receipts","count","outcome"].map(value);
                        });
                        return [opt.value,by("timing").hidden,value("order"),rows,value("journal")];
                    });
                    by("backToRow").click();
                    return [source,flows,by("item").selectedIndex,!by("queue").hidden];
                });
            }""",
                [offset, len(batch)],
            )
            for i, (row, (source, flows, back, visible)) in enumerate(
                zip(batch, rendered, strict=True)
            ):
                assert source == [row.message, row.text] and back == offset + i and visible, row.key
                for item, (case, no_time, order, screen, journal) in zip(
                    cases[row.key], flows, strict=True
                ):
                    assert case == item["case"] and no_time and order.startswith(row.key + " · ")
                    assert json.loads(journal) == item["audit"], row.key
                    count += 1
                    for number, (expected, display) in enumerate(
                        zip(item["steps"], screen, strict=True), 1
                    ):
                        assert (
                            display[:5]
                            == [
                                "工单 " + expected["ticket"],
                                phases[expected["phase"]],
                                f"¥{expected['balance'] / 100:.2f}",
                                str(expected["receipts"]) + " 张",
                                f"{number} / {len(screen)}",
                            ]
                            and display[5]
                        ), (case, row.key, number)
                        steps += 1
    assert count == sum(s["scenarios"] for s in data["summary"].values())
    print("Verified", count, "linked scenarios,", steps, "steps with audits")


def check_queue(page):
    page.click("#reviews")
    source = read(OUTPUT)["result"]["groups"]
    inbox = read(RECORD)["groups"]
    count = 0
    for name, items in (("inquiry", holdout()), ("test", stress()), ("previous", fresh())):
        page.select_option("#cohort", name)
        data = source[name]
        selected = data["queues"]["revised"]
        count_kept = sum(
            p["advisory"]["action"] == "require_approval" for p in data["predictions"].values()
        )
        expect(page.locator("#cohortNote")).to_contain_text(f"查看 {count_kept} 笔")
        expect(page.locator("[data-queue=proposed]")).to_have_text(f"保留提案 {count_kept}")
        page.click("#inbox summary")
        expect(page.locator("#inboxIds")).to_have_text(" · ".join(inbox[name]["canceled"]))
        page.click("#refreshInbox")
        expect(page.locator("#inboxIds")).to_have_text(" · ".join(inbox[name]["promoted"]))
        expect(page.locator("#inboxStatus")).to_contain_text("0 张")
        page.click("#inbox summary")
        assert (
            page.locator("#item option").evaluate_all("opts=>opts.map(o=>o.text.split(' ')[0])")
            == selected["ids"]
        )
        expect(page.locator("#queueMetrics b")).to_have_text(
            [f"{a['covered']} / {data['budget']}" for a in data["queues"].values()]
        )
        page.click("#prevItem")
        expect(page.locator("#queuePosition")).to_have_text(f"{data['budget']} / {data['budget']}")
        page.click("#nextItem")
        if selected["negative_ids"]:
            page.click("[data-queue=false]")
            expect(page.locator("#queueStory")).to_contain_text("负例")
        else:
            expect(page.locator("[data-queue=false]")).to_be_disabled()
        page.click("[data-queue=error]")
        expect(page.locator("#classification")).to_contain_text("误判")
        page.click("[data-queue=outside]")
        expect(page.locator("#item option")).to_have_count(selected["missed_outside"])
        page.click("[data-queue=all]")
        rendered = page.evaluate("""() => {
            const sel=document.querySelector('#item');
            const read=id=>document.getElementById(id).textContent;
            return Array.from(sel.options,(opt,i)=>{
                sel.selectedIndex=i;
                sel.dispatchEvent(new Event('change'));
                return [opt.text.split(' ')[0],read('original'),read('highlighted'),
                        document.querySelector('#highlighted mark')?.textContent??null,
                        Array.from(document.querySelectorAll('#scores b'),e=>parseFloat(e.textContent)),
                        Array.from(document.querySelectorAll('#ranks dd'),e=>e.textContent)];
            })}""")
        for r, obs in zip(items, rendered, strict=True):
            pred = data["predictions"][r.key]
            advisory = pred["advisory"]
            evidence = advisory["evidence"]
            assert obs[:4] == [r.key, r.message, r.text, evidence["quote"] if evidence else None], (
                r.key
            )
            assert all(
                abs(100 * v - x) <= 0.05001
                for v, x in zip(pred["revised"]["scores"], obs[4], strict=True)
            )
            for q, display in zip(data["queues"].values(), obs[5], strict=True):
                expected = (
                    f"第 {q['ids'].index(r.key) + 1} 位"
                    if r.key in q["ids"]
                    else "未进队列"
                    if advisory["review_pool"]
                    else "不参与"
                )
                assert display == expected, r.key
            count += 1
    return count


def check_portable(page):
    page.click("#trySelected")
    expect(page.locator("#play")).to_be_visible()
    expect(page.locator("#utterance")).to_have_value(fresh()[-1].message)
    for key, intent in (
        ("IQZ001-t-0", "申请"),
        ("IQZ001-t-1", "确认"),
        ("IQZ001-t-2", "撤回"),
        ("IQZ001-t-3", "其他"),
        ("IQZ016-t-3", "申请"),
    ):
        page.click(f"[data-example='{key}']")
        expect(page.locator("#playTitle")).to_contain_text(intent)
    expect(page.locator("#playNote")).to_contain_text("误判")
    for state in ("follow", "done"):
        page.select_option("#intake", state)
        expect(page.locator("#liveScores b")).to_have_count(0)
        expect(page.locator("#playQuote")).to_be_empty()
    page.select_option("#intake", "new")
    for invalid in (
        "",
        "A123 退款",
        "A123 和 B234 请退 20 元",
        "A123 请退我 5 元或 9 元",
        "A123 请退我 18 元" + "甲" * 360,
        "[id] 请退我 [sum]",
    ):
        page.fill("#utterance", invalid)
        expect(page.locator("#liveScores b")).to_have_count(0)
        page.click("#evaluate")
        expect(page.locator("#playTitle")).to_contain_text("检查输入")
    manual = [
        "A123 少了一颗扣子，退我12.50元吧。再等等，我找到了。",
        "Please return 17 yuan on ZX111. I agree. Thanks!",
        "请退给我 K321 的十六元。🐟 等一等，不必处理了。",
        "A234 请帮忙退两块五。",
        "Z123 退伍活动，要求退回¥6。",
    ]
    model = student()
    for msg in manual:
        page.fill("#utterance", msg)
        page.click("#evaluate")
        result = model.classify(mask(normalize(msg)))
        expect(page.locator("#liveScores b")).to_have_text([f"{p:.1%}" for p in result["scores"]])
        expect(page.locator("#playQuote")).to_have_text(mask(normalize(msg)))
    messages = [
        row.message for row in augmented() + expansion("dev") + holdout() + stress() + fresh()
    ] + manual
    output = page.evaluate("xs=>xs.map(x=>student.run(x,'new'))", messages)
    for msg, item in zip(messages, output, strict=True):
        text = mask(normalize(msg))
        assert item.get("text") == text, (msg, text, item)
        p = model.classify(text)
        assert item["intent"] == p["intent"], msg
        for k in ("logits", "scores"):
            assert all(abs(a - b) <= 1e-7 for a, b in zip(p[k], item[k], strict=True)), (
                msg,
                p,
                item,
            )
        ev = model.evidence(text, p)
        assert ev["quote"] == item["evidence"]["quote"], msg
        assert abs(ev["margin_drop"] - item["evidence"]["drop"]) <= 1e-7, msg
    return len(messages)


def check(page, path, out):
    issues = []
    page.on("pageerror", lambda error: issues.append(str(error)))
    page.on("request", lambda req: None if req.url.startswith("file:") else issues.append(req.url))
    page.goto(path.resolve().as_uri())
    expect(page.locator("#outcome")).to_have_text("丢弃迟到的建议")
    expect(page.locator("#receipts")).to_have_text("0 张")
    page.click("#next")
    expect(page.locator("#outcome")).to_have_text("拒绝重试")
    page.click("#previous")
    page.click("#audit summary")
    expect(page.locator("#journal")).to_contain_text("suspended")
    page.click("#audit summary")
    for width in (1366, 1024, 900, 768, 375, 320):
        page.set_viewport_size(dict(width=width, height=960))
        for mode in ("tickets", "routes", "reviews", "try"):
            page.click("#" + mode)
            if width in (1366, 375):
                page.screenshot(path=out / f"{mode}-{width}.png", full_page=True)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
                mode,
                width,
            )
    page.set_viewport_size(dict(width=1280, height=950))
    page.click("#tickets")
    steps = 0
    for d in read(DIALOGUES)["items"]:
        page.click("#" + d["lang"])
        page.select_option("#case", d["case"])
        assert json.loads(page.locator("#journal").text_content()) == d["audit"]
        observed = page.evaluate("""() => Array.from(document.querySelectorAll('#steps button'), b=>{
          b.click();
          const read=id=>document.getElementById(id).textContent;
          return [read('ticket'),read('receipts'),read('balance'),read('count'),read('outcome')];
        })""")
        for i, (step, row) in enumerate(zip(d["steps"], observed, strict=True)):
            assert row[:4] == [
                "工单 " + step["ticket"],
                str(step["receipts"]) + " 张",
                f"¥{step['balance'] / 100:.2f}",
                f"{i + 1} / {len(observed)}",
            ]
            assert row[4]
            steps += 1
    page.click("#routes")
    expect(page.locator("#metrics")).to_contain_text("31 → 40")
    diagnostic = read(ISOLATION)
    for name, field in (("prevented", "wrong_ids"), ("forgone", "missed_positive_ids")):
        page.click(f"[data-filter={name}]")
        expect(page.locator("#key option")).to_have_text(diagnostic["summary"][field])
        expect(page.locator("#soloLabel")).to_have_text(
            "误判为退款" if name == "prevented" else "正确识别"
        )
        expect(page.locator("#soloNote")).to_contain_text("误判 7 条负例")
        if name == "prevented":
            page.screenshot(path=out / "isolation.png", full_page=True)
    page.click("[data-filter=student]")
    expect(page.locator("#position")).to_have_text("1 / 26")
    page.click("[data-filter=q8]")
    page.select_option("#language", "en")
    expect(page.locator("#position")).to_have_text("1 / 13")
    page.click("#prevRow")
    expect(page.locator("#position")).to_have_text("13 / 13")
    page.click("#nextRow")
    expect(page.locator("#position")).to_have_text("1 / 13")
    live = read(RESULT)["live"]
    data = batches()
    count = 0
    for bucket in ("fresh", "seen", "regression"):
        page.select_option("#split", bucket)
        page.select_option("#language", "")
        page.click("[data-filter=all]")
        rendered = page.evaluate("""() => {
        const sel=document.querySelector('#key');
        return Array.from(sel.options,(opt,i)=>{
            sel.selectedIndex=i;
            sel.dispatchEvent(new Event('change'));
            const arms=Array.from(document.querySelectorAll('.arm'),a=>[
              a.querySelector('.label').textContent,
              ...Array.from(a.querySelectorAll('dd'),el=>el.textContent)]);
            const read=id=>document.getElementById(id).textContent;
            return [opt.text,read('message'),read('masked'),arms,
              document.getElementById('diagnostic').hidden?null:read('soloScore')];
        })}""")
        keys = (
            [bucket]
            if bucket == "fresh"
            else list(SPLITS)
            if bucket == "seen"
            else [s for s in data if s not in ("fresh", *SPLITS)]
        )
        for r, obs in zip([r for k in keys for r in data[k]], rendered, strict=True):
            assert obs[:3] == [r.key, r.message, r.text], r.key
            if bucket == "fresh":
                assert (
                    abs(float(obs[4].split()[1]) - diagnostic["scores"][r.key]["teacher"])
                    <= 0.00000501
                )
            else:
                assert obs[4] is None
            for arm, display in zip(ARMS, obs[3], strict=True):
                trace = live[arm][r.key]
                outcome = (
                    ("正确保留" if r.gold else "误提")
                    if trace["keep"]
                    else ("漏提" if r.gold else "正确停止")
                )
                assert display[0] == outcome and display[4].startswith(
                    f"{trace['calls']} 次 · {trace['tokens']} tokens"
                ), r.key
                for j, key in ((2, "student"), (3, "teacher")):
                    score = display[j].split(" / ")[0]
                    if key in trace:
                        assert abs(float(score) - trace[key]) <= 0.000501
                    else:
                        assert score == "未调用"
            count += 1
    reviews = check_queue(page)
    count_student = check_portable(page)
    check_linked(page, out)
    assert not issues, issues
    print(
        "Verified",
        steps,
        "steps,",
        count,
        "messages,",
        2 * count,
        "decisions, 192 isolated scores,",
        reviews,
        "review rows,",
        count_student,
        "portable inferences, 6 widths, no network",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("html", type=Path)
    p.add_argument("--channel", default="chromium")
    p.add_argument("--out", type=Path, default=Path("output/playwright/agent"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel)
        try:
            page = browser.new_page(offline=True)
            page.set_default_timeout(4500)
            check(page, args.html, args.out)
        finally:
            browser.close()
