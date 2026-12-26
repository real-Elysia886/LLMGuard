"""Drive the shipped file offline, checking rendered evidence against source records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from scripts.refund_agent_data import batches
from scripts.refund_agent_dialogues import DIALOGUES
from scripts.refund_agent_eval import ARMS, RESULT
from scripts.refund_agent_isolation import ISOLATION
from scripts.refund_eval import read
from scripts.refund_scenarios import SPLITS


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
        for mode in ("tickets", "routes"):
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
    assert not issues, issues
    print(
        "Verified",
        steps,
        "steps,",
        count,
        "messages,",
        2 * count,
        "decisions, 192 isolated scores, 6 widths, no network",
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
