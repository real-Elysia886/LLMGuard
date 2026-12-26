"""Check the actual standalone file, including offline rendering and recorded decisions."""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from scripts.refund_eval import read
from scripts.refund_scenarios import SPLITS, scenarios
from scripts.refund_trial import REPORT


def walkthrough(page, report, output):
    errors = []
    remote = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on(
        "request", lambda req: remote.append(req.url) if not req.url.startswith("file:") else None
    )
    page.goto(report.resolve().as_uri())
    expect(page.locator("#key")).to_have_text("SNZ001-1")
    expect(page.locator("#metrics")).to_contain_text("61 / 128")
    page.get_by_text("查看遮盖后的消息").click()
    expect(page.locator("#masked")).to_contain_text("[id]")
    expect(page.locator("#masked")).to_contain_text("[sum]")
    page.get_by_text("查看遮盖后的消息").click()
    page.get_by_text("五种策略有什么区别？").click()
    expect(page.locator(".explain")).to_contain_text("催办")
    page.get_by_text("五种策略有什么区别？").click()
    data = read(REPORT)["live"]
    expected_misses = [
        row.key
        for row in scenarios("context")
        if row.gold
        and data["combined"][row.key]["path"] == "student"
        and not data["combined"][row.key]["keep"]
    ]
    for key in [*expected_misses, expected_misses[0]]:
        page.click("#loss-student")
        expect(page.locator("#case-combined")).to_contain_text("漏提")
        expect(page.locator("#key")).to_have_text(key)
    page.click("#row-q8")
    expect(page.locator("#loss-manual")).to_be_disabled()
    for width in (1366, 1024, 900, 768, 375, 320):
        page.set_viewport_size({"width": width, "height": 980})
        for preset, key in (
            ("确认后找回", "SNZ001-1"),
            ("转述误提", "SXEZ001-3"),
            ("改口叫停", "SNZ026-2"),
        ):
            page.get_by_role("button", name=preset).click()
            expect(page.locator("#key")).to_have_text(key)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
            overflow = page.locator(
                "button,button span,.metrics>div,.nav,.panel,.matrix>div"
            ).evaluate_all(
                "ns=>ns.filter(n=>n.clientWidth && n.scrollWidth>n.clientWidth+1).map(n=>n.textContent)"
            )
            assert not overflow, (width, overflow)
            if width in (1366, 375) and key == "SNZ001-1":
                page.evaluate("window.scrollTo(0,0)")
                page.screenshot(path=output / f"q8-{width}.png", full_page=width == 375)
    page.select_option("#lang", "en")
    expect(page.locator("#key")).to_have_text("SNE026-2")
    page.click("#next")
    expect(page.locator("#key")).to_have_text("SNE027-2")
    page.click("#prev")
    page.click("#row-q8")
    expect(page.locator("#case-q8")).to_have_attribute("aria-pressed", "true")
    page.click("#case-student")
    expect(page.locator("#row-student")).to_have_attribute("aria-pressed", "true")
    page.get_by_text("仍有漏提").click()
    expect(page.locator("#case-student")).to_contain_text("漏提")
    # Trigger all controls against the rendered DOM and compare to the evidence, not a UI fixture.
    observed = page.evaluate("""() => {
        const out = {};
        const select = (id,value) => {
            const el=document.getElementById(id); el.value=value;
            el.dispatchEvent(new Event('change'));
        };
        for (const tab of document.querySelectorAll('[data-s]')){
          tab.click();
          for(const lang of ['zh','en']){
            select('lang',lang);
            for(const order of Array.from(document.querySelector('#orders').options,o=>o.value)){
              select('orders',order);
              for(const variant of document.querySelectorAll('[data-v]')){
                variant.click();
                const id=document.getElementById('key').textContent;
                out[id]=[document.querySelector('blockquote').textContent,
                  Object.fromEntries(Array.from(document.querySelectorAll('.decision'),b=>
                     [b.id.slice(5),b.children[2].textContent]))];
              }
            }
          }
        }
        return out;
    }""")
    expected = {}
    for split in SPLITS:
        for r in scenarios(split):
            outcomes = {}
            for m, trace in data.items():
                keep = trace[r.key]["keep"]
                outcomes[m] = (
                    ("保留" if keep else "漏提") if r.gold else ("误提" if keep else "未提议")
                )
            expected[r.key] = [r.message, outcomes]
    assert observed == expected, next(
        (k, observed.get(k), v) for k, v in expected.items() if observed.get(k) != v
    )
    assert not errors and not remote, (errors, remote)
    print(
        len(expected),
        "messages,",
        sum(len(t) for t in data.values()),
        "decisions, 6 widths, no network",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--channel", default="chromium")
    p.add_argument("--out", type=Path, default=Path("output/playwright"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel)
        try:
            page = browser.new_page(offline=True)
            page.set_default_timeout(5000)
            walkthrough(page, args.report, args.out)
        finally:
            browser.close()
