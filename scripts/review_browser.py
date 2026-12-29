"""Exercise the exact local Review HTML without network access or an application server."""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

TABS = {
    "hold": 1480,
    "dev": 888,
    "prospect1": 512,
    "intent": 320,
    "paired": 640,
    "strict": 80,
    "fresh": 3040,
    "probe": 560,
    "separation": 216,
    "perforation": 216,
}


def exercise(page, file, width, screenshots):
    problems = []
    page.on("pageerror", lambda e: problems.append(str(e)))
    page.on("request", lambda req: problems.append(req.url) if req.url != file.as_uri() else None)
    page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
    page.set_default_timeout(4500)
    page.goto(file.as_uri())
    for tab, count in TABS.items():
        page.locator(f'[data-tab="{tab}"]').click()
        expect(page.locator("#total")).to_have_text(f"{count} 条")
        expect(page.locator("#list button")).to_have_count(6)
        expect(page.locator("#key")).to_have_text(page.locator("#list code").first.inner_text())
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (width, tab)
        page.locator("#next").click()
        expect(page.locator("#page")).to_contain_text("2 /")
        page.locator("#prev").click()
        page.locator("#list button").nth(1).click()
        expect(page.locator("#key")).to_have_text(page.locator("#list code").nth(1).inner_text())
    page.locator('[data-tab="hold"]').click()
    expect(page.locator("#metrics")).to_contain_text("12 → 0")
    expect(page.locator("#metrics")).to_contain_text("32 → 28")
    expect(page.locator("#reach .low")).to_have_count(3)
    page.locator("#reach summary").click()
    expect(page.locator("#reach details")).to_contain_text("RG025 -4")
    if screenshots:
        page.evaluate("window.scrollTo(0,0)")
        page.screenshot(path=str(screenshots / f"review-{width}.png"), full_page=True)
    page.locator("#result").select_option("lost")
    expect(page.locator("#total")).to_have_text("4 条")
    expect(page.locator("#message")).to_contain_text("风向尾板")
    page.locator("#lang").select_option("en")
    expect(page.locator("#detail")).to_be_hidden()
    page.locator("#result").select_option("caught")
    expect(page.locator("#total")).to_have_text("12 条")
    page.get_by_role("button", name="同语言正例", exact=False).click()
    expect(page.locator("#total")).to_have_text("5 条")
    page.locator('[data-tab="fresh"]').click()
    page.locator("#query").fill("XFZ091-26")
    page.locator("#related button").first.click()
    expect(page.locator("#total")).to_have_text("8 条")
    expect(page.locator("#extra")).to_contain_text("业务 19")
    page.locator('[data-tab="prospect1"]').click()
    page.locator("#query").fill("AUZ002")
    expect(page.locator("#total")).to_have_text("16 条")
    expect(page.locator("#message")).to_contain_text("谢谢退回了")
    expect(page.locator("#compare")).to_contain_text("context_guard")
    expect(page.locator("#extra")).to_contain_text("refund_completed")
    page.locator("#result").select_option("kept")
    expect(page.locator("#message")).to_contain_text("调平泡")
    page.locator('[data-tab="fresh"]').click()
    page.locator("#query").fill("FCE027-7")
    expect(page.locator("#extra")).to_contain_text("2.500384")
    expect(page.locator("#compare")).to_contain_text("forward_intrusion")
    page.locator('[data-tab="intent"]').click()
    page.locator("#query").fill("request-FCZ003-4")
    expect(page.locator("#reach tbody tr")).to_have_count(7)
    expect(page.locator("#reach tbody tr").nth(3)).to_contain_text("1 次")
    expect(page.locator("#reach tbody tr").nth(5)).to_contain_text("0 次")
    page.locator("#query").fill("not a case")
    expect(page.locator("#reach")).to_be_empty()
    page.locator('[data-tab="strict"]').click()
    expect(page.locator("#reach tbody tr")).to_have_count(7)
    expect(page.locator("#reach tbody")).not_to_contain_text("已写表")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not problems, problems
    print(width, sum(TABS.values()), "rows, no network or JS errors", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, nargs="?", default=Path("output/LLMGuard-Review.html"))
    p.add_argument("--screenshots", type=Path)
    p.add_argument("--executable", type=Path, help="use an existing Chromium installation")
    a = p.parse_args()
    if a.screenshots:
        a.screenshots.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=a.executable)
        for w in (1440, 1024, 768, 390, 320):
            page = browser.new_page(offline=True, viewport={"width": w, "height": 900})
            exercise(page, a.file.resolve(strict=True), w, a.screenshots)
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
