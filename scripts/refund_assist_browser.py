"""Exercise the portable research report from a local file without a web server."""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def exercise(page, url, out, width):
    page.set_viewport_size({"width": width, "height": 960 if width > 600 else 844})
    page.set_default_timeout(6000)
    page.goto(url)
    loc = page.locator

    def fit():
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), page.url
        body = loc("main").inner_text()
        assert not any(k in body for k in ("undefined", "NaN", "[object Object]")), body[:200]

    def capture(name):
        fit()
        page.screenshot(path=out / f"assist-{name}-{width}.png", full_page=True)

    def visit(fragment, title):
        page.goto(f"{url}#{fragment}")
        expect(loc("h1")).to_contain_text(title)
        fit()

    expect(loc(".result")).to_contain_text("转人工判断")
    expect(loc(".prior")).to_contain_text("误提案")
    expect(loc(".amounts")).to_contain_text("¥100.00")
    capture("home")
    loc('[data-side="previous"]').click()
    expect(loc(".amounts")).to_contain_text("¥88.00")
    expect(loc(".steps")).to_contain_text("复核员批准")
    loc("#flow").select_option("revoke")
    expect(loc(".amounts")).to_contain_text("0 张")
    loc('[data-side="flows"]').click()
    expect(loc("#ledger li")).to_have_count(1)
    loc('.message[href="#case/RVE025-9"]').click()
    expect(loc(".result")).to_contain_text("提案待审")
    expect(loc(".message[aria-current=true] mark")).to_have_text("drum tuning")
    loc("#related").select_option("RVE025-10")
    expect(loc(".result")).to_contain_text("转人工判断")
    loc(".scenarios a").nth(1).click()
    expect(loc(".scoreboard")).to_contain_text("-0.794")
    loc(".explain summary").click()
    expect(loc(".explain")).to_contain_text("联合意图头")
    expect(loc(".pairlist")).to_contain_text("误问")
    capture("veto")

    for idx, text in [(2, "琴弓"), (3, "叫停"), (4, "本人申请"), (5, "12.50")]:
        loc(".scenarios a").nth(idx).click()
        expect(loc(".hero")).to_contain_text(text)
        fit()

    visit("case/RVZ001-0", "本人申请")
    expect(loc("#flow option")).to_have_count(14)
    for key in [
        "assent",
        "withdraw",
        "order",
        "amount",
        "no_grant",
        "expired",
        "consumed",
        "competing_form",
        "deny",
        "revoke",
        "pending_race",
        "approved_race",
        "approve",
        "unrelated",
    ]:
        loc("#flow").select_option(key)
        expect(loc(".amounts")).to_contain_text(
            "1 张" if key in ("approve", "unrelated") else "0 张"
        )
        fit()
    visit("case/4-HSZ004-0", "新申请")
    for mode in ["paid", "open", "closed", "unrelated", "fresh"]:
        loc("#historyKey").select_option(mode)
        expect(loc("#history")).to_contain_text(
            "未调用 Q8" if mode in ("paid", "open") else "Q8 × 1"
        )
    loc("#flow").select_option("paid")
    expect(loc("#ledger")).to_contain_text("工单 S 已单独获批")
    for i, case in enumerate(["NSZ004-2", "FTZ003-1", "MTZ001-2"], 1):
        page.goto(f"{url}#case/{i}-{case}")
        expect(loc(".message code")).to_have_text(f"{i}-{case}")
        expect(loc("#flow option")).to_have_count(11)
        loc("#flow").select_option("wrong_amount")
        expect(loc(".amounts")).to_contain_text("0 张")
        fit()

    loc("#goRace").click()
    expect(loc("#outcome")).to_contain_text("丢弃过期建议")
    loc("[data-ns]").first.click()
    expect(loc("#outcome")).to_contain_text("等待模型")
    loc("[data-ns]").nth(1).click()
    expect(loc("#outcome")).to_contain_text("变更已提交")
    loc("#seek").press("End")
    expect(loc("#outcome")).to_contain_text("丢弃过期建议")
    capture("race")
    for code in loc("#raceKey option").evaluate_all("els=>els.map(e=>e.value)"):
        loc("#raceKey").select_option(code)
        expect(loc(".race .quote")).to_contain_text(code.split("-")[0])
        for i in range(5):
            loc(".scenarios a").nth(i).click()
            expect(loc(".scenarios a").nth(i)).to_have_attribute("aria-current", "true")
            expect(loc("#outcome")).to_contain_text("保留原建议" if i == 4 else "丢弃过期建议")
            fit()

    loc("#goResults").click()
    expect(loc("h1")).to_contain_text("还差 1 条")
    expect(loc("main")).to_contain_text("12,340")
    expect(loc("#sim")).to_contain_text("101 / 113")
    loc("#offset").press("Home")
    expect(loc("#changed a").first).to_be_visible()
    loc("#reset").click()
    expect(loc("#sim")).to_contain_text("101 / 113")
    expect(loc("#changed a")).to_have_count(0)
    loc("main details summary").first.click()
    capture("results")
    loc('[data-filter="single_relay"]').click()
    expect(loc("#matched")).to_contain_text("64 条")
    loc("#next").click()
    expect(loc("#matched")).to_contain_text("第 2 / 4 页")
    loc("#prev").click()
    page.keyboard.press("Escape")
    for n in range(1, 10):
        loc(f'[data-study="{n}"]').click()
        expect(loc("#round")).to_have_value(str(n))
        expect(loc("#hits a")).to_have_count(16)
        loc("#finder .close").click()
    loc("#browse").click()
    expect(loc("#total")).to_contain_text("18,556")
    loc("#round").select_option("9")
    for k, total in [("lost", 2), ("gained", 24), ("error", 0), ("miss", 192)]:
        loc("#action").select_option(k)
        expect(loc("#matched")).to_contain_text(f"{total} 条")
    loc("#action").select_option("")
    loc("#language").select_option("en")
    loc("#q").fill("RVE011-3")
    expect(loc(".hit")).to_have_count(1)
    loc(".hit").click()
    expect(loc(".scoreboard")).to_contain_text("-0.794")
    loc("#about").click()
    expect(loc("#clinc")).to_contain_text("Creative Commons")
    expect(loc("#terms")).to_contain_text("Community Data")
    loc("#license .close").click()
    visit("case/constructor", "同一笔 12 元")
    visit("race/__proto__/constructor", "模型还在计算")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--channel", default="chromium")
    p.add_argument("--out", type=Path, default=Path("output/playwright"))
    p.add_argument("--width", type=int, nargs="+", default=[1440, 390])
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    url = a.report.resolve(strict=True).as_uri()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=a.channel)
        for w in a.width:
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e, err=errors: err.append(str(e)))
            page.on(
                "request",
                lambda r, err=errors: err.append(r.url) if not r.url.startswith("file:") else None,
            )
            page.context.set_offline(True)
            try:
                exercise(page, url, a.out, w)
                assert not errors, errors
                print(
                    w,
                    "OK: local, offline, workflow, history, 20 overlaps and 9 studies",
                    flush=True,
                )
            except Exception:
                print(page.url, errors, page.locator("main").inner_text()[:420])
                raise
            finally:
                page.close()
        browser.close()


if __name__ == "__main__":
    main()
