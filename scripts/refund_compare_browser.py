"""Verify the comparison page directly from disk, including all recorded decisions and events."""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from scripts.refund_compare_report import DEFAULT

# Walk the template functions with every observation, including abstentions and rare paths.
CHECK = r"""() => {
 const errors=[];
 const check = (html,key) => {
   if (/undefined|NaN|\[object Object\]/.test(html))errors.push(key);
 };
 let decisions=0, paths=0, checks=0, cases=0, overlaps=0;
 for (const [num,study] of Object.entries(archive.studies)){
   n=num;s=study;
   for(const [id] of demos[n])if(!has(s.rows,id))errors.push(id);
   for (const r of Object.values(s.rows)){
     ++cases;
     check(why(r),r.id);
     if(!groups[r.group]||!r.message||!r.masked)errors.push(r.id);
     for(const [i,a] of r.arms.entries()){
       ++decisions;
       check(summary(r,a,i),r.id);
       if(!reasons[a.reason])errors.push(a.reason);
       for(const [k,flow] of Object.entries(a.flows)){
         if(k!=="held") ++paths;
         if(!flows[k]) errors.push(k);
         check(ledger(flow),r.id);
       }
     }
     for(const [k,flow] of Object.entries(r.checks)){
       ++checks;
       if(!flows[k])errors.push(k);
       check(ledger(flow),r.id);
     }
   }
   for(const [id,changes] of Object.entries(s.overlaps)){
     for(const [mode,flow] of Object.entries(changes)){
       ++overlaps;
       check(ledger(flow),id);
       const out=mode==="unrelated"?s.rows[id].arms[1].action:"discard";
       if(flow.outcome.action!==out||flow.receipts.length)errors.push(id);
     }
   }
 }
 return {cases,decisions,paths,checks,overlaps,errors:[...new Set(errors)]};
}"""


def exercise(page, url, out, width, *, exhaustive):
    page.set_viewport_size({"width": width, "height": 960 if width > 760 else 844})
    page.set_default_timeout(7500)
    page.goto(url)
    loc = page.locator

    def fit():
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), page.url
        body = loc("main").text_content()
        assert not any(x in body for x in ("undefined", "NaN", "[object Object]")), page.url

    def capture(name):
        fit()
        page.screenshot(path=out / f"compare-{name}-{width}.png", full_page=True)

    def visit(fragment, selector, expected):
        page.goto(url + "#" + fragment)
        expect(loc(selector)).to_contain_text(expected)
        fit()

    expect(loc("#detail mark")).to_have_text("海图塑封")
    expect(loc("#detail .hint").first).to_contain_text("移除服务目录")
    expect(loc("#found")).to_contain_text("3,234")
    expect(loc("#ledger")).to_contain_text("0 张模拟收据")
    capture("home")
    if exhaustive:
        checked = page.evaluate(CHECK)
        print(checked, flush=True)
        assert checked == dict(
            cases=6994, decisions=13988, paths=15560, checks=22305, overlaps=60, errors=[]
        )
    loc("#models summary").click()
    expect(loc("#models")).to_contain_text("0.746")
    loc("#alternatives summary").click()
    expect(loc("#alternatives tbody tr")).to_have_count(13)
    loc("#related").select_option("CTZ007-5")
    expect(loc("#detail .caps")).to_have_text("CTZ007-5")
    loc('.picks a[href$="PXZ0110-0"]').click()
    expect(loc(".request")).to_contain_text("把台灯关了")
    expect(loc(".explain .warn")).to_contain_text("误问")
    expect(loc("#flow option")).to_have_count(14)
    for name in (
        "withdraw",
        "amount",
        "order",
        "no_grant",
        "expired",
        "consumed",
        "competing_form",
        "pending_race",
        "approved_race",
        "revoke",
        "deny",
        "assent",
        "approve",
        "unrelated",
    ):
        loc("#flow").select_option(name)
        expect(loc("#ledger")).to_contain_text(
            "B · ¥43.00" if name in ("approve", "unrelated") else "0 张模拟收据"
        )
    capture("misread")
    loc('[data-arm="checks"]').click()
    expect(loc("#ledger")).to_contain_text("S · ¥5.00")
    for key in ("open", "withdrawn"):
        loc("#flow").select_option("states_" + key)
        expect(loc("#ledger")).to_contain_text("0 张模拟收据")
    for key in ("amount", "shape", "scope"):
        loc("#flow").select_option("grants_" + key)
        expect(loc("#ledger")).to_contain_text("form_expired")
        expect(loc("#ledger")).to_contain_text("0 张模拟收据")
    loc("#type").select_option("externalError")
    expect(loc(".message")).to_have_count(3)
    loc("#lang").select_option("en")
    expect(loc(".message")).to_have_count(0)
    loc("#reset").click()
    loc("#search").fill("CTZ005-4")
    expect(loc(".message")).to_have_count(1)
    loc(".message").click()
    expect(loc("#ledger")).to_contain_text("A · ¥11.00")
    loc("#flow").select_option("approved_race")
    expect(loc("#ledger")).to_contain_text("0 张模拟收据")
    loc("#reset").click()
    before = int(loc("#pages").inner_text().split("/")[0])
    loc("#next").click()
    expect(loc("#pages")).to_have_text(f"{before + 1} / 270")
    loc("#prev").click()
    expect(loc("#pages")).to_have_text(f"{before} / 270")
    visit("case/11/RGZ021-15", ".explain", "旧版误提")
    expect(loc("#ledger")).to_contain_text("0 张模拟收据")
    loc('[data-arm="0"]').click()
    expect(loc("#ledger")).to_contain_text("A · ¥18.00")
    capture("earlier")
    loc("#edition").select_option("10")
    expect(loc(".request")).to_contain_text("补上的两页")
    expect(loc("#models")).to_contain_text("申请人复核")
    for study, total in [("10", "1,760"), ("11", "2,000"), ("12", "3,234")]:
        visit("case/" + study, "#found", total)
        visit("source/" + study, "h1", "证据与复现")
        expect(loc("article")).to_contain_text("CC BY 4.0")
        expect(loc("article")).to_contain_text("CDLA-Sharing-1.0")
        visit("result/" + study, "h1", "陌生业务")
        if study == "12":
            expect(loc("main")).to_contain_text("找回申请 46")
            expect(loc("main")).to_contain_text("丢失申请 24")
            capture("metrics")
            loc('a[href="#filter/12/lost"]').click()
            expect(loc("#found")).to_contain_text("24 / 3,234")
            visit("group/12/natural", "#found", "96 /")
            expect(loc("#detail")).to_contain_text("自然表达")
        visit("race/" + study, ".trial", "丢弃结果")
        if study == "12":
            capture("race")
        ids = loc("#raceId option").evaluate_all("items=>items.map(o=>o.value)")
        assert len(ids) == 4
        for key in ids:
            loc("#raceId").select_option(key)
            expect(loc("#body h2").first).to_contain_text(key)
            for mode in ("withdraw", "sibling", "draft", "form", "unrelated"):
                loc(f'.picks a[href$="/{mode}"]').click()
                expect(loc(".trial")).to_contain_text(
                    "不影响原工单" if mode == "unrelated" else "丢弃结果"
                )
                expect(loc(".steps")).to_be_visible()
                fit()
    visit("case/12/constructor", ".request", "海图塑封")
    visit("race/__proto__/constructor/toString", ".trial", "客户撤回")
    visit("filter/10/new", "#found", "1,760")
    visit("case/11/RGE001-0", ".explain", "移除服务目录")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path, nargs="?", default=DEFAULT)
    p.add_argument("--width", type=int, nargs="+", default=[1440, 390])
    p.add_argument("--out", type=Path, default=Path("output/playwright"))
    p.add_argument("--channel", default="msedge")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    url = a.report.resolve(strict=True).as_uri()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=a.channel)
        for i, width in enumerate(a.width):
            page = browser.new_page()
            page.context.set_offline(True)
            errors = []
            page.on("pageerror", lambda e, errs=errors: errs.append(str(e)))
            page.on(
                "request",
                lambda r, errs=errors: errs.append(r.url) if r.url.split("#")[0] != url else None,
            )
            try:
                exercise(page, url, a.out, width, exhaustive=i == 0)
                assert not errors, errors
                print(
                    width,
                    "OK, offline, 3 studies, 60 overlaps and both sides of the ledger",
                    flush=True,
                )
            finally:
                if errors:
                    print(errors)
                page.close()
        browser.close()


if __name__ == "__main__":
    main()
