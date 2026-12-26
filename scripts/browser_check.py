"""Offline report and real loopback HTTP workbench smoke test."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

from playwright.sync_api import expect, sync_playwright

from llmguard.probe import DIM
from llmguard.providers import LLMProvider
from llmguard.verify import verify
from llmguard.workbench import Workbench, server


class Paused(LLMProvider):
    def __init__(self):
        self.ready, self.release = Event(), Event()

    def generate(self, *args, **kwargs):
        raise AssertionError("no decoding allowed")

    def get_name(self):
        return "paused"

    def embed(self, text):
        self.ready.set()
        self.release.wait(15)
        return [1.0] + [0.0] * (DIM - 1), 10


@contextmanager
def listen(folder, provider=None):
    with server(Workbench(folder, provider, planner="hybrid" if provider else "student")) as svc:
        t = Thread(target=svc.serve_forever, daemon=True)
        t.start()
        try:
            yield f"http://127.0.0.1:{svc.server_port}/"
        finally:
            if provider:
                provider.release.set()
            svc.shutdown()
            t.join()


def fit(page):
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), page.url


def exercise(page, cfg, width, folder):
    page.set_viewport_size(dict(width=width, height=910))
    page.goto(cfg.report.resolve().as_uri())
    page.wait_for_selector("#loading", state="hidden")
    for panel in ("play", "model", "impact", "routing", "drill", "policy", "notes"):
        page.click(f'[data-panel="{panel}"]')
        expect(page.locator("#" + panel)).to_be_visible()
        fit(page)
        if panel == "impact":
            expect(page.locator("#intentSplit")).to_have_value("unseen")
            expect(page.locator("#intentMode option:checked")).to_contain_text("整句按需")
            expect(page.locator("#costTable")).to_contain_text("141")
            fixed = page.locator("#costTable").inner_text()
            for choice, score, calls in [(9, 141, 45), (0, 136, 0), (21, 133, 88), (9, 141, 45)]:
                page.click(f'[data-band="{choice}"]')
                expect(page.locator("#bandStats b").nth(0)).to_have_text(f"{score}/180")
                expect(page.locator("#bandStats b").nth(1)).to_have_text(str(calls))
                assert page.locator("#costTable").inner_text() == fixed
                fit(page)
            page.evaluate("window.scrollTo(0,0)")
            page.screenshot(path=cfg.out / f"impact-{width}.png")
            for split in page.locator("#intentSplit option").evaluate_all(
                "items=>items.map(i=>i.value)"
            ):
                page.select_option("#intentSplit", split)
                page.locator("#riskLimits button").first.click()
                expect(page.locator("#tripleRows")).not_to_be_empty()
        if panel == "routing":
            expect(page.locator("#bankTable")).to_contain_text("BGE")
            page.locator("#coverage button").last.click()
        if panel == "play":
            page.click("#next")
            page.click("#reset")
    with listen(folder) as url:
        page.goto(url)
        page.click("#missing")
        page.click("#start")
        expect(page.locator("#clarify")).to_be_visible()
        fit(page)
        page.fill("#reply", "订单 R601 请退我 12 元。")
        page.fill("#newAuth", "12")
        page.click("#sign")
        page.click("[data-op=approve]")
        expect(page.locator("#state")).to_contain_text("待提交")
        saved = page.url
    with listen(folder) as url:
        page.goto(url + "#" + saved.split("#")[1])
        page.click("[data-op=resume]")
        page.click("[data-op=retry]")
        expect(page.locator("#state")).to_contain_text("重复")
        expect(page.locator("#remaining")).to_contain_text("88.00")
        expect(page.locator("#receipts")).to_contain_text("1 张")
        fit(page)
        page.evaluate("window.scrollTo(0,0)")
        page.screenshot(path=cfg.out / f"workbench-{width}.png")
        with page.expect_download() as download:
            page.click("#export")
        data = download.value.path().read_bytes()
        assert verify(json.loads(data))["remaining_cents"] == 8800
        assert hashlib.sha256(data).hexdigest() in page.locator("#command").text_content()
        page.click("#start")
        page.click("[data-op=approve]")
        page.click("#followup button")
        expect(page.locator("#state")).to_contain_text("关闭")
        expect(page.locator("#receipts")).to_contain_text("0 张")
    paused = Paused()
    with listen(folder, paused) as url:
        page.goto(url)
        page.click('[data-sample="5"]')
        page.click("#start")
        assert paused.ready.wait(5)
        page.click("#followup button")
        expect(page.locator("#state")).to_contain_text("关闭")
        paused.release.set()
        expect(page.locator("#start")).to_be_enabled()
        expect(page.locator("#receipts")).to_contain_text("0 张")
        expect(page.locator("[data-op=approve]")).to_be_hidden()
        expect(page.locator("#error")).to_be_hidden()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--channel", default="chromium")
    parser.add_argument("--out", type=Path, default=Path("output/playwright"))
    cfg = parser.parse_args()
    cfg.out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw, TemporaryDirectory() as folder:
        browser = pw.chromium.launch(channel=cfg.channel)
        for width in (1366, 375):
            page = browser.new_page()
            page.set_default_timeout(6500)
            errors = []
            page.on("pageerror", lambda exc, errors=errors: errors.append(str(exc)))
            try:
                exercise(page, cfg, width, Path(folder))
                assert not errors, errors
                print(width, "OK")
            except Exception:
                print(errors, page.locator("body").inner_text()[:700])
                raise
            finally:
                page.close()
        browser.close()


if __name__ == "__main__":
    main()
