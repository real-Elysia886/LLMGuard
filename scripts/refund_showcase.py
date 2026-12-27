"""Package a small, offline interview copy from a previously built full release."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.bundle import MANIFEST, archive, checksum_line, digest, files, manifest
from scripts.refund_shift_eval import require
from scripts.refund_spec_eval import REPORT, unpack
from scripts.refund_spec_report import payload, render

PAGES = ("Agent", "Review", "Spec", "Sequence")
NOTICES = ("LICENSE", "THIRD_PARTY.md", "evidence/bitext-LICENSE.txt", "evidence/clinc-LICENSE.txt")


def build(release: Path, output: Path) -> None:
    output = output.absolute()
    package = output.parent / (output.name + ".zip")
    sha = output.parent / (output.name + ".sha256")
    for p in (output, package, sha):
        if p.exists() or p.is_symlink():
            raise FileExistsError("choose an unused output path")
    checks = {}
    for line in (release / MANIFEST).read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ", 1)
        require(name not in checks, "duplicate manifest entry")
        checks[name] = expected

    def read(name: str) -> bytes:
        data = (release / name).read_bytes()
        require(digest(data) == checks[name], "release file changed " + name)
        return data

    data = payload()
    require(
        read("LLMGuard-Spec.html") == render(data).encode("utf8")
        and read("source/evidence/spec/retest.json.gz") == REPORT.read_bytes(),
        "different source version",
    )
    totals = data["metrics"]["all"]
    timing = json.loads(read("source/evidence/refund-agent-race.json"))["cases"]["SNZ007-0"]
    ns = timing["ns"]
    require(
        digest(read("source/evidence/repair/field-hold.json.gz"))
        == digest((REPORT.parents[1] / "repair/field-hold.json.gz").read_bytes()),
        "different field run",
    )
    hold = unpack(REPORT.parents[1] / "repair/field-hold.json.gz")
    m = hold["report"]["metrics"]["all"]
    require(
        [m[s]["mistakes"] for s in ("dual", "screened")] == [12, 0]
        and [m[s]["correct"] for s in ("dual", "screened")] == [32, 28]
        and not hold["report"]["passes"]
        and totals["after"]["mistakes"] == 0
        and totals["after"]["correct"] == totals["before"]["correct"]
        and totals["after"]["positive"] - totals["after"]["correct"] == 11
        and totals["after"]["negative"] == 72
        and timing["result"]["decision"]["keep"]
        and timing["result"]["advice"] == "discard"
        and timing["audit"]["remaining_cents"] == 10000
        and not timing["audit"]["receipts"]
        and ns["start"] == 0 < ns["withdrawn"] < ns["finish"],
        "stale interview example",
    )
    home = read("source/scripts/viewer/interview.html").decode("utf8")
    for slot, value in (
        ("cancel", f"{ns['withdrawn'] / 1e6:.1f}"),
        ("finish", f"{ns['finish'] / 1e6:.1f}"),
        ("false", str(totals["before"]["mistakes"])),
        ("hits", str(totals["after"]["correct"])),
    ):
        tag = "@" + slot + "@"
        require(home.count(tag) == 1, "template drift")
        home = home.replace(tag, value)
    notes = "LLMGuard · 本包摘自完整交付版。下列路径指向完整源码包，附项目许可和第三方声明。"
    for name in NOTICES:
        notes += "\n\n" + read("source/" + name).decode("utf8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp) / output.name
        directory.mkdir()
        for name in ("LLMGuard.pdf", *(f"LLMGuard-{page}.html" for page in PAGES)):
            (directory / name).write_bytes(read(name))
        for name, text in (("index.html", home), ("NOTICES.txt", notes), (MANIFEST, "")):
            (directory / name).write_text(
                text or manifest(directory), encoding="utf8", newline="\n"
            )
        require(
            all(
                (directory / link.partition("#")[0]).is_file()
                for link in re.findall('href="([^"]+)"', home)
            ),
            "missing interview target",
        )
        dest = Path(tmp) / package.name
        archive(directory, dest, output.name)
        with ZipFile(dest) as z:
            require(
                len(z.namelist()) == len(files(directory))
                and all(
                    z.read(output.name + "/" + f.name) == f.read_bytes() for f in files(directory)
                ),
                "interview archive changed",
            )
        checksum = checksum_line(package.name, dest.read_bytes())
        (Path(tmp) / sha.name).write_text(checksum, encoding="utf8", newline="\n")
        for item in (output, package, sha):
            (Path(tmp) / item.name).rename(item)
    print(package, package.stat().st_size, checksum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path("output/LLMGuard-Verified"))
    parser.add_argument("--output", type=Path, default=Path("output/LLMGuard-Showcase"))
    args = parser.parse_args()
    build(args.release, args.output)
