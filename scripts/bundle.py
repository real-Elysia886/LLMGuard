"""Build a local handoff from an explicit workspace snapshot, or verify its ZIP offline."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = """
.gitattributes .gitignore LICENSE pyproject.toml demo.py docs/project-card.html
docs/small-model-adaptation.md docs/small-model-lab.png
docs/training-goal.md docs/refund-routing-goal.md docs/refund-cpu-goal.md
docs/refund-context-goal.md docs/refund-lab.md docs/refund-lab.png
docs/refund-agent-goal.md docs/refund-intent-goal.md docs/refund-intent-revision.md
docs/refund-inbox-goal.md docs/refund-agent.md docs/refund-agent.png docs/refund-student.png
docs/refund-replay-goal.md
scripts/viewer/lab.html scripts/viewer/lab.css scripts/viewer/lab.js
scripts/viewer/agent.html scripts/viewer/agent.css scripts/viewer/agent.js scripts/viewer/intent.js
README.md README_zh.md CHANGELOG.md CONTRIBUTING.md DEVELOPMENT.md HANDOFF.md
INTERVIEW.md PROJECT_PLAN.md RESULTS.md SECURITY.md THIRD_PARTY.md
.github/workflows/tests.yml .github/ISSUE_TEMPLATE/bug_report.md
.github/ISSUE_TEMPLATE/feature_request.md .github/ISSUE_TEMPLATE/good_first_issue.md
""".split()
EVIDENCE = """
audit180-freeze.json release-freeze.json unseen-freeze.json holdout.json
utterance-features.json.gz routed-rejected.json startup.json stress.json clarifications.json
refund-train.txt refund-dev.txt refund-test.txt refund-stress.txt refund-followup.txt
refund-challenge.txt refund-corrections.txt refund-context.txt refund-edge.txt
refund-lock.json refund-pilot.json refund-cpu.json refund-edited-cpu.json
refund-review-lock.json refund-review.json refund-deploy-lock.json refund-deploy.json
refund-context-lock.json refund-trial.json refund-rebuild.json.gz
refund-agent-dialogues.json refund-agent-fresh.txt refund-agent-isolation-repeat.json
refund-agent-isolation.json refund-agent-lock.json refund-agent-pilot.json refund-agent-probe.json
refund-agent-race.json refund-agent-repeat.json.gz refund-agent-v3.json
refund-intent-edits.txt refund-intent-lock.json refund-intent-model.json refund-intent-quantity.json
refund-intent-repeat.json refund-intent-report.json refund-intent-test.txt refund-intent-trial.json
refund-inquiry-lock.json refund-inquiry-model.json refund-inquiry-repeat.json
refund-inquiry-report.json refund-inquiry-test.txt refund-inquiry-trial.json refund-inbox.json
refund-host-replay.json.gz
""".split()
ASSETS = """
audit180.json bge-small-en-v1.5-q8_0-router.json blind.json cases.jsonl challenge.json
contexts.json contrast.json features.json.gz field.json final.json holdout.json lab.css
lab.html lab.js probe.json prospective.json qwen2.5-0.5b-instruct-q4_k_m-router.json
release.json reserve.json routing-index.json routing.json.gz samples-index.json
samples.json.gz shift.json tasks.json transfer.json unseen.json utterance.json
workbench.css workbench.html workbench.js
""".split()
PYTHON_DIRS = (
    "llmguard",
    "llmguard/attacks",
    "llmguard/validators",
    "llmguard/tests",
    "llmguard/tests/attacks",
    "scripts",
)
MANIFEST = "SHA256SUMS.txt"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot(target: Path) -> None:
    names = [
        *DOCUMENTS,
        *("evidence/" + s for s in EVIDENCE),
        *("llmguard/assets/" + s for s in ASSETS),
    ]
    for folder in PYTHON_DIRS:
        names.extend(p.relative_to(ROOT).as_posix() for p in (ROOT / folder).glob("*.py"))
    for name in sorted(names):
        src = ROOT / name
        if not src.is_file() or src.resolve() != src:
            raise ValueError(f"missing or linked source file: {name}")
        dest = target / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dest)


def files(directory: Path) -> list[Path]:
    return sorted((p for p in directory.rglob("*") if p.is_file()), key=Path.as_posix)


def checksum_line(name: str, data: bytes) -> str:
    return f"{digest(data)}  {name}\n"


def manifest(directory: Path) -> str:
    return "".join(
        checksum_line(p.relative_to(directory).as_posix(), p.read_bytes())
        for p in files(directory)
        if p != directory / MANIFEST
    )


def archive(directory: Path, output: Path, prefix: str) -> None:
    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=9) as z:
        for path in files(directory):
            z.write(path, prefix + "/" + path.relative_to(directory).as_posix())
    with ZipFile(output) as z:
        if z.testzip() is not None:
            raise ValueError(f"bad CRC: {output.name}")


def verify_archive(path: Path) -> int:
    """Check the full release without extracting or executing its contents."""
    with ZipFile(path) as z:
        names = z.namelist()
        if not names or len(set(n.casefold() for n in names)) != len(names):
            raise ValueError("empty archive or duplicate path")
        prefix = names[0].split("/")[0] + "/"
        for name in names:
            if (
                not name.startswith(prefix)
                or any(s in ("", ".", "..") for s in name.split("/"))
                or any(c in name for c in "\\:\r\n")
            ):
                raise ValueError(f"unexpected archive path: {name!r}")
        index = prefix + MANIFEST
        if index not in names or prefix + "source/HANDOFF.md" not in names:
            raise ValueError("expected the full release ZIP with a manifest and handoff")
        actual = "".join(
            checksum_line(name[len(prefix) :], z.read(name))
            for name in sorted(names)
            if name != index
        )
        if actual != z.read(index).decode("utf8"):
            raise ValueError("archive disagrees with the checksum manifest")
        return len(names) - 1


def run(cwd: Path, *args: str) -> None:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    env.pop("PYTHONPATH", None)
    subprocess.run([sys.executable, "-m", *args], check=True, cwd=cwd, env=env)


def build(output: Path, pdf: Path | None) -> None:
    full = output.parent / (output.name + ".zip")
    source_only = output.parent / (output.name + "-source.zip")
    sidecar = output.parent / (output.name + ".sha256")
    destinations = (output, full, source_only, sidecar)
    for dest in destinations:
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"choose a fresh output name: {dest}")
    if pdf and (pdf.suffix.lower() != ".pdf" or not pdf.read_bytes().startswith(b"%PDF-")):
        raise ValueError("expected a PDF project card")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "artifacts"
        release = stage / output.name
        source = release / "source"
        snapshot(source)
        # Build on a second copy so build/, egg-info and bytecode cannot enter either archive.
        work = Path(tmp) / "build-tree"
        shutil.copytree(source, work)
        archive(source, stage / source_only.name, output.name + "-source")
        run(work, "build", "--wheel", "--no-isolation", "-o", str(release))
        (wheel,) = release.glob("*.whl")
        with ZipFile(wheel) as z:
            if z.testzip() is not None:
                raise ValueError("wheel CRC check failed")
            for name in ASSETS:
                member = "llmguard/assets/" + name
                if z.read(member) != (source / member).read_bytes():
                    raise ValueError(f"wheel asset mismatch: {name}")
        run(work, "llmguard", "demo", "-o", str(Path(tmp) / "lab"))
        shutil.copyfile(Path(tmp) / "lab/index.html", release / "LLMGuard.html")
        run(work, "scripts.refund_report", "-o", str((release / "LLMGuard-Q8.html").resolve()))
        run(
            work,
            "scripts.refund_agent_report",
            "-o",
            str((release / "LLMGuard-Agent.html").resolve()),
        )
        run(work, "scripts.refund_recheck")
        run(work, "scripts.acceptance", "--stress", "-o", str(release / "acceptance"))
        if pdf:
            shutil.copyfile(pdf, release / "LLMGuard.pdf")
        card = "[一页项目卡](LLMGuard.pdf)" if pdf else "[项目卡](source/docs/project-card.html)"
        guide = f"""# LLMGuard · 小模型退款 Agent

1. 先完整解压。看 {card}，再打开 [退款 Agent](LLMGuard-Agent.html)。用“工单回放”查看撤回，在“本地试句”改写一条虚构消息。无需安装依赖。
2. [投递文案和 90 秒演示](source/INTERVIEW.md) · [实验和失败样本](source/RESULTS.md)
3. [维护交接](source/HANDOFF.md) · [开发与复现](source/DEVELOPMENT.md) · [许可](source/THIRD_PARTY.md)
4. [验收摘要](acceptance/acceptance.json) · [合成账本](acceptance/audit.json) · [文件摘要](SHA256SUMS.txt)

在 [Agent 实验指南](source/docs/refund-agent.md) 核对数据和复现步骤。四分类学生在浏览器中实时运行，Q8 判断和工单事件均为回放。网页不写账本，请勿输入真实资料。

在“复核队列”点击“保留提案”，任选一条打开工单。比较同一申请在“审批与重试”和“批准后撤回”两种流程中的收据。也可以从“全部”查看没有进入审批的消息。

另有 [Qwen3 五路对照](LLMGuard-Q8.html) 和 [工作台历史实验](LLMGuard.html)。三个网页都能离线双击打开。

源码和实验材料在 `source/`。在独立 Python 环境中，从本目录执行以下命令可体验本机工作台。

```powershell
python -m pip install ./{wheel.name}
python -m llmguard verify acceptance/audit.json
python -m llmguard workbench --planner student --open
```

安装依赖可能需要联网。工作台只用合成订单，默认示例选用离线字词方案。外部模型与运行时需另行准备。
"""
        (release / "START_HERE.md").write_text(guide, encoding="utf8", newline="\n")
        (release / MANIFEST).write_text(manifest(release), encoding="utf8", newline="\n")
        archive(release, stage / full.name, output.name)
        count = verify_archive(stage / full.name)
        sums = "".join(
            checksum_line(p.name, (stage / p.name).read_bytes()) for p in (full, source_only)
        )
        (stage / sidecar.name).write_text(sums, encoding="utf8", newline="\n")
        for dest in destinations:
            (stage / dest.name).rename(dest)
    print(f"Verified {count} files in {full.name}\n{sums}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="fresh release directory")
    mode.add_argument("--verify", type=Path, help="verify an existing full release ZIP")
    parser.add_argument("--pdf", type=Path, help="include a print-checked project card")
    args = parser.parse_args()
    if args.verify:
        if args.pdf:
            parser.error("--pdf requires --output")
        print(f"Verified {verify_archive(args.verify)} files in {args.verify.name}")
    else:
        build(args.output.absolute(), args.pdf)


if __name__ == "__main__":
    main()
