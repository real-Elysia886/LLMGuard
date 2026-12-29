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
docs/refund-clarify-plan.md docs/refund-clarify-v2-plan.md docs/research-summary.md
docs/refund-repair-status.md docs/refund-next-plan.md docs/refund-clarify-replay.md
docs/refund-clarify-7b-plan.md docs/refund-clarify-roles-plan.md docs/refund-clarify-reply-plan.md
docs/refund-next-status.md docs/refund-clarify-context-plan.md docs/refund-clarify-reference-plan.md
docs/refund-clarify-chain-plan.md docs/refund-v7-plan.md docs/refund-v7-context-plan.md
docs/refund-next-v1-implementation.md docs/refund-v7-results.md
docs/refund-v8-plan.md docs/refund-v8-results.md
docs/refund-v9-plan.md docs/refund-v9-results.md scripts/viewer/v9.html scripts/viewer/v9.js
docs/refund-v10-direct-plan.md docs/refund-v10-direct.md
docs/refund-v10-cross-plan.md docs/refund-v10-cross.md
docs/refund-v10-opening-plan.md docs/refund-v10-opening.md
docs/refund-v10-plan.md docs/refund-v10-results.md scripts/viewer/v10.html scripts/viewer/v10.js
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
docs/refund-alignment-goal.md docs/refund-compare.md docs/refund-compare.png
docs/refund-contrast-goal.md docs/refund-contrast-revision.md docs/refund-cooperation-goal.md
docs/refund-dialogue-goal.md docs/refund-grounding-goal.md docs/refund-handoff-goal.md
docs/refund-history-goal.md docs/refund-reconsider-goal.md docs/refund-resolver-goal.md
docs/refund-shift-freeze.md docs/refund-shift-goal.md docs/refund-span-goal.md
docs/refund-span-intake.md docs/refund-span.md docs/refund-span.png docs/refund-speaker-goal.md
docs/refund-transfer-goal.md docs/refund-dual.md scripts/viewer/assist.css scripts/viewer/assist.html
scripts/viewer/assist.js scripts/viewer/compare.css scripts/viewer/compare.html
scripts/viewer/compare.js
docs/refund-components.md docs/refund-components-goal.md docs/refund-components-method.md
docs/refund-components-intake.md docs/refund-token.md docs/refund-token-goal.md
docs/refund-token-method.md docs/refund-token-intake.md docs/refund-sequence.md docs/refund-bridge.md
docs/refund-sequence-intake.md docs/refund-sequence-method.md docs/refund-sequence-goal.md
docs/refund-focus-plan.md
docs/refund-focus.md docs/refund-field-plan.md docs/refund-repair.md
docs/refund-spec-plan.md docs/refund-spec.md scripts/viewer/spec.html scripts/viewer/interview.html
scripts/viewer/review.html scripts/viewer/review.css scripts/viewer/review.js
scripts/viewer/sequence.html scripts/viewer/sequence.css scripts/viewer/sequence.js
scripts/viewer/clarify.html scripts/viewer/clarify.js scripts/viewer/v7.html scripts/viewer/v7.js scripts/viewer/v8.html scripts/viewer/v8.js
""".split()
EVIDENCE = """
clarify-speaker/inputs.json.gz clarify-speaker/base.json.gz clarify-speaker/task.json.gz
clarify-speaker/adapted.json.gz clarify-speaker/general.json.gz clarify-speaker/report.json.gz
spec/PLAN.md spec/controls.py.txt spec/inputs.json.gz spec/observations.json.gz
spec/retest-lock.json.gz spec/retest.json.gz
repair/lineage.json repair/originals.json.gz repair/alignment.json.gz
repair/bridge-encodings.json.gz
repair/audit.json.gz repair/audit-report.json.gz repair/expanded-race.json.gz
repair/typing-revisions.json.gz repair/route-controls.json.gz
repair/field-inputs.txt repair/field.txt repair/field-lock.json.gz repair/field-maintenance.json.gz
repair/screen-revisions.json.gz repair/field-dev.json.gz repair/field-hold.json.gz repair/past-reads.json.gz repair/past-results.json.gz
repair/probe-lock.json.gz repair/probe.json.gz repair/separation-lock.json.gz repair/separation.json.gz
repair/perforation-lock.json.gz repair/perforation-paired-lock.json.gz repair/perforation.json.gz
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
banking77-context.json banking77-cooperation.json banking77-history.json banking77-refund.json
bitext-LICENSE.txt bitext-handoff.json bitext-refund.json clinc-LICENSE.txt clinc-oos.json
compare/binding.json compare/replay.json.gz compare/smoke.json compare/v2/binding.json
compare/v2/initial.json compare/v2/retry.json compare/v3/attempt3.json compare/v3/binding.json
compare/v3/first.json compare/v3/low-memory.json compare/v3/smoke.json compare/v4/first.json compare/v4/binding.json
compare/v4/replay.json.gz compare/v4/smoke.json contrast/README.md contrast/balanced.json
contrast/calibration.json contrast/head.json contrast/host.json.gz contrast/lengths.json.gz
contrast/lengths.txt contrast/live.json.gz contrast/lock.json contrast/parallel.json
contrast/race.json contrast/report.json.gz contrast/roles.json.gz contrast/roles.txt
contrast/topics.txt contrast/vectors.json.gz grounding/development-omissions.json
grounding/development-visible.json grounding/head.json grounding/host.json.gz
grounding/live.json.gz grounding/lock.json grounding/omissions.txt grounding/omitted.json.gz
grounding/race.json grounding/report.json.gz grounding/support.json grounding/topics.txt
grounding/vectors.json.gz massive-dialogue.json reconsider/development-01-head.json
reconsider/development-01.json reconsider/head.json reconsider/host.json.gz
reconsider/live.json.gz reconsider/lock.json reconsider/race.json reconsider/report.json.gz
reconsider/support.json reconsider/topics.txt refund-advisor-lock.json
refund-advisor-report.json refund-advisor-smoke.json refund-alignment-host.json.gz
refund-alignment-live.json.gz refund-alignment-lock.json refund-alignment-race.json
refund-alignment-report.json refund-alignment-test.txt refund-assist-amount.json
refund-assist-lock.json refund-assist-report.json refund-assist-smoke.json refund-audit.json
refund-cooperation-head.json refund-cooperation-live.json.gz refund-cooperation-lock.json
refund-cooperation-report.json refund-cooperation-test.txt refund-cooperation-train.json.gz
refund-cooperation-train.txt refund-dialogue-complement.json.gz refund-dialogue-head.json
refund-dialogue-host.json.gz refund-dialogue-live.json.gz refund-dialogue-lock.json
refund-dialogue-race.json refund-dialogue-report.json refund-dialogue-test.txt
refund-handoff-host.json.gz refund-handoff-live.json.gz refund-handoff-lock.json
refund-handoff-race.json refund-handoff-report.json refund-handoff-test.txt
refund-history-head.json refund-history-host.json.gz refund-history-live.json.gz
refund-history-lock.json refund-history-race.json refund-history-report.json
refund-history-test.txt refund-resolver-extra.json.gz refund-resolver-head.json
refund-resolver-host.json.gz refund-resolver-live.json.gz refund-resolver-lock.json
refund-resolver-pilot.json refund-resolver-race.json refund-resolver-report.json
refund-resolver-test.txt refund-resolver-train.txt refund-resolver-vectors.json.gz
refund-shift-heads.json refund-shift-host.json.gz refund-shift-live.json.gz
refund-shift-lock.json refund-shift-report.json refund-shift-test.txt refund-shift-train.bin.gz
refund-shift-vectors.json refund-speaker-head.json refund-speaker-host.json.gz
refund-speaker-live.json.gz refund-speaker-lock.json refund-speaker-race.json
refund-speaker-report.json refund-speaker-test.txt refund-speaker-train.txt
refund-speaker-vectors.json.gz refund-topic.json refund-transfer-binary.json
refund-transfer-heads.json refund-transfer-host.json.gz refund-transfer-live.json.gz
refund-transfer-lock.json refund-transfer-report.json refund-transfer-test.txt
refund-transfer-topics.txt refund-transfer-vectors.bin.gz refund-transfer-vectors.json
span/README.md span/development.json.gz span/host.json.gz span/initial.json.gz span/live.json.gz
span/lock.json span/parallel.json span/probes.json span/race.json span/report.json.gz
span/support-initial.json span/support.json span/topics.txt span/vectors.json.gz
components/binding.json components/challenge-asserted.json.gz
components/challenge-consensus.json.gz components/challenge.json.gz components/challenge.txt
components/consensus.json components/context.json.gz components/context.txt
components/development.txt components/gate.json components/heads.json
components/history-consensus.json.gz components/history-first.json.gz
components/history-state.json.gz components/history.json.gz components/host.json.gz
components/issues.txt components/live.json.gz components/lock.json components/outside.json
components/polarity.json.gz components/polarity.txt components/predicates.txt components/race.json
components/report.json.gz components/services.txt components/state.json components/vectors.json.gz
token/basic.json.gz token/binding.json token/concurrent.json.gz token/conditions.txt
token/context.json.gz token/diagnosis.json.gz token/edits.json.gz token/edits.txt
token/history.json.gz token/host.json.gz token/live.json.gz token/lock.json token/model.json
token/outside.json token/polarity.json.gz token/race.json.gz token/report.json.gz
token/services.txt sequence/binding.json sequence/conditions.txt sequence/external.json
sequence/host.json.gz sequence/live.json.gz sequence/lock.json sequence/model.json
sequence/paired.json.gz sequence/pairs.txt sequence/policy.json sequence/race.json.gz
sequence/regression.json.gz sequence/report.json.gz sequence/services.txt
sequence/bridge-model.json sequence/bridge-live.json.gz sequence/bridge-report.json
sequence/bridge-ood-live.json.gz sequence/bridge-ood-model.json sequence/bridge-ood-report.json
sequence/focus-external.json sequence/focus-fresh-live.json.gz sequence/focus-fresh-lock.json
sequence/focus-fresh-report.json.gz sequence/focus-held-live.json.gz sequence/focus-held-lock.json
sequence/focus-history.json.gz sequence/focus-host.json.gz sequence/focus-policy.json
sequence/focus-race.json.gz sequence/focus-services.txt sequence/focus.json
sequence/focus-fresh-dual.json.gz sequence/focus-fresh-dual-v1.json.gz
sequence/focus-fresh-dual-report.json.gz sequence/focus-dual-host.json.gz
sequence/focus-dual-host-v1.json.gz
""".split()
for study in ("clarify", "clarify-v2"):
    EVIDENCE.extend(f"{study}/{name}.json.gz" for name in ("lock", "heads", "report"))
    for reader in ("base", "adapted", "general", "task"):
        if reader == "task" and study == "clarify":
            continue
        stages = ("first", "repeat") if reader == "general" else ("fit", "first", "repeat")
        EVIDENCE.extend(f"{study}/{reader}-{stage}.json.gz" for stage in stages)
for study, entries in {
    "clarify-7b": "lock first repeat speaker report",
    "clarify-context": "fit report",
    "clarify-audit": "cases",
    "amount-v7": (
        "lock heads compact-fit full-fit s411-fit s587-fit s941-fit "
        "task-first base-first compact-first reply-first s411-first s587-first s941-first "
        "general7-first general7-repeat s941-repeat s587-repeat s411-repeat reply-repeat "
        "compact-repeat base-repeat task-repeat report"
    ),
    "amount-v7-context": "lock first repeat report",
    "amount-v10-cross": "report",
    "amount-v10-opening": "lock base-first task-first task-repeat base-repeat report",
    "amount-v10-direct": (
        "base-first task-first s411-first s587-first s941-first general7-first "
        "general7-repeat s941-repeat s587-repeat s411-repeat task-repeat base-repeat report"
    ),
    "amount-v10": (
        "lock shared-fit head base-first two-first shared-first two411-first general7-first "
        "general7-repeat two411-repeat shared-repeat two-repeat base-repeat report"
    ),
    "amount-v9": (
        "lock heads base-fit s411-fit s587-fit s941-fit task-first base-first old411-first "
        "s411-first s587-first s941-first general7-first general7-repeat s941-repeat "
        "s587-repeat s411-repeat old411-repeat base-repeat task-repeat report analysis"
    ),
    "amount-v8": (
        "lock compact-first s411-first s587-first s941-first general7-first "
        "general7-repeat s941-repeat s587-repeat s411-repeat compact-repeat report"
    ),
    "clarify-chain": (
        "lock base-first task-first reply-first general7-first general7-repeat reply-repeat "
        "task-repeat base-repeat report"
    ),
    "clarify-reference": (
        "lock heads base-fit action-fit slot-fit base-first action-first slot-first "
        "general_action-first general_slot-first general_slot-repeat general_action-repeat "
        "slot-repeat action-repeat base-repeat report"
    ),
    "clarify-roles": (
        "lock heads base-fit task-fit role-fit base-hold task-hold role-hold general7-hold report"
    ),
    "clarify-reply": (
        "lock heads base-fit reply-fit task-open base-first reply-first general7-first "
        "general7-repeat reply-repeat base-repeat report"
    ),
}.items():
    EVIDENCE.extend(f"{study}/{name}.json.gz" for name in entries.split())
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


def delivery_paths(names: list[str]) -> list[str]:
    seen = set()
    for name in names:
        if (
            any(ch in name for ch in "\\:\r\n")
            or any(part in ("", ".", "..") for part in name.split("/"))
            or name.casefold() in seen
        ):
            raise ValueError(f"ambiguous delivery path: {name!r}")
        seen.add(name.casefold())
    return sorted(names)


def source_names() -> list[str]:
    names = [
        *DOCUMENTS,
        *("evidence/" + s for s in EVIDENCE),
        *("llmguard/assets/" + s for s in ASSETS),
    ]
    for folder in PYTHON_DIRS:
        names.extend(p.relative_to(ROOT).as_posix() for p in (ROOT / folder).glob("*.py"))
    return delivery_paths(names)


def check_tracked() -> None:
    """Run in the release checkout, independently of the delivery allow-list."""
    raw = subprocess.check_output(["git", "ls-files", "--cached", "-z"], cwd=ROOT)
    expected = set(raw.decode("utf8").rstrip("\0").split("\0"))
    actual = set(source_names())
    if expected != actual:
        raise ValueError(
            f"release inventory differs: omitted {sorted(expected - actual)}, "
            f"outside index {sorted(actual - expected)}"
        )
    print(f"Matched {len(actual)} release paths against the Git index")


def snapshot(target: Path) -> None:
    for name in source_names():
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


def verify_sources(full: Path, sources: Path) -> int:
    """After verifying the full manifest, compare the source ZIP file by file."""
    with ZipFile(full) as packaged, ZipFile(sources) as standalone:
        included = delivery_paths(packaged.namelist())
        separate = delivery_paths(standalone.namelist())
        if not included or not separate:
            raise ValueError("empty source archive")
        prefix = included[0].split("/")[0] + "/source/"
        root = separate[0].split("/")[0] + "/"
        names = [s.removeprefix(prefix) for s in included if s.startswith(prefix)]
        if not names or [root + name for name in names] != separate:
            raise ValueError("source inventory mismatch")
        for name in names:
            if packaged.read(prefix + name) != standalone.read(root + name):
                raise ValueError("source contents differ: " + name)
        return len(names)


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
        raise ValueError("expected a PDF report")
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
        run(
            work,
            "scripts.refund_compare_report",
            "-o",
            str((release / "LLMGuard-Spans.html").resolve()),
        )
        run(
            work,
            "scripts.refund_sequence_report",
            "-o",
            str((release / "LLMGuard-Sequence.html").resolve()),
        )
        run(work, "scripts.refund_recheck")
        run(
            work,
            "scripts.refund_repair_report",
            "-o",
            str((release / "LLMGuard-Review.html").resolve()),
        )
        run(work, "scripts.refund_dual_check")
        run(work, "scripts.refund_dual_host")
        run(
            work,
            "scripts.refund_spec_report",
            "-o",
            str((release / "LLMGuard-Spec.html").resolve()),
        )
        run(
            work,
            "scripts.refund_clarify_cases",
            "-o",
            str((release / "LLMGuard-Research.html").resolve()),
        )
        for round_id in ("v7", "v8", "v9", "v10"):
            run(
                work,
                f"scripts.refund_{round_id}_cases",
                "--output",
                str((release / ("amount-" + round_id)).resolve()),
            )
        run(work, "scripts.refund_v10_cross", "export", "--output", str(release / "amount-v10"))
        run(
            work,
            "scripts.refund_v10_opening",
            "export",
            "--output",
            str(release / "amount-v10/v10-openings.csv"),
        )
        run(work, "scripts.acceptance", "--stress", "-o", str(release / "acceptance"))
        if pdf:
            shutil.copyfile(pdf, release / "LLMGuard.pdf")
        card = "[研究报告](LLMGuard.pdf)" if pdf else "[项目卡](source/docs/project-card.html)"
        guide = f"""# LLMGuard · 小模型退款 Agent

第十轮另有[业务名替换实验](source/docs/refund-v10-opening.md)和[首问逐句记录](amount-v10/v10-openings.csv)。这些句式和业务都来自原题。

先看[第十轮现场计时与实际工单](amount-v10/v10.html)，再读[独立判断全部短答](source/docs/refund-v10-direct.md)与[固定首问的交叉回放](source/docs/refund-v10-cross.md)。[组合汇总](amount-v10/v10-cross.csv)和[逐笔差异](amount-v10/v10-cross-cases.csv)单列事后诊断。此前还有[第九轮难例与完整工单](amount-v9/v9.html)、[第八轮的金额与犹豫对照](amount-v8/v8.html)和[第七轮的完整任务](amount-v7/v7.html)。打开[前六轮回放](LLMGuard-Research.html)，对照[小模型追问、指代与完整对话实验](source/docs/research-summary.md)。阅读[复算与新消息演示](source/docs/refund-clarify-replay.md)，可在无模型的环境中复核。研究报告中的本机链接在其他电脑上请改用源码中的 Markdown 版。下面保留历史实验入口。

1. 先完整解压，打开[商品规格对照](LLMGuard-Spec.html)，切换同一部件的使用时机。再打开[修复前后对照](LLMGuard-Review.html)。选择“已退款复核”，搜索 AUZ002。回到“新业务留出”，依次查看“拦下误问”和“丢失正例”。[第 20 轮研究路由未达标](source/docs/refund-repair.md)，未接入默认 Agent。
2. 在[第 16 轮工单复核台](LLMGuard-Sequence.html)切换竹篱订单的不同表述，然后查看“并发撤回”的迟到结果和审批记录。
3. [投递文案和 90 秒演示](source/INTERVIEW.md) · [实验和失败样本](source/RESULTS.md)
4. [维护交接](source/HANDOFF.md) · [开发与复现](source/DEVELOPMENT.md) · [许可](source/THIRD_PARTY.md)
5. [验收摘要](acceptance/acceptance.json) · [合成账本](acceptance/audit.json) · [文件摘要](SHA256SUMS.txt)

打开 [退款 Agent](LLMGuard-Agent.html)，按 [Agent 实验指南](source/docs/refund-agent.md) 核对数据和复现步骤。四分类学生在浏览器中实时运行，Q8 判断和工单事件均为回放。网页不写账本，请勿输入真实资料。

在“复核队列”点击“保留提案”，任选一条打开工单。比较同一申请在“审批与重试”和“批准后撤回”两种流程中的收据。也可以从“全部”查看没有进入审批的消息。

另有 [分段实验](LLMGuard-Spans.html)、[退款 Agent](LLMGuard-Agent.html)、[Qwen3 五路对照](LLMGuard-Q8.html)、[工作台历史实验](LLMGuard.html) 和 {card}。研究页和历史演示均可离线双击打开。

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
        source_count = verify_sources(stage / full.name, stage / source_only.name)
        sums = "".join(
            checksum_line(p.name, (stage / p.name).read_bytes()) for p in (full, source_only)
        )
        (stage / sidecar.name).write_text(sums, encoding="utf8", newline="\n")
        for dest in destinations:
            (stage / dest.name).rename(dest)
    print(f"Verified {count} files in {full.name} and {source_count} matching source files\n{sums}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="fresh release directory")
    mode.add_argument("--check-tracked", action="store_true", help="compare source list with Git")
    mode.add_argument("--verify", type=Path, help="verify an existing full release ZIP")
    parser.add_argument("--pdf", type=Path, help="include a PDF research report")
    parser.add_argument(
        "--source", type=Path, help="compare a second source-only ZIP with --verify"
    )
    args = parser.parse_args()
    if args.check_tracked:
        if args.pdf or args.source:
            parser.error("--check-tracked takes no other arguments")
        check_tracked()
    elif args.verify:
        if args.pdf:
            parser.error("--pdf requires --output")
        print(f"Verified {verify_archive(args.verify)} files in {args.verify.name}")
        if args.source:
            print(f"Matched {verify_sources(args.verify, args.source)} source files")
    else:
        if args.source:
            parser.error("--source requires --verify")
        build(args.output.absolute(), args.pdf)


if __name__ == "__main__":
    main()
