"""Break the paired dual trial down by language and held-out source families."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.refund_focus_data import EXTERNAL, group, services
from scripts.refund_focus_eval import path, suite
from scripts.refund_intent_data import digest
from scripts.refund_shift_eval import compress, require
from scripts.refund_transfer_check import unpack

TRIAL = path("fresh", "dual")
REPORT = path("fresh", "dual-report")


def report(trial: Path = TRIAL):
    rows, _ = suite("fresh")
    dual = unpack(trial)
    prior = unpack(path("fresh"))
    require(len(rows) == dual["rows"] == 3040, "dual row count")
    require(set(dual["records"]) == {r.key for r in rows}, "dual row keys")
    counts = Counter()
    deltas = Counter()
    families = {service.order: service.family for service in services()}
    family_counts = Counter()
    for row in rows:
        source = "external" if group(row) in EXTERNAL else "main"
        key = (source, row.lang, "positive" if row.gold else "negative")
        after = dual["records"][row.key]
        before = prior["records"]["focus/" + row.key]
        counts[key + (after["action"],)] += 1
        deltas[key] += int(after["action"] == "ask") - int(before["action"] == "ask")
        if row.gold:
            family_counts[(families[row.order], row.lang, "before")] += int(
                before["action"] == "ask"
            )
            family_counts[(families[row.order], row.lang, "after")] += int(after["action"] == "ask")
    false_questions = sum(
        value
        for (source, lang, label, action), value in counts.items()
        if label == "negative" and action == "ask"
    )
    false_proposals = sum(
        value
        for (source, lang, label, action), value in counts.items()
        if label == "negative" and action == "propose"
    )
    require(false_questions == 0 and false_proposals == 0, "dual safety gate")
    return dict(
        schema="llmguard.dual.report.v1",
        source=trial.as_posix(),
        rows=len(rows),
        source_counts={
            source: sum(value for key, value in counts.items() if key[0] == source)
            for source in ("main", "external")
        },
        counts={"|".join(key): value for key, value in sorted(counts.items())},
        ask_delta={"|".join(key): value for key, value in sorted(deltas.items())},
        positive_families={"|".join(key): value for key, value in sorted(family_counts.items())},
        safety=dict(false_questions=false_questions, false_proposals=false_proposals),
        trial_digest=digest(dual),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--trial", type=Path, default=TRIAL)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    result = report(args.trial)
    if args.save:
        require(not args.report.exists(), "fresh dual report required")
        compress(args.report, result)
    require(digest(unpack(args.report)) == digest(result), "dual report drift")
    print(result)


if __name__ == "__main__":
    main()
