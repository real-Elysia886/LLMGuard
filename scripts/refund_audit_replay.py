"""Re-run the audit's actual messages, including its old failures. None is a blind benchmark."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

from scripts import refund_focus_data as fresh
from scripts.qwen_base import sha
from scripts.refund_components_book import Listing
from scripts.refund_dual import DualAgent
from scripts.refund_field import Inventory, counts, encoding, outcome, run_ticket
from scripts.refund_focus import FocusAgent
from scripts.refund_handoff import Origin
from scripts.refund_intent_data import digest
from scripts.refund_lineage import FOLDER
from scripts.refund_q8 import arguments
from scripts.refund_shift_data import Case
from scripts.refund_shift_eval import compress, require
from scripts.refund_token_runtime import encoder
from scripts.refund_transfer_check import unpack

CASES = FOLDER / "audit.json.gz"
REPORT = FOLDER / "audit-report.json.gz"
ROUTES = (FocusAgent, DualAgent)
SIZES = dict(intent=320, strict=80, paired=640, prospect1=512)


def inventory(data):
    listings = []
    for i, line in enumerate(data["catalogue"].splitlines(), 1):
        for j, lang in enumerate(("zh", "en")):
            title, part, *_ = line.split("|")[j::2]
            listings.append(Listing(f"AU{lang[0].upper()}{i:03}", title, 1, (part,)))
    require(len(listings) == 32, "audit inventory")
    return Inventory(tuple(listings))


def audit(reader=None):
    data = unpack(CASES)
    catalog = inventory(data)
    require(len(data["originals"]) == 2 * len(data["cases"]) == 3104, "audit size")
    agents = {
        (type_.__name__, src): type_(
            Origin.CUSTOMER, catalog=source.catalog(), book=source.book(), offline=reader is None
        )
        for type_ in ROUTES
        for src, source in [("old", fresh), ("new", catalog)]
    }
    results = {}
    for item in data["cases"].values():
        row = Case(**item["row"])
        code = encoding(row, item)
        for route in ROUTES:
            key = route.__name__ + "/" + row.key
            old = data["originals"][key]
            agent = agents[route.__name__, "new" if item["suite"] == "prospect1" else "old"]
            current = run_ticket(
                agent, row, code, reader=reader, record=old if not reader else None
            )
            if current["calls"]:
                require(
                    current["vector"] == old["vector"]
                    and current["position_binding"] == old["position_binding"],
                    "new model input",
                )
            before = outcome(old)
            after = outcome(current)
            if before["action"] in ("stop", "discard"):
                require(before == after, "reopened terminal state")
            results[key] = dict(
                suite=item["suite"],
                lang=row.lang,
                label=item["label"],
                before=before,
                after=after,
                trace=digest(current),
            )
    totals = {}
    for suite, size in SIZES.items():
        for route in ROUTES:
            name = route.__name__
            subset = [
                x for k, x in results.items() if k.startswith(name + "/") and x["suite"] == suite
            ]
            require(len(subset) == size, "audit denominator")
            pair = {
                stage: counts((x["label"], x[stage]) for x in subset)
                for stage in ("before", "after")
            }
            totals[suite + "/" + name] = pair
            after = pair["after"]
            require(
                after["mistakes"] == after["wrong_proposals"] == after["unscored_questions"] == 0,
                "ineligible form " + suite,
            )
            require(
                all(
                    not x["before"]["written"] or x["after"]["written"]
                    for x in subset
                    if x["label"] == "positive"
                ),
                "lost a current request",
            )
    require(
        totals["prospect1/DualAgent"]["before"]["mistakes"] == 2
        and totals["intent/DualAgent"]["before"]["mistakes"] >= 17
        and totals["prospect1/DualAgent"]["after"]["correct"] >= 12,
        "audit control missing",
    )
    return dict(
        schema="llmguard.repair.audit.v1", source=sha(CASES), results=results, totals=totals
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--save", type=Path, help="new file only")
    args = parser.parse_args()
    if args.save:
        require(not args.save.exists(), "fresh destination required")
    with encoder(args.cpu, args.base, args.server) if args.live else nullcontext() as reader:
        result = audit(reader)
        if args.save:
            compress(args.save, result)
            require(digest(result) == digest(unpack(args.save)), "audit storage drift")
        if not args.save or args.save.resolve() != REPORT.resolve():
            require(digest(result) == digest(unpack(REPORT)), "audit changed")
        for k, d in result["totals"].items():
            print(
                k,
                [
                    (a["correct"], a["mistakes"], a["unscored_questions"], a["calls"])
                    for a in d.values()
                ],
            )


if __name__ == "__main__":
    main()
