"""Publish only the compact evidence needed to examine every decision, case branch and race offline."""

from __future__ import annotations

import argparse
import base64
import gzip
from pathlib import Path

from scripts.qwen_base import sha
from scripts.refund_assist_report import VIEW, flatten, safe_json, trials
from scripts.refund_eval import read
from scripts.refund_intent_data import digest
from scripts.refund_sequence_check import gates, matched
from scripts.refund_sequence_data import EXTERNAL, SOURCE, material
from scripts.refund_sequence_eval import HOST, LOCK, RACE, REPORT, TRIAL
from scripts.refund_sequence_preview import BINDING, EXAMPLE, context, position, verify
from scripts.refund_sequence_race import MODES, selected, validate, validate_cache
from scripts.refund_sequence_replay import ARMS, LIMIT, LIVE, NEW, stats
from scripts.refund_sequence_services import services
from scripts.refund_shift_eval import require
from scripts.refund_token_replay import stub
from scripts.refund_transfer_check import unpack

OUTPUT = Path("output/LLMGuard-Sequence.html")


def record(r, name, live, doc, host, mark):
    actual = {k: live[k][r.key] for k in LIVE}
    decisions = doc["cases"][r.key]
    require(
        all(decisions[k] == stub(d) for k, d in actual.items()) and set(decisions) == set(ARMS),
        "changed observation",
    )
    d = actual[NEW]
    entry = dict(
        id=r.key,
        group=name,
        external=name in EXTERNAL,
        lang=r.lang,
        order=r.order,
        cents=r.cents,
        message=r.message,
        text=r.text,
        gold=r.gold,
        mark=mark,
        actions={k: [v["action"], v["reason"]] for k, v in decisions.items()},
        calls=d["calls"],
        tokens=d["tokens"],
        ms={k: v["ms"] for k, v in actual.items()},
        flows={k: trials(r, v, host[k]) for k, v in actual.items()},
    )
    if name in EXTERNAL:
        entry["source"] = r.group
    if "position" in d:
        entry["predicate"] = position(d["position"])
    if "contextual" in d:
        c = d["contextual"]
        entry["context"] = context(c)
        indices = d["position"]["evidence"]["index"]
        entry["pieces"] = [
            [*d["sequence"]["offsets"][i], p, a, b]
            for i, p, a, b in zip(
                indices,
                d["position"]["prediction"]["outlier"],
                c["standalone"]["readouts"]["forward"]["tags"],
                c["standalone"]["readouts"]["bidirectional"]["tags"],
                strict=True,
            )
        ]
    return entry


def races(rows, live, doc, host):
    samples = selected(rows, live)
    require(set(doc["cases"]) == set(samples), "race coverage")
    out = {}
    for k, s in samples.items():
        entry = doc["cases"][k]
        require((entry["group"], entry["source"]) == (s.group, s.source), "race group")
        runs = {}
        for mode, d in entry["runs"].items():
            if mode in MODES:
                validate(s.row, d, s.record, mode)
            else:
                validate_cache(s, mode, d)
            runs[mode] = dict(
                ns=d["ns"],
                result=stub(d["outcome"]),
                retry=d.get("retry"),
                before=d.get("before"),
                after=d.get("after"),
                **flatten(d["audit"], s.row),
            )
        extra = host["errors"]["interleavings"].get(k, {})
        out[k] = dict(
            message=s.row.message,
            source=s.source,
            group=s.group,
            runs=runs,
            expected=stub(s.record),
            late={
                m: dict(result=stub(d["result"]), **flatten(d["audit"]["audit"], s.row))
                for m, d in extra.items()
            },
        )
    return out


def payload():
    verify(offline=True)
    data = unpack(TRIAL, LIMIT)
    doc = unpack(REPORT, LIMIT)
    host = unpack(HOST, LIMIT)
    race = unpack(RACE)
    require(
        doc["plan"] == data["plan"] == sha(LOCK)
        and doc["live_hash"] == digest(data)
        and all(host[a]["source"] == sha(TRIAL) for a in LIVE)
        and race["source"] == sha(TRIAL)
        and doc["checks"] == gates(doc)
        and doc["passes"] == all(doc["checks"].values()),
        "binding",
    )
    parts, marks = material()
    all_rows = {r.key: r for rs in parts.values() for r in rs}
    live = data["live"]
    require(
        list(all_rows) == list(doc["cases"])
        and stats(all_rows.values(), doc["cases"]) == doc["all"]
        and matched(parts, doc["cases"]) == doc["matched"],
        "row mismatch",
    )
    rows = {}
    for name, part in parts.items():
        require(stats(part, doc["cases"]) == doc["groups"][name], "subgroup mismatch")
        for r in part:
            rows[r.key] = record(r, name, live, doc, host, marks.get(r.key))
    for a in LIVE:
        actual = host[a]["summary"]
        flows = [v for row in rows.values() for k, v in row["flows"][a].items() if k != "held"]
        require(
            actual["flows"] == len(flows)
            and actual["events"] == sum(len(f["steps"]) for f in flows)
            and actual["receipts"] == sum(len(f["receipts"]) for f in flows)
            and set(host[a]["errors"])
            == set(doc["main"]["errors"][a] + doc["external"]["errors"][a]),
            "receipt mismatch",
        )
    return dict(
        example=EXAMPLE,
        rows=rows,
        live=LIVE,
        arms=ARMS,
        services={
            s.order: dict(
                title=s.title,
                family=s.family,
                primary=s.primary,
                secondary=s.secondary,
                alias=s.alias,
            )
            for s in services()
        },
        races=races(all_rows, live, race, host),
        counts={a: host[a]["summary"] for a in LIVE},
        safeguards=host["safeguards"]["counts"],
        channels=host["channels"],
        faults={k: sum(len(v) for v in m.values()) for k, m in host["errors"].items()},
        failures={
            k: {m: stub(v["outcome"]) for m, v in cases.items()}
            for k, cases in host["errors"]["readouts"].items()
        },
        external_source=read(SOURCE)["notice"],
        n_sources=doc["sources"]["n"],
        hashes={p.name: sha(p) for p in (LOCK, TRIAL, REPORT, HOST, RACE, BINDING)},
        runs=data["runs"],
        interruptions=len(data["interruptions"]),
        **{
            k: doc[k]
            for k in (
                "checks",
                "passes",
                "all",
                "main",
                "external",
                "bootstrap",
                "matched",
                "latency",
                "families",
                "novelty",
                "frames",
                "reach",
                "reasons",
            )
        },
    )


def portable_gzip(data: bytes) -> bytes:
    """CPython 3.11/3.12 can propagate a platform-dependent gzip OS byte."""
    stream = gzip.compress(data, compresslevel=6, mtime=0)
    return stream[:9] + bytes([255]) + stream[10:]


def render(data):
    html = (VIEW / "sequence.html").read_text(encoding="utf8")
    payload = base64.b64encode(portable_gzip(safe_json(data).encode("utf8"))).decode("ascii")
    for k, value in (
        ("CSS", (VIEW / "sequence.css").read_text(encoding="utf8")),
        ("JS", (VIEW / "sequence.js").read_text(encoding="utf8")),
        ("DATA", payload),
    ):
        token = "{{" + k + "}}"
        require(html.count(token) == 1, "template slot " + k)
        html = html.replace(token, value)
    return html


def build(path):
    html = render(payload())
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        require(
            path.read_bytes() == html.encode("utf8"), "choose an unused output for a changed build"
        )
    else:
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(html)
    print(path.resolve(), path.stat().st_size, sha(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-o", "--output", type=Path, default=OUTPUT)
    build(p.parse_args().output)
