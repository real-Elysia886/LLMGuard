"""Re-evaluate previous studies. These are explicitly development observations."""

from scripts.qwen_base import sha
from scripts.refund_eval import read
from scripts.refund_grounding import Grounded
from scripts.refund_grounding_rules import Catalog
from scripts.refund_handoff import Origin
from scripts.refund_reconsider_data import groups as tenth
from scripts.refund_reconsider_data import inventory as items10
from scripts.refund_reconsider_eval import LOCK, OLD, PRIOR, TRIAL
from scripts.refund_resolver_check import observe
from scripts.refund_resolver_eval import groups as ninth
from scripts.refund_resolver_eval import inventory as items9
from scripts.refund_shift_eval import require
from scripts.refund_transfer_check import unpack


def bind(inventory, prefix):
    # The ninth study contains a title ("lithograph transfer") indistinguishable
    # from a transfer instruction. Leave any such order uncatalogued.
    lines = []
    for i, lang, t, *_ in inventory():
        line = (f"{prefix}{lang[0].upper()}{i:03}", t)
        try:
            Catalog((line,))
        except ValueError:
            continue
        lines.append(line)
    return Catalog(tuple(lines))


def regression():
    results = {}
    for name, trial, lock, groups, items, prefix in (
        ("ninth", OLD, PRIOR, ninth, items9, "RV"),
        ("tenth", TRIAL, LOCK, tenth, items10, "RC"),
    ):
        rows = [r for part in groups().values() for r in part]
        doc = unpack(trial)
        records = doc["live"][name]
        ns = read(lock)["lengths"]
        require(
            doc["plan"] == sha(lock) and {r.key for r in rows} == set(ns) == set(records),
            "prior study",
        )
        agent = Grounded(Origin.CUSTOMER, catalog=bind(items, prefix))
        groups_of = {r.key: k for k, part in groups().items() for r in part}
        details = {}
        for r in rows:
            old = records[r.key]
            now = observe(agent, r, ns[r.key], old)
            require(now["reason"] != "model_failure", "cannot score " + r.key)
            if now["action"] == "propose":
                require(old["action"] == "propose", "promotion")
            if name == "tenth":
                require(old["calls"] == now["calls"], "changed inference")
            details[r.key] = dict(
                positive=r.gold,
                group=groups_of[r.key],
                lang=r.lang,
                initial=old["action"],
                final=now["action"],
                reason=now["reason"],
            )
        z = list(details.values())
        before = {
            k
            for k, d in details.items()
            if not d["positive"] and d["initial"] in ("ask", "propose")
        }
        after = {
            k for k, d in details.items() if not d["positive"] and d["final"] in ("ask", "propose")
        }
        results[name] = dict(
            source=sha(trial),
            omitted_titles=sorted(
                set(r.order for r in rows if r.order.startswith(prefix))
                - set(dict(bind(items, prefix).lines))
            ),
            n=len(rows),
            cases=details,
            correct={
                a: sum(x["positive"] and x["final"] == a for x in z) for a in ("ask", "propose")
            },
            errors=sorted(after),
            fixed=sorted(before - after),
            added=sorted(after - before),
            lost=[
                k
                for k, d in details.items()
                if d["positive"]
                and d["initial"] in ("ask", "propose")
                and d["initial"] != d["final"]
            ],
        )
    return results


if __name__ == "__main__":
    for name, entry in regression().items():
        print(
            name,
            {k: v for k, v in entry.items() if k not in ("cases", "fixed", "lost")},
            len(entry["fixed"]),
            len(entry["lost"]),
        )
