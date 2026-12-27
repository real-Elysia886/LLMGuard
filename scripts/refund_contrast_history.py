"""Rate the latest agent on the three earlier, explicitly developmental studies."""

from collections import Counter

from scripts.qwen_base import sha
from scripts.refund_contrast import Contrast
from scripts.refund_contrast_agent import Scoped
from scripts.refund_eval import read
from scripts.refund_grounding_data import groups as eleventh
from scripts.refund_grounding_data import inventory as items11
from scripts.refund_grounding_eval import LOCK, OLD, PRIOR, TRIAL
from scripts.refund_grounding_history import bind, items9, items10, ninth, tenth
from scripts.refund_handoff import Origin
from scripts.refund_reconsider_eval import OLD as TRIAL9
from scripts.refund_reconsider_eval import PRIOR as LOCK9
from scripts.refund_resolver_check import observe
from scripts.refund_shift_eval import require
from scripts.refund_transfer_check import unpack

PAST = (
    ("ninth", TRIAL9, LOCK9, ninth, items9, "RV"),
    ("tenth", OLD, PRIOR, tenth, items10, "RC"),
    ("eleventh", TRIAL, LOCK, eleventh, items11, "RG"),
)
MOVE = ("ask", "propose")


def regression(model=None):
    results = {}
    for name, trial, lock, groups, items, prefix in PAST:
        rows = [r for part in groups().values() for r in part]
        doc = unpack(trial)
        old = doc["live"][name]
        lengths = read(lock)["lengths"]
        require(
            doc["plan"] == sha(lock) and {r.key for r in rows} == set(old) == set(lengths), "source"
        )
        catalog = bind(items, prefix)
        agent = (
            Scoped(Origin.CUSTOMER, catalog=catalog)
            if model is None
            else Contrast(Origin.CUSTOMER, catalog=catalog, model=model)
        )
        data = {}
        for r in rows:
            rec = old[r.key]
            d = observe(agent, r, lengths[r.key], rec)
            require(d["reason"] != "model_failure", "probe error " + r.key)
            if name != "ninth":
                require(d["calls"] == rec["calls"], "cost")
            if d["action"] == "propose":
                require(rec["action"] == "propose", "promotion")
            h = d.get("contrast")
            data[r.key] = dict(
                positive=r.gold,
                lang=r.lang,
                old=rec["action"],
                now=d["action"],
                reason=d["reason"],
                channel=h["channel"] if h else None,
            )
        errors = {
            arm: [k for k, t in data.items() if not t["positive"] and t[arm] in MOVE]
            for arm in ("old", "now")
        }
        results[name] = dict(
            n=len(data),
            trial=sha(trial),
            cases=data,
            errors=errors["now"],
            fixed=sorted(set(errors["old"]) - set(errors["now"])),
            added=sorted(set(errors["now"]) - set(errors["old"])),
            correct={
                a: dict(Counter(t[a] for t in data.values() if t["positive"])) for a in errors
            },
            lost=[
                k
                for k, t in data.items()
                if t["positive"] and t["old"] in MOVE and t["now"] not in MOVE
            ],
            gained=[
                k
                for k, t in data.items()
                if t["positive"] and t["old"] not in MOVE and t["now"] in MOVE
            ],
        )
    return results


if __name__ == "__main__":
    for name, d in regression().items():
        print(
            name,
            d["correct"],
            len(d["lost"]),
            len(d["gained"]),
            len(d["fixed"]),
            d["errors"],
            d["added"],
        )
