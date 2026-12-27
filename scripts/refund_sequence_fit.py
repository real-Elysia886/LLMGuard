"""Train two independent CPU sequence classifiers. No earlier evaluation examples are used."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from pathlib import Path

from scripts import refund_sequence_source as dataset
from scripts import refund_token_edits as extra
from scripts.qwen_base import sha
from scripts.refund_components_book import Book, Listing
from scripts.refund_contrast_lexicon import lookup
from scripts.refund_eval import read
from scripts.refund_gguf import check_memory, limit_threads
from scripts.refund_intent_data import digest
from scripts.refund_sequence_model import (
    CHANNELS,
    INPUT_SCALE,
    LOCAL,
    MODES,
    PROJECTION,
    ROLE,
    SCHEMA,
    WIDTH,
    Context,
    Network,
    signals,
    vote,
)
from scripts.refund_shift_eval import require
from scripts.refund_token_collect import FOLDER as PRIOR
from scripts.refund_token_collect import SOURCES, manifest, material, validate
from scripts.refund_token_fit import mark, source
from scripts.refund_token_scope import crossing, region
from scripts.refund_transfer_check import unpack
from scripts.refund_transfer_data import save

MODEL = dataset.FOLDER / "model.json"
SEED = 160811
EPOCHS = 12
BATCH = 96
MARGIN = 0.5
MAXIMA = (-4.0, -3.0, -2.0, -1.0, 0.0)


def binding():
    return dict(previous=source(), new=sha(dataset.SOURCE), bank=sha(dataset.PAIRS))


def groups():
    for k in SOURCES:
        yield k, *material(k), None, PRIOR / (k + ".json.gz")
    yield "edits", list(extra.edits()), None, Path(extra.__file__), PRIOR / "edits.json.gz"
    yield "paired", dataset.checked(), None, Path(dataset.__file__), dataset.SOURCE


def corpus(split):
    table = lookup()
    for k, items, old, module, path in groups():
        doc = unpack(path, 160 * 1024**2)
        require(
            doc["meta"] == manifest(k, items, old, module)
            and list(doc["records"]) == [x.row.key for x in items],
            "wrong sequence corpus",
        )
        for ex in items:
            if ex.split != split:
                continue
            r = ex.row
            rec = doc["records"][r.key]
            _, h = validate(rec, r.text, ex.span)
            ev = rec["evidence"]
            a, b = ex.span
            offsets = [ev["offsets"][i] for i in ev["index"]]
            local, roles = signals(r.text[a:b], offsets, a, table)
            labels = mark(ex, ev)
            hold = None
            if split == "dev":
                snap = Book([Listing(r.order, ex.title, 1, (ex.subject,))]).get(r.order, ex.title)
                scope = region(r.message, ex.title, snap, table)
                hold = scope["hold"]
                if not hold:
                    require((scope["start"], scope["end"]) == (a, b), "boundaries")
                    if crossing(r.text, ev["offsets"], ev["index"], a, b):
                        hold = "token_boundary"
            yield ex, h, local, roles, labels, hold
        del doc


def arrays(split):
    import numpy as np
    import torch

    rows = []
    cases = []
    for ex, h, local, roles, labels, _ in corpus(split):
        x = torch.from_numpy(np.asarray(h, dtype="f"))
        rows.append(
            (
                x,
                torch.tensor(local),
                torch.tensor(roles),
                torch.tensor(labels, dtype=torch.float32),
                ex.row.gold,
            )
        )
        cases.append(ex.row.key)
    require(
        len(rows) == len(set(cases)) == {"train": 6096, "dev": 3048}[split], "incomplete inputs"
    )
    return rows


def module(mode):
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

    class Tagger(nn.Module):
        def __init__(self):
            super().__init__()
            both = mode == "bidirectional"
            width = WIDTH * (1 + int(both))
            self.project = nn.Linear(1024, PROJECTION)
            self.gru = nn.GRU(PROJECTION + ROLE, WIDTH, bidirectional=both, batch_first=True)
            self.dropout = nn.Dropout(0.25)
            self.state = nn.Linear(width * 2 + LOCAL, 1)
            self.tag = nn.Linear(width, 1)

        def forward(self, x, lengths, roles, local):
            z = torch.tanh(self.project(self.dropout(x) * INPUT_SCALE))
            z = torch.cat([z, roles], dim=-1)
            seq = pack_padded_sequence(z, lengths, batch_first=True, enforce_sorted=False)
            res, _ = self.gru(seq)
            y, _ = pad_packed_sequence(res, batch_first=True)
            ok = torch.arange(y.shape[1])[None, :] < lengths[:, None]
            mean = y.sum(dim=1) / lengths[:, None]
            high = y.masked_fill(~ok[:, :, None], -1e4).amax(dim=1)
            pooled = torch.cat([mean, high, local], dim=-1)
            return self.state(self.dropout(pooled))[:, 0], self.tag(y)[:, :, 0]

    return Tagger()


def batch(rows, order):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    h, z, r, t, y = zip(*(rows[i] for i in order), strict=True)
    lengths = torch.tensor([len(v) for v in h])
    return (
        (
            pad_sequence(h, batch_first=True),
            lengths,
            pad_sequence(r, batch_first=True),
            torch.stack(z),
        ),
        pad_sequence(t, batch_first=True),
        torch.tensor(y, dtype=torch.float32),
    )


def train(rows, mode):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits as loss

    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    net = module(mode)
    optim = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.025)
    positives = sum(row[-1] for row in rows)
    weights = torch.tensor((len(rows) - positives) / positives)
    tags = Counter(int(t) for row in rows for t in row[3])
    balance = torch.tensor(tags[-1] / tags[1])
    history = []
    for epoch in range(EPOCHS):
        check_memory(800)
        order = torch.randperm(len(rows), generator=rng).tolist()
        total = 0.0
        for i in range(0, len(rows), BATCH):
            args, labels, y = batch(rows, order[i : i + BATCH])
            optim.zero_grad(set_to_none=True)
            state, pred = net(*args)
            present = labels != 0
            objective = loss(state, y, pos_weight=weights) + 0.6 * loss(
                pred[present], (labels[present] > 0).float(), pos_weight=balance
            )
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            total += objective.item() * len(y)
        history.append(round(total / len(rows), 7))
        print(mode, epoch + 1, history[-1], flush=True)
    params = net.state_dict()
    encoded = {
        k: base64.b64encode(v.detach().numpy().astype("<f4").tobytes()).decode()
        for k, v in params.items()
    }
    meta = dict(
        parameters=sum(v.numel() for v in params.values()),
        history=history,
        related=tags[-1],
        unrelated=tags[1],
        positive=positives,
    )
    return encoded, meta


def native(models):
    import numpy as np
    import torch

    rows = arrays("dev")
    results = {}
    for mode, weights in models.items():
        net = module(mode)
        decoded = {
            k: torch.from_numpy(
                np.frombuffer(base64.b64decode(weights[k]), dtype="<f4").copy()
            ).view_as(w)
            for k, w in net.state_dict().items()
        }
        net.load_state_dict(decoded, strict=True)
        net.eval()
        values: list[tuple[float, list[float]]] = []
        with torch.inference_mode():
            for i in range(0, len(rows), BATCH):
                args, _, _ = batch(rows, range(i, min(i + BATCH, len(rows))))
                z, tags = net(*args)
                values.extend(
                    (s.item(), t[:n].tolist()) for s, t, n in zip(z, tags, args[1], strict=True)
                )
        results[mode] = values
    return results


def fit():
    limit_threads()
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train_set = arrays("train")
    models, stats = {}, {}
    for mode in MODES:
        models[mode], stats[mode] = train(train_set, mode)
    del train_set
    return models, dict(
        torch=torch.__version__, batch=BATCH, seed=SEED, epochs=EPOCHS, models=stats
    )


def score(models, reference=None):
    networks = {name: Network(name, w) for name, w in models.items()}
    dev = {}
    worst = 0
    for i, (ex, h, x, roles, labels, hold) in enumerate(corpus("dev")):
        r = ex.row
        results = {}
        for name, net in networks.items():
            value, tags = net.scores(h, x, roles)
            if reference:
                s, t = reference[name][i]
                worst = max(
                    worst, abs(value - s), max(abs(a - b) for a, b in zip(tags, t, strict=True))
                )
            results[name] = dict(score=value, tags=tags)
        require(r.key not in dev, "repeated row")
        dev[r.key] = dict(
            gold=r.gold,
            lang=r.lang,
            service=ex.title,
            kind=r.kind,
            hold=hold,
            labels=labels,
            predictions=results,
        )
    require(len(dev) == 3048 and sum(d["gold"] for d in dev.values()) == 624, "missing development")
    if reference:
        require(worst <= 0.0001, "native/export disagreement")
        print("max export difference", worst, flush=True)
    return dev


def selection(rows, name):
    def point(maximum):
        allowed = [
            (k, d)
            for k, d in rows
            if not d["hold"] and max(d["predictions"][name]["tags"]) < maximum
        ]
        negatives = [(k, d["predictions"][name]["score"]) for k, d in allowed if not d["gold"]]
        worst = max((s for _, s in negatives), default=0.0)
        cut = round(max(0.0, worst) + MARGIN, 6)
        limits = dict(cut=cut, maximum=maximum)
        passed = [
            k
            for k, d in rows
            if not d["hold"]
            and not vote(
                d["predictions"][name]["score"], max(d["predictions"][name]["tags"]), limits
            )
        ]
        keys = set(passed)
        kept = [d for k, d in rows if k in keys]
        return dict(
            **limits,
            correct=sum(d["gold"] for d in kept),
            errors=sum(not d["gold"] for d in kept),
            services=len({d["service"] for d in kept if d["gold"]}),
            remaining_negatives=len(negatives),
            limits=[k for k, s in negatives if s == worst],
        )

    options = [point(x) for x in MAXIMA]
    return min(options, key=lambda p: (p["errors"], -p["correct"], -p["services"], p["maximum"]))


def build(models, training, reference=None):
    dev = score(models, reference)
    cuts = {
        m: {
            lang: selection([(k, d) for k, d in dev.items() if d["lang"] == lang], m)
            for lang in CHANNELS
        }
        for m in MODES
    }
    return dict(
        schema=SCHEMA,
        source=binding(),
        models=models,
        training=training,
        development=dev,
        cuts=cuts,
        selected="bidirectional",
    )


def check(path=MODEL, *, train_new=False):
    if train_new:
        require(not path.exists(), "new output required")
        models, training = fit()
        doc = build(models, training, native(models))
        Context(doc)
        save(path, doc)
    else:
        doc = read(path)
        Context(doc)
        require(digest(doc) == digest(build(doc["models"], doc["training"])), "development changed")
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--path", type=Path, default=MODEL)
    a = p.parse_args()
    doc = check(a.path, train_new=a.fit)
    print(doc["training"], doc["cuts"], sha(a.path))
