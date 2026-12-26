"""Exercise both routing policies, counting only actual on-demand Q8 calls."""

from __future__ import annotations

import time

from scripts.qwen_base import sha
from scripts.refund_deploy import MODES, groups, summarize, validate
from scripts.refund_eval import read, write
from scripts.refund_gguf import check_memory
from scripts.refund_policy import preview
from scripts.refund_q8 import predict, runtime


def evaluate(cpu, base, server, path, output, raw_dir=None):
    raw = (raw_dir or cpu) / ("raw-" + output.name)
    if output.exists() or raw.exists():
        raise FileExistsError("choose a new report path")
    lock = read(path)
    validate(lock)
    fit = cpu / "fit.json"
    if sha(fit) != lock["fit"] or sha(server) != lock["runtime"]["server"]:
        raise ValueError("locked fit or server changed")
    head = read(fit)["head"]
    live = {mode: {} for mode in MODES}
    data = groups()
    with runtime(cpu, base, server, lock["build"]["gguf"]) as encoder:
        if encoder.stats["tokenizers"] != lock["runtime"]["tokenizers"]:
            raise ValueError("changed tokenizer version")
        # Cold probe and parity check only on the original calibration set.
        from scripts.refund_data import rows

        probe = next(r for r in rows("dev") if r.key in lock["calibration"])
        started = time.perf_counter_ns()
        probe_score, _ = encoder.predict(probe.text, head)
        encoder.stats["first_ms"] = round((time.perf_counter_ns() - started) / 1e6, 4)
        if abs(probe_score - lock["calibration"][probe.key]["lora"]) > 1e-5:
            raise ValueError("calibration probe mismatch")

        def infer(ids):
            return predict(encoder.embed(ids), head)

        for split, batch in data.items():
            # Alternate the order to avoid systematically measuring one mode first.
            for i, r in enumerate(batch):
                check_memory()
                for mode in MODES if i % 2 == 0 else MODES[::-1]:
                    start = time.perf_counter_ns()
                    result = preview(
                        r.message, lock, encoder.tokens, infer, cautious=mode == "cautious"
                    )
                    ms = round((time.perf_counter_ns() - start) / 1e6, 4)
                    live[mode][r.key] = dict(result, ms=ms)
            print("Finished", split, flush=True)
        stats = encoder.stats
    record = dict(lock=sha(path), runtime=stats, live=live)
    write(raw, record)
    record["summary"] = summarize(lock, live)
    write(output, record)
