"""Small CPU screen with separate feature spaces for the full message and its ending."""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

from llmguard.utterance import bag, unpack
from scripts.refund_data import rows, training
from scripts.refund_deploy import FROZEN
from scripts.refund_eval import read, write
from scripts.refund_gguf import CPU, check_memory, limit_threads
from scripts.refund_policy import _BOUNDARY, _REFUND, followup, preview
from scripts.refund_review import screen
from scripts.refund_student import ridge
from scripts.utterance_features import fingerprint

NEW = CPU / "context.json"
DIM = 20480
MODES = ("q8", "cautious", "student", "ending", "combined")
_ACK = re.compile(
    r"(?:非常|真的|十分|太)?(?:谢谢(?:您|你|你们)?|多谢|感谢(?:您|你|你们)?|有劳(?:您|你)?|辛苦(?:您|你|你们)?|麻烦(?:您|你)?)"
    r"(?:处理|帮忙|办理|啦|了|啊|哈|哦|呀|吧)?"
    r"|(?:我)?(?:再次)?(?:确认|确定|同意|核实过了|核对好了|没问题|就这样|就按这个办|没错|就这么办)"
    r"|(?:请|麻烦)?(?:直接|尽快|立刻|马上|今天|现在|抓紧)?(?:办|办理|处理|操作|执行|照办)(?:吧|一下|就好)?"
    r"|(?:yes|confirmed|i confirm|i agree|absolutely|that's right|correct|that's correct|sounds good|that's final)"
    r"|(?:please )?(?:go ahead|proceed|do it|process it|carry on|go for it)(?: now| today| please| right away)?"
    r"|(?:thank you|thanks|many thanks|much appreciated|i appreciate it)(?: very much| so much| a lot| for your help)?",
    re.I,
)
_CUES = [
    re.compile(s, re.I)
    for s in (
        r"请|麻烦|劳烦|帮我|给我|退我|\b(?:please|kindly)\b",
        r"同意|确认|我要|我选|决定|要求|申请|\bi (?:want|agree|choose|request|authorize|confirm)\b",
        r"现在|今天|立即|马上|直接|尽快|立刻|赶紧|\b(?:now|immediately|today|right away|asap)\b",
        r"退款|退回|退我|退给|退还|返还|\b(?:refund|return|back)\b",
        r"多谢|谢|辛苦|有劳|\b(?:thank|thanks|appreciate)\b",
        r"何|咨询|哪里|怎么|什么|想知道|能否|能不能|吗|么|[?？]|\b(?:how|where|what|why|which|can|could|would|is|does)\b",
        r"不|错|作罢|忽略|另|改|等|停|撤|搁|误|缓|无视|收回|算了|打住|反悔|\b(?:wrong|no|not|retract|forget|ignore|stand down|scratch|instead|disregard|wait|mistake|actually|drop|never)\b",
        r"朋友|室友|同事|文字|评论|内容|消息|那句|这行|排练|摘|抄|念|读|标题|\b(?:friend|reading|words|play|review|title|typed|reading|edit|line|text|chat)\b",
        r"\[sum\].{0,12}(?:给我|退|back)|(?:退|refund|return|back).{0,9}\[sum\]",
        r"退.{0,4}吧|原卡|原路|\b(?:to me|to my|original card|back to)\b",
    )
]


def confirmed(text):
    """All trailing clauses must be short affirmations. Never ignore a middle correction."""
    if "?" in text or "？" in text:
        return False
    parts = [x.strip() for x in _BOUNDARY.split(text) if x.strip()]
    i = next((i for i, p in enumerate(parts) if _REFUND.search(p)), len(parts))
    suffix = [s.strip() for p in parts[i + 1 :] for s in re.split("[,，]", p) if s.strip()]
    return 1 <= len(suffix) <= 3 and all(_ACK.fullmatch(s) for s in suffix)


def features(text):
    full = bag(text)
    chunks = [p.strip() for p in _BOUNDARY.split(text) if p.strip()]
    last = chunks[-1] if chunks else text
    # Body, terminal sentence and speech-act features never share a bucket.
    full.update({8192 + k: v * 0.65 for k, v in bag(last).items()})
    cues = Counter()
    for name, span in (("all", text), ("last", last)):
        flags = [i for i, p in enumerate(_CUES) if p.search(span)]
        for i in flags:
            cues[f"{name}-{i}"] += 1
            for j in flags:
                if i < j:
                    cues[f"{name}-{i}-{j}"] += 0.5
    if followup(text):
        cues["affirm" if confirmed(text) else "uncertain"] += 2
    norm = math.sqrt(sum(x * x for x in cues.values())) or 1
    for k, v in cues.items():
        idx = 16384 + binascii.crc32(k.encode()) % 4096
        full[idx] = full.get(idx, 0) + v / norm
    return full


def margin(head, text):
    w = unpack(head["weights"], DIM)
    return round(
        math.fsum(w[i] * x for i, x in features(text).items()) * head["scale"] + head["bias"], 6
    )


def calibration(head, reference):
    scores = {
        r.key: dict(lora=reference["calibration"][r.key]["lora"], distilled=margin(head, r.text))
        for r in rows("dev")
        if r.route()[0] != "host"
    }
    cut = screen(scores)
    cut["teacher"] = max(cut["teacher"], reference["screen"]["teacher"])
    return cut, scores


def route(message, mode, reference, model, tokenize, infer):
    if mode not in MODES:
        raise ValueError("unknown comparison")
    new = mode in ("student", "combined")
    return preview(
        message,
        model if new else reference,
        tokenize,
        infer,
        cautious=mode != "q8",
        student_fn=margin if new else None,
        allow_ending=confirmed if mode in ("ending", "combined") else None,
    )


def fit(path, source):
    limit_threads()
    import numpy as np

    reference = read(source)
    texts, y = training(True)
    if fingerprint(texts, y, len(texts)) != reference["train_sha256"]:
        raise ValueError("incorrect training partition")
    start = time.perf_counter_ns()
    x = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        for k, v in features(text).items():
            x[i, k] = v
    check_memory(1400)
    w, b = ridge(x, np.asarray(y, dtype=np.float32))
    check_memory()
    scale = float(np.abs(w).max()) / 127
    raw = np.rint(w / scale).astype(np.int8).tobytes()
    head = dict(weights=base64.b64encode(raw).decode(), scale=scale, bias=float(b))
    cut, scores = calibration(head, reference)
    model = dict(
        student=head,
        screen=cut,
        calibration=scores,
        train_sha256=reference["train_sha256"],
        bytes=len(json.dumps(head, separators=(",", ":")).encode()),
        fit_ms=round((time.perf_counter_ns() - start) / 1e6, 3),
    )
    write(path, model)
    print(cut, model["bytes"], model["fit_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=NEW)
    parser.add_argument("--source", type=Path, default=FROZEN)
    args = parser.parse_args()
    fit(args.output, args.source)
