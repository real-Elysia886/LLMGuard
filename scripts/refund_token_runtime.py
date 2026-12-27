"""Research-only local Q8 reader. One complete sequence, all positions, no generation."""

from __future__ import annotations

import base64
import math
import os
import secrets
import socket
import struct
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from llmguard.serde import parse
from scripts.qwen_base import FILES, sha
from scripts.refund_deploy import FROZEN
from scripts.refund_eval import read
from scripts.refund_gguf import MODEL, check_memory, limit_threads
from scripts.refund_intent_data import digest
from scripts.refund_q8 import DIM
from scripts.refund_shift_eval import require
from scripts.refund_shift_fit import PACK
from scripts.refund_span import valid

HALF = struct.Struct("<1024e")
MAX_BYTES = 4 * 1024 * 1024


def span_ids(offsets, start, end):
    """Offsets are in Python characters. Byte pieces can share the same character."""
    require(type(start) is int and type(end) is int and 0 <= start < end, "empty span")
    hit = tuple(i for i, (a, b) in enumerate(offsets) if a < end and b > start)
    require(hit and offsets[hit[0]][0] <= start and offsets[hit[-1]][1] >= end, "uncovered span")
    return hit


def checked_offsets(text, ids, offsets):
    require(valid(ids) and len(offsets) == len(ids) and offsets[-1] == (0, 0), "sequence mismatch")
    last = 0
    for a, b in offsets[:-1]:
        require(
            type(a) is int
            and type(b) is int
            and 0 <= a < b <= len(text)
            and (a == last or (a == last - 1 and b >= last)),
            "noncontiguous offsets",
        )
        last = b
    require(last == len(text), "truncated text")
    return tuple(offsets)


def unit(row):
    require(
        type(row) is list
        and len(row) == DIM
        and all(type(x) in (float, int) and math.isfinite(x) for x in row),
        "invalid token vector",
    )
    norm = math.hypot(*row)
    require(1e-9 < norm < 1e6, "empty token vector")
    return tuple(x / norm for x in row)


def response(obj, count):
    require(
        type(obj) is list
        and len(obj) == 1
        and type(obj[0]) is dict
        and set(obj[0]) == {"index", "embedding"}
        and type(obj[0]["index"]) is int
        and obj[0]["index"] == 0,
        "unexpected result",
    )
    vectors = obj[0]["embedding"]
    require(type(vectors) is list and len(vectors) == count, "incomplete sequence")
    return tuple(unit(v) for v in vectors)


def pack(values, fmt=PACK):
    return base64.b64encode(fmt.pack(*values)).decode("ascii")


def decode(value, fmt=PACK):
    require(type(value) is str, "encoded position required")
    data = base64.b64decode(value, validate=True)
    require(len(data) == fmt.size, "vector size")
    row = fmt.unpack(data)
    require(abs(math.hypot(*row) - 1) < (0.001 if fmt == HALF else 0.0001), "invalid norm")
    return row


@dataclass(frozen=True)
class Encoding:
    """Independent, immutable tokenizer result captured before calling the reader."""

    text: str
    ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]

    @classmethod
    def capture(cls, text, ids, offsets):
        spans = checked_offsets(text, ids, [tuple(pair) for pair in offsets])
        return cls(text, tuple(ids), spans)


@dataclass(frozen=True)
class Read:
    """The final L2 vector is float32. Evidence positions are rounded to float16 before scoring."""

    text: str
    ids: tuple
    offsets: tuple
    body: tuple
    last: tuple
    encoding: Encoding | None = None
    seal: str = ""

    @classmethod
    def capture(cls, encoding, vectors):
        """Freeze the normalized reader output once, before any Agent callbacks."""
        require(type(encoding) is Encoding and len(vectors) == len(encoding.ids), "bad capture")
        body = tuple(pack(v, HALF) for v in vectors[:-1])
        last = PACK.unpack(PACK.pack(*vectors[-1]))
        seal = digest([encoding.text, encoding.ids, encoding.offsets, body, last])
        return cls(encoding.text, encoding.ids, encoding.offsets, body, last, encoding, seal)

    def verify(self):
        require(
            type(self.encoding) is Encoding
            and self.encoding == Encoding(self.text, self.ids, self.offsets)
            and type(self.body) is tuple
            and len(self.body) == len(self.ids) - 1
            and type(self.last) is tuple
            and self.seal == digest([self.text, self.ids, self.offsets, self.body, self.last]),
            "detached positional response",
        )

    def evidence(self, start, end):
        self.verify()
        positions = span_ids(self.offsets, start, end)
        return dict(
            offsets=self.offsets,
            ids=self.ids,
            span=(start, end),
            hidden=[self.body[i] for i in positions],
            index=positions,
            binding=digest([self.text, self.ids, self.offsets, start, end, self.last]),
        )


class TokenReader:
    def __init__(self, tok, http, url, stats):
        self.tok = tok
        self.http = http
        self.url = url
        self.stats = stats
        self.pending = None

    def tokens(self, text):
        self.pending = None
        require(type(text) is str and 0 < len(text) <= 360, "invalid input")
        enc = self.tok.encode(text)
        if len(enc.ids) > 128:
            return []
        ids = enc.ids
        self.pending = Encoding.capture(text, ids, enc.offsets)
        return ids

    def embed(self, ids):
        import psutil

        pending = self.pending
        self.pending = None
        require(pending and valid(ids) and pending.ids == tuple(ids), "detached request")
        self.stats["minimum_available_mib"] = min(
            check_memory(), self.stats["minimum_available_mib"]
        )
        with self.http.post(
            self.url,
            json={"content": ids, "embd_normalize": -1},
            timeout=(3, 30),
            allow_redirects=False,
            stream=True,
        ) as res:
            require(
                res.status_code == 200
                and res.headers.get("Content-Encoding", "identity") == "identity",
                "failed request",
            )
            raw = res.raw.read(MAX_BYTES + 1)
            require(0 < len(raw) <= MAX_BYTES, "response size")
            vectors = response(parse(raw.decode("utf8")), len(ids))
        for name, procs in (
            ("client", [psutil.Process()]),
            ("server", psutil.Process().children()),
        ):
            for process in procs:
                info = process.memory_info()
                field = name + "_peak_mib"
                self.stats[field] = max(
                    self.stats.get(field, 0), getattr(info, "peak_wset", info.rss) // 1024**2
                )
        return Read.capture(pending, vectors)


@contextmanager
def encoder(cpu, base, server):
    """Own a private loopback server. Keep the production provider and runtime unchanged."""
    start = time.perf_counter()
    limit_threads()
    from tokenizers import Tokenizer

    frozen = read(FROZEN)
    info = frozen["runtime"]
    tok = base / "tokenizer.json"
    require(
        sha(server) == info["server"]
        and version("tokenizers") == info["tokenizers"]
        and sha(cpu / MODEL) == frozen["build"]["gguf"]
        and sha(tok) == FILES[tok.name][1],
        "unverified local files",
    )
    tokenizer = Tokenizer.from_file(str(tok))
    require(tokenizer.truncation is None and tokenizer.padding is None, "padding or truncation")
    stats = dict(
        threads=2,
        batch_threads=2,
        pooling="none",
        server=sha(server),
        minimum_available_mib=check_memory(),
        tokenizers=version("tokenizers"),
        psutil=version("psutil"),
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    key = secrets.token_urlsafe(32)
    with TemporaryDirectory() as tmp, requests.Session() as http:
        http.trust_env = False
        http.headers["Accept-Encoding"] = "identity"
        keyfile = Path(tmp) / "key.txt"
        keyfile.write_text(key + "\n", encoding="ascii")
        cmd = [
            str(server.resolve()),
            "-m",
            str((cpu / MODEL).resolve()),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--offline",
            "--no-webui",
            "--no-agent",
            "--no-slots",
            "--parallel",
            "1",
            "-c",
            "2048",
            "-t",
            "2",
            "-tb",
            "2",
            "-ngl",
            "0",
            "--seed",
            "42",
            "--api-key-file",
            str(keyfile),
            "--alias",
            "local",
            "--embeddings",
            "--pooling",
            "none",
            "--embd-normalize",
            "-1",
        ]
        with (Path(tmp) / "server.log").open("xb") as log:
            process = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env={k: v for k, v in os.environ.items() if not k.upper().startswith("LLAMA_ARG_")},
            )
            try:
                for _ in range(180):
                    require(process.poll() is None, "inference process exited")
                    try:
                        with http.get(
                            origin + "/health", timeout=1, allow_redirects=False
                        ) as health:
                            if health.status_code == 200:
                                break
                    except requests.RequestException:
                        pass
                    time.sleep(0.5)
                else:
                    raise TimeoutError("local token reader unavailable")
                http.headers["Authorization"] = "Bearer " + key
                stats["ready_ms"] = round((time.perf_counter() - start) * 1000, 3)
                yield TokenReader(tokenizer, http, origin + "/embedding", stats)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
