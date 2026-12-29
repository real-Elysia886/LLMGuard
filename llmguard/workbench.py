"""Single-operator loopback workbench for synthetic, isolated SQLite runs."""

from __future__ import annotations

import re
import secrets
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Lock
from typing import Any

from llmguard.agent import execute, validate_request
from llmguard.audit import reconcile_snapshot
from llmguard.focus import fragment
from llmguard.guard import Order, Proposal, Ticket
from llmguard.ledger import QUESTIONS
from llmguard.live import handle_request
from llmguard.probe import ENCODERS, LIVE_PLANNERS, OFFLINE_HEADS, get_readout
from llmguard.providers import LLMProvider, SingleCall
from llmguard.serde import dump, parse
from llmguard.session import Ledger

_ASSETS = {
    "/": ("workbench.html", "text/html"),
    "/style.css": ("lab.css", "text/css"),
    "/live.css": ("workbench.css", "text/css"),
    "/live.js": ("workbench.js", "text/javascript"),
}
_RUN = re.compile("[0-9a-f]{24}")
_OTHER = 1200


class Workbench:
    """Use a fresh file per trial, and reopen it on each step, including resume."""

    ledger_class: type[Ledger] = Ledger
    intake = staticmethod(handle_request)
    source_check = False
    timed_forms = False

    def __init__(
        self, directory: Path, provider: LLMProvider | None = None, *, planner: str = "focus"
    ):
        if (
            planner not in LIVE_PLANNERS
            or ("intent-" + planner in ENCODERS and provider is None)
            or ("intent-" + planner in OFFLINE_HEADS and provider is not None)
        ):
            raise ValueError("invalid planner and provider combination")
        self.planner = planner
        directory.mkdir(exist_ok=True, parents=True)
        self.directory = directory.resolve()
        self.provider = provider
        self.lock = Lock()

    def run(self, message: Any) -> dict[str, Any]:
        if type(message) is not dict or type(message.get("action")) is not str:
            raise ValueError("invalid command")
        op = message["action"]
        tid = message.get("ticket", "MAIN")
        if type(tid) is not str or tid not in ("MAIN", "REPLY", "REPLY2"):
            raise ValueError("unknown ticket")
        if op in ("start", "begin"):
            fields = {"action", "order", "paid", "authorized"}
            if op == "start":
                fields.add("request")
            if op == "start" and "message_id" in message:
                fields.add("message_id")
            if message.keys() != fields:
                raise ValueError("unknown fields")
            order = Order(message["order"], message["paid"])
            ticket = Ticket("MAIN", order.order_id, message["authorized"])
            if op == "start":
                validate_request(message["request"])
            key = secrets.token_hex(12)
        else:
            key = message.get("run", "")
            fields = {"action", "run"}
            if "ticket" in message:
                fields.add("ticket")
            if op == "reissue":
                fields.update(("revision", "authorized"))
            if op in ("approve", "decline"):
                fields.add("revision")
            elif op in ("followup", "plan"):
                fields.add("request")
                if "message_id" in message:
                    fields.add("message_id")
            if message.keys() != fields or type(key) is not str or not _RUN.fullmatch(key):
                raise ValueError("invalid run")
            if op == "plan":
                validate_request(message["request"])
        path = self.directory / (key + ".db")
        # Return the identifier before sending text so the browser can withdraw
        # the grant even while the provider has an outstanding request.
        with self.lock:
            if op in ("begin", "start"):
                path.touch(exist_ok=False)
                with self.ledger_class(path) as db:
                    db.register(ticket, order, require_review=True)
                    if op == "begin":
                        return self._view(db, key, "created")
            if not path.is_file() or path.resolve().parent != self.directory or path.is_symlink():
                raise ValueError("unknown run")
        # SQLite serializes individual state changes. Never hold a process-wide
        # mutex across model I/O or audit replay.
        with self.ledger_class(path) as db:
            if op == "reissue":
                if tid == "REPLY2":
                    raise ValueError("clarification limit reached")
                current = db.state(tid).ticket
                db.reissue(
                    current,
                    Ticket(
                        "REPLY" if tid == "MAIN" else "REPLY2",
                        current.order_id,
                        message["authorized"],
                    ),
                    message["revision"],
                )
                return self._view(db, key, "created", target=tid)
            if op in ("start", "plan"):
                meter = SingleCall(self.provider) if self.provider else None
                readout = get_readout("intent-" + self.planner) if self.planner != "focus" else None
                result = self.intake(
                    db,
                    tid,
                    message["request"],
                    meter,
                    readout=readout,
                    message_id=message.get("message_id"),
                )
                view = self._view(db, key, result["execution"]["status"], result["draft"], tid)
                for evidence_name in ("source_evidence", "scope_evidence"):
                    if result.get(evidence_name) is not None:
                        view[evidence_name] = result[evidence_name]
                if tid != view["ticket"]:
                    view["draft"] = None
                    return view
                # Live only. Neither the input nor this diagnostic is written to SQLite.
                called = meter is not None and meter.ms is not None
                view["inference"] = {
                    "calls": int(called),
                    "ms": meter.ms if meter else None,
                    "tokens": meter.usage if meter else None,
                    "fragment": fragment(message["request"]) if called else None,
                }
                if readout:
                    view["inference"].update(
                        route=readout.route,
                        score=readout.score,
                        threshold=readout.threshold,
                        lexical=readout.lexical,
                        band=readout.band,
                        fragment=(readout.fragment or fragment(message["request"]))
                        if readout.route != "unused"
                        else None,
                    )
                return view
            applied = self._apply(db, op, message, tid)
            evidence = None
            if isinstance(applied, tuple):
                status, evidence = applied
            else:
                status = applied
            view = self._view(db, key, status, target=tid)
            if isinstance(evidence, dict):
                view.update(evidence)
            return view

    @staticmethod
    def _view(
        db: Ledger, key: str, status: str, plan: dict[str, Any] | None = None, target: str = "MAIN"
    ) -> dict[str, Any]:
        snapshot, recovery = db.view(db.state("MAIN").ticket.order_id, "MAIN")
        grants = {state.ticket.ticket_id: state for state in snapshot["states"]}
        s = grants[recovery["ticket"]]
        audit = reconcile_snapshot(snapshot)
        last = next(
            (e for e in reversed(audit["events"]) if e["ticket"] == s.ticket.ticket_id), None
        )
        question = (
            QUESTIONS[last["action"]["question"]]
            if last and last["reason"] == "clarification" and recovery["next"] == "reissue"
            else None
        )
        return {
            "ticket": s.ticket.ticket_id,
            "target": target,
            "recovery": recovery,
            "question": question,
            "awaiting_request": s.ticket.ticket_id != "MAIN" and not last,
            "run": key,
            "status": status,
            "draft": plan,
            "review": s.pending == s.revision,
            "approved": s.approved == s.revision,
            "stale": s.seen is not None and s.seen != s.revision and not (s.committed or s.closed),
            "committed": s.committed,
            "closed": s.closed,
            "side": "SIDE" in grants and grants["SIDE"].committed,
            "audit": audit,
        }

    def _apply(
        self, db: Ledger, op: str, message: dict[str, Any], tid: str
    ) -> str | tuple[str, dict[str, Any]]:
        ticket = db.state(tid).ticket
        if op == "view":
            return "restored"
        if op == "followup":
            try:
                validate_request(message["request"])
            except ValueError:
                return "rejected_message"
            result = self.intake(
                db, tid, message["request"], follow_up=True, message_id=message.get("message_id")
            )
            status = str(result["execution"]["status"])
            evidence = {
                name: result[name]
                for name in ("source_evidence", "scope_evidence")
                if result.get(name) is not None
            }
            return (status, evidence) if evidence else status
        if op in ("approve", "decline"):
            return db.resolve(ticket, message["revision"], approve=op == "approve").decision.reason
        if op == "revoke":
            return db.revoke(ticket).decision.reason
        if op == "other":
            try:
                db.state("SIDE")
            except ValueError:
                try:
                    db.register(Ticket("SIDE", ticket.order_id, _OTHER))
                except sqlite3.IntegrityError:
                    db.state("SIDE")
            db.dispatch("SIDE", Proposal("lookup", ticket.order_id))
            return db.dispatch("SIDE", Proposal("refund", ticket.order_id, _OTHER)).decision.reason
        if op in ("resume", "refresh"):
            return str(execute(db, tid, refresh=op == "refresh")["status"])
        if op == "retry" and db.state(tid).committed:
            return db.dispatch(tid, db.checkpoint(tid)).decision.reason
        raise ValueError("unknown operation")


def server(lab: Workbench, port: int = 0) -> ThreadingHTTPServer:
    """Serve fixed assets and one same-origin JSON RPC on loopback only."""
    assets = files("llmguard").joinpath("assets")

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send(self, status: int, body: bytes = b"", mime: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                "frame-ancestors 'none'; form-action 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.headers.get("Host") != host or self.path not in _ASSETS:
                self._send(404)
                return
            name, mime = _ASSETS[self.path]
            body = assets.joinpath(name).read_bytes()
            if self.path == "/":
                mode = {
                    "student": "整句字词分类 · 本机离线",
                    "hybrid": "整句按需分类 · Qwen 0.5B",
                    "linear": "整句向量分类 · Qwen 0.5B",
                    "selective": "按需推理 · Qwen 0.5B",
                    "offline": "字词筛选 · 本机离线",
                    "vector": "背景分类 · Qwen 0.5B",
                    "adaptive": "第一版按需分类 · Qwen 0.5B",
                    "local": "字词分类 · 不确定转人工",
                    "eager": "全部背景 · Qwen 0.5B",
                    "probe": "Qwen 0.5B · 线性分类",
                    "light": "轻量字词分类",
                    "cascade": "字词分流 · Qwen 0.5B",
                    "focus": "小模型 · 按需否决" if lab.provider else "本地严格规则",
                }[lab.planner]
                if lab.timed_forms:
                    mode = "实验宿主 · 限时追问 · " + mode
                elif lab.source_check:
                    mode = "来源检查 · " + mode
                body = body.replace(b"__PLANNER__", mode.encode())
            self._send(200, body, mime)

        def do_POST(self) -> None:
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or self.path != "/step"
                or self.headers.get("Content-Type") != "application/json"
                or self.headers.get("Transfer-Encoding")
            ):
                self._send(403)
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 16_384:
                    raise ValueError("invalid size")
                message = parse(self.rfile.read(n).decode())
                payload = dump(lab.run(message)).encode()
            except (TypeError, ValueError, OSError, sqlite3.Error):
                self._send(400, b'{"error":"invalid_or_stale"}')
                return
            self._send(200, payload)

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    host = f"127.0.0.1:{httpd.server_port}"
    return httpd
