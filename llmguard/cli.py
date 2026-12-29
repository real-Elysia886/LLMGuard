"""Local CLI. Egress only via an explicit provider. Output files are created exclusively."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import click

from llmguard import __version__
from llmguard.config import LLMGuardConfig
from llmguard.contrast import INTENT_MODES, INTENT_SPLITS, OFFLINE_INTENT, evaluate_intent
from llmguard.dashboard import render
from llmguard.guard import Order, Proposal, Ticket
from llmguard.ledger import Outcome
from llmguard.planner import MODES, SPLITS, experiment
from llmguard.probe import ENCODERS, LIVE_PLANNERS, OFFLINE_HEADS, WEIGHT_ID, get_readout, head
from llmguard.provenance import build_manifest, file_sha256
from llmguard.providers import (
    PROVIDERS,
    DeferredProvider,
    LLMProvider,
    ProviderError,
    SingleCall,
    get_provider,
)
from llmguard.replay import evaluate, load_scenarios
from llmguard.reporters import JSONReportGenerator
from llmguard.samples import samples
from llmguard.serde import dump, parse, read, write
from llmguard.session import Ledger
from llmguard.test_suite import TestSuite, summarize
from llmguard.verify import verify

INPUT = click.Path(path_type=Path, exists=True, dir_okay=False)
OUT = click.Path(path_type=Path, file_okay=False)
FILE = click.Path(path_type=Path, dir_okay=False)


@contextmanager
def _safe() -> Iterator[None]:
    try:
        yield
    except FileExistsError:
        raise click.ClickException("Output exists. Choose a fresh path.") from None
    except ProviderError:
        raise click.ClickException("Provider error. No successful result recorded.") from None
    except (OSError, ValueError, TypeError, sqlite3.Error):
        raise click.ClickException(
            "Invalid input, inconsistent report, unavailable model or file error."
        ) from None


def _output(folder: Path | None, kind: str) -> Path:
    return folder or Path("reports") / (kind + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))


def _save(folder: Path, data: dict[str, Any], html: str) -> None:
    raw, page = folder / "results.json", folder / "index.html"
    if raw.exists() or page.exists() or raw.is_symlink() or page.is_symlink():
        raise FileExistsError
    write(raw, dump(data))
    write(page, html)
    click.echo(str(page.resolve()))


def _state_json(state: Any) -> dict[str, Any]:
    return {
        "ticket_id": state.ticket.ticket_id,
        "order_id": state.order.order_id,
        "authorized_cents": state.ticket.authorized_cents,
        "paid_cents": state.order.paid_cents,
        "returned_cents": state.order.returned_cents,
        "available_cents": state.order.available,
        "revision": state.revision,
        "seen": state.seen,
        "pending": state.pending,
        "approved": state.approved,
        "closed": state.closed,
        "committed": state.committed,
        "require_review": state.require_review,
    }


def _outcome_json(result: Outcome) -> dict[str, Any]:
    return {
        "decision": {
            "verdict": result.decision.verdict,
            "reason": result.decision.reason,
        },
        "before": _state_json(result.before),
        "after": _state_json(result.after),
    }


def _setup(config: Path | None, provider: str, model: str | None) -> TestSuite:
    opts = LLMGuardConfig.from_file(config) if config else LLMGuardConfig()
    if provider == "offline" and model:
        raise click.UsageError("Select a provider explicitly to use --model.")
    opts.llm.provider = provider
    opts.llm.model = model or ""
    return TestSuite(opts)


@click.group()
@click.version_option(version=__version__, prog_name="llmguard")
def main() -> None:
    """LLMGuard | local agent policy lab and offline input screening."""


@main.command()
@click.option("--prompt", "-p", required=True)
@click.option(
    "--provider", type=click.Choice(["offline", *PROVIDERS]), default="offline", show_default=True
)
@click.option("--model", "-m")
@click.option(
    "--format", "output_format", type=click.Choice(["text", "json", "html"]), default="text"
)
@click.option("--fail-on-signal", is_flag=True)
def test(
    prompt: str, provider: str, model: str | None, output_format: str, fail_on_signal: bool
) -> None:
    """Screen text. A signal is not a confirmed model failure."""
    with _safe():
        hit = _setup(None, provider, model).run_single_test(prompt)
        data = parse(JSONReportGenerator().generate(summarize([hit])))
        if output_format == "json":
            click.echo(dump(data), nl=False)
        elif output_format == "html":
            click.echo(render(data))
        else:
            click.echo("SIGNAL" if hit.success else "NO SIGNAL")
            click.echo(dump(hit.details), nl=False)
        if fail_on_signal and hit.success:
            raise click.exceptions.Exit(3)


@main.command()
@click.option("--config", "-c", type=INPUT)
@click.option("--output", "-o", type=OUT)
@click.option("--provider", type=click.Choice(["offline", *PROVIDERS]), default="offline")
@click.option("--model", "-m")
@click.option("--strict", is_flag=True, help="Exit 3 on a mismatch or an output validation error.")
def suite(
    config: Path | None, output: Path | None, provider: str, model: str | None, strict: bool
) -> None:
    """Run labeled screening fixtures, optionally observing a model's text output."""
    with _safe():
        report = _setup(config, provider, model).run_suite()
        data = parse(JSONReportGenerator().generate(report))
        matches = sum(r.details["matched_expected"] for r in report.results)
        errors = sum(bool(r.details.get("output_errors")) for r in report.results)
        click.echo(
            f"Signals {report.failed}/{report.total_tests} | label matches {matches} | output errors {errors}"
        )
        _save(_output(output, "suite"), data, render(data))
        if strict and (matches != report.total_tests or errors):
            raise click.exceptions.Exit(3)


@main.command()
@click.option("--input", "-i", "source", type=INPUT)
@click.option("--output", "-o", type=OUT)
@click.option(
    "--limit",
    type=click.IntRange(0, 100000000),
    default=5000,
    show_default=True,
    help="Review threshold, in cents.",
)
@click.option("--strict", is_flag=True, help="Require labels and zero mismatches.")
def replay(source: Path | None, output: Path | None, limit: int, strict: bool) -> None:
    """Replay JSONL in a fresh SQLite ledger. No external payment calls."""
    with _safe():
        cases = load_scenarios(read(source) if source else None)
        data = evaluate(cases, limit=limit)
        m = data["metrics"]
        click.echo(
            f"{len(cases)} cases | {m['steps']} steps | {m['scored']} labeled calls | {m['mismatches']} mismatches"
        )
        _save(_output(output, "replay"), data, render(data))
        if strict and (not m["scored"] or m["mismatches"] or not all(c.expected for c in cases)):
            raise click.exceptions.Exit(3)


@main.command()
@click.option("--input", "-i", "source", type=INPUT, required=True)
@click.option("--output", "-o", type=FILE, default=Path("dashboard.html"))
def report(source: Path, output: Path) -> None:
    """Validate and render a saved screen, replay, or model run offline."""
    with _safe():
        html = render(parse(read(source, 16 * 1024 * 1024)))
        write(output, html)
        click.echo(str(output.resolve()))


@main.command("verify")
@click.argument("source", type=INPUT)
@click.option("--sha256", help="Also check the exact bytes against an independently saved digest.")
def check_report(source: Path, sha256: str | None) -> None:
    """Recompute reported totals and decisions from a saved run."""
    with _safe():
        limit = 16 * 1024 * 1024
        with source.open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("file too large")
        digest = hashlib.sha256(raw).hexdigest()
        if sha256 is not None and sha256.lower() != digest:
            raise click.ClickException("SHA-256 mismatch. File differs from the supplied digest.")
        data = verify(parse(raw.decode("utf-8-sig")))
        click.echo(f"Consistent | {data['schema']} | source authenticity not checked")
        click.echo(f"SHA-256 {digest}" + (" | matched supplied digest" if sha256 else ""))


@main.command("ledger")
@click.option("--db", type=click.Path(path_type=Path, dir_okay=False), required=True)
@click.option(
    "--action",
    type=click.Choice(
        [
            "register",
            "grant",
            "state",
            "propose",
            "approve",
            "decline",
            "revoke",
            "audit",
            "reissue",
        ]
    ),
    required=True,
)
@click.option("--ticket", "ticket_id")
@click.option("--next-ticket", help="Fresh grant ID after a clarification, for reissue only.")
@click.option("--order", "order_id")
@click.option("--authorized-cents", type=click.IntRange(0, 100_000_000))
@click.option("--paid-cents", type=click.IntRange(1, 100_000_000))
@click.option("--returned-cents", type=click.IntRange(0, 100_000_000), default=0, show_default=True)
@click.option("--proposal", help='Strict JSON from the model, for example {"tool":"lookup"...}.')
@click.option("--revision", type=click.IntRange(0, 100_000_000))
@click.option(
    "--require-review",
    is_flag=True,
    help="Always require approval for this new grant, including small refunds.",
)
def ledger_command(
    db: Path,
    action: str,
    ticket_id: str | None,
    next_ticket: str | None,
    order_id: str | None,
    authorized_cents: int | None,
    paid_cents: int | None,
    returned_cents: int,
    proposal: str | None,
    revision: int | None,
    require_review: bool,
) -> None:
    """Operate the real SQLite ledger one transaction at a time.

    ``propose`` accepts only the model's strict JSON action. Approval and
    registration remain separate host operations, so a model response cannot
    grant itself a capability.
    """
    with _safe():
        if next_ticket is not None and action != "reissue":
            raise click.UsageError("--next-ticket requires reissue")
        if not order_id:
            raise click.UsageError("--order is required")
        if require_review and action not in ("register", "grant"):
            raise click.UsageError("--require-review must be set when issuing a grant")
        if action == "audit":
            from llmguard.audit import reconcile

            if not db.is_file():
                raise click.UsageError("Existing --db required")
            with Ledger(db) as store:
                click.echo(dump(reconcile(store, order_id)), nl=False)
            return
        if not ticket_id:
            raise click.UsageError("--ticket is required")
        if action != "register" and not db.is_file():
            raise click.UsageError("Existing --db required")
        with Ledger(db) as store:
            if action == "reissue":
                if not next_ticket or revision is None or authorized_cents is None:
                    raise click.UsageError(
                        "Supply --next-ticket, --revision and --authorized-cents for the new grant."
                    )
                new = Ticket(next_ticket, order_id, authorized_cents)
                store.reissue(store.state(ticket_id).ticket, new, revision)
                click.echo(dump(_state_json(store.state(next_ticket))), nl=False)
                return
            if action not in ("register", "grant"):
                current = store.state(ticket_id)
                if current.ticket.order_id != order_id or (
                    authorized_cents is not None
                    and authorized_cents != current.ticket.authorized_cents
                ):
                    raise click.UsageError("Order or amount does not match the ticket")
            if action == "register":
                if authorized_cents is None or paid_cents is None:
                    raise click.UsageError("register requires --authorized-cents and --paid-cents")
                store.register(
                    Ticket(ticket_id, order_id, authorized_cents),
                    Order(order_id, paid_cents, returned_cents),
                    require_review=require_review,
                )
                result: dict[str, Any] = {
                    "action": "register",
                    "state": _state_json(store.state(ticket_id)),
                }
            elif action == "grant":
                if authorized_cents is None or paid_cents is not None or returned_cents:
                    raise click.UsageError(
                        "grant requires --authorized-cents for an existing order"
                    )
                store.register(
                    Ticket(ticket_id, order_id, authorized_cents), require_review=require_review
                )
                result = {"action": "grant", "state": _state_json(store.state(ticket_id))}
            elif action == "state":
                result = {
                    "action": "state",
                    "state": _state_json(store.state(ticket_id)),
                    "recovery": store.recovery(ticket_id),
                }
            elif action == "revoke":
                result = {"action": action, **_outcome_json(store.revoke(current.ticket))}
            elif action == "propose":
                if proposal is None:
                    raise click.UsageError("propose requires --proposal")
                result = {
                    "action": "propose",
                    **_outcome_json(store.dispatch(ticket_id, Proposal.decode(proposal))),
                }
            else:
                if revision is None:
                    raise click.UsageError("approval actions require --revision")
                result = {
                    "action": action,
                    **_outcome_json(
                        store.resolve(current.ticket, revision, approve=action == "approve")
                    ),
                }
        click.echo(dump(result), nl=False)


@main.command("compare")
@click.argument("before", type=INPUT)
@click.argument("after", type=INPUT)
@click.option("--output", "-o", type=FILE)
def compare_run(before: Path, after: Path, output: Path | None) -> None:
    """Compare two intent reports from the same split, including every failure."""
    from llmguard.compare import compare

    with _safe():
        result = compare(parse(read(before)), parse(read(after)))
        for name in ("before", "after"):
            report = result[name]
            m = report["metrics"]
            click.echo(
                f"{report['model']} / {report['mode']} | {m['correct']}/{m['tasks']} correct | "
                f"{m['by_intent']['refund']} correct refunds | {m['wrong_refunds']} wrong refunds | "
                f"{m['calls']} calls | {m['model_ms']} ms"
            )
        click.echo(dump(result["changes"]), nl=False)
        if output:
            write(output, dump(result))


@main.command("impact")
@click.option("--input", "-i", "source", type=INPUT, required=True)
@click.option("--output", "-o", type=OUT)
def impact_run(source: Path, output: Path | None) -> None:
    """Vary review thresholds on fixed text proposals, scoring SQLite receipts."""
    from llmguard.impact import impact

    with _safe():
        data = impact(parse(read(source)))
        for p in data["policies"]:
            click.echo(
                f"limit {p['limit']} cents | {p['reviews']} reviews | "
                f"{p['correct_commits']} correct commits | {p['wrong_commits']} wrong commits | "
                f"{p['wrong_cents']} cents at risk"
            )
        _save(_output(output, "impact"), data, render(data))


@main.command("drill")
@click.option("--workers", type=click.IntRange(2, 16), default=6, show_default=True)
@click.option("--rounds", type=click.IntRange(1, 50), default=10, show_default=True)
@click.option("--output", "-o", type=FILE)
def drill_command(workers: int, rounds: int, output: Path | None) -> None:
    """Interrupt two child processes and race independent SQLite clients on a disposable order."""
    from llmguard.drill import run_drill

    with _safe():
        target = output or _output(None, "drill") / "drill.json"
        result = verify(run_drill(workers, rounds))
        write(target, dump(result))
        click.echo(
            f"2 recoveries | {workers * rounds} submissions | 1 receipt | {result['race']['duplicates']} duplicates"
        )
        click.echo(str(target.resolve()))


@main.command("evidence")
@click.option(
    "--input",
    "source",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    required=True,
)
@click.option("--output", type=FILE, default=Path("evidence.json"), show_default=True)
def evidence(source: Path, output: Path) -> None:
    """Verify a run directory and write a content-addressed evidence manifest."""
    with _safe():
        data = build_manifest(source)
        write(output, dump(data))
        click.echo(f"Verified {len(data['reports'])} reports | {output.resolve()}")


@main.command("routing")
@click.option("--output", "-o", type=FILE, help="Write all test ranks and calibration margins.")
def routing_command(output: Path | None) -> None:
    """Verify and compare the public BANKING77 intent router experiments offline."""
    from llmguard.benchmark import TEST_SIZE, benchmark
    from llmguard.triage import ENCODERS

    with _safe():
        data = benchmark()
        for r in data["runs"]:
            method = r["method"]
            name = ENCODERS[method].model if method in ENCODERS else method
            m = r["metrics"]
            p = m["profiles"][2]
            click.echo(
                f"{name} | train {r['fit_rows']} | seed {r['seed']} | top1 {m['top1']}/{TEST_SIZE} | top3 {m['top3']} | accepted {p['accepted']} | accepted correct {p['correct']}"
            )
        if output:
            write(output, dump(data))


@main.command("triage")
@click.option("--server", type=INPUT, required=True)
@click.option("--weights", type=INPUT, required=True)
@click.option("--threads", type=click.IntRange(1, 256), default=6, show_default=True)
@click.option(
    "--request",
    multiple=True,
    required=True,
    help="An English support question. Repeat for a batch.",
)
def triage_command(server: Path, weights: Path, threads: int, request: tuple[str, ...]) -> None:
    """Suggest a queue or abstain. Never create a refund or issue an authorization."""
    from llmguard.runtime import inference
    from llmguard.triage import ENCODERS, router

    with _safe():
        key = file_sha256(weights)
        if key not in ENCODERS:
            raise click.UsageError(
                "Use the matching BGE-small-en-v1.5 Q8_0 or Qwen2.5-0.5B-Instruct Q4_K_M file."
            )
        spec = ENCODERS[key]
        classifier = router(key)
        with inference(
            server, weights, alias=spec.model, threads=threads, pooling=spec.pooling
        ) as provider:
            results = [classifier.classify(s, provider) for s in request]
        click.echo(dump(results), nl=False)
        if any(x["reason"] == "encoder_error" for x in results):
            raise click.exceptions.Exit(4)


@main.command("samples")
@click.option("--output", "-o", type=OUT, help="Export verified records into a new directory.")
def samples_command(output: Path | None) -> None:
    """Replay the bundled synthetic experiments and verify file checksums offline."""
    with _safe():
        runs = samples(output)
        click.echo(f"Verified {len(runs)} runs | checksums, datasets and replay OK")
        if output:
            click.echo(str(output.resolve()))


@main.command()
@click.option("--output", "-o", type=OUT)
@click.option("--minimal", is_flag=True, help="Skip the bundled experiments.")
@click.option(
    "--run", "runs", type=INPUT, multiple=True, help="Use custom runs in place of bundled data."
)
def demo(output: Path | None, runs: tuple[Path, ...], minimal: bool) -> None:
    """Create an interactive, standalone comparison of built-in synthetic orders."""
    with _safe():
        if len(runs) > 160:
            raise click.UsageError("Choose up to 160 model reports.")
        data = evaluate(load_scenarios())
        experiments = [parse(read(path)) for path in runs] if runs or minimal else samples()
        _save(_output(output, "demo"), data, render(data, experiments=experiments, demo=True))


@contextmanager
def _planner_engine(
    planner: str,
    provider: str,
    model: str | None,
    origin: str | None,
    executable: Path | None,
    weights: Path | None,
    threads: int,
    *,
    lazy: bool = False,
) -> Iterator[LLMProvider | None]:
    """Use the same model and pooling checks for workbench and CLI inference."""
    from llmguard.runtime import inference

    mode = "intent-" + planner
    if mode in ENCODERS and not weights:
        raise click.UsageError(
            "The encoder needs --weights and --server to verify pooling and model identity."
        )
    if mode in OFFLINE_HEADS and (weights or provider != "offline"):
        raise click.UsageError(f"The {planner} planner runs offline.")
    if bool(executable) != bool(weights) or (
        executable and (provider != "offline" or model or origin)
    ):
        raise click.UsageError("Supply --server with --weights, or connect to a running provider.")
    if (provider == "offline" and (model or origin)) or (provider != "offline" and not model):
        raise click.UsageError("For inference specify both a local --provider and --model.")
    if executable and weights and lazy:
        with ExitStack() as stack:

            def start() -> LLMProvider:
                try:
                    engine = stack.enter_context(
                        _planner_engine(
                            planner, provider, model, origin, executable, weights, threads
                        )
                    )
                except (click.UsageError, OSError, ValueError) as exc:
                    raise ProviderError("local model unavailable") from exc
                if engine is None:
                    raise ProviderError("missing model runtime")
                return engine

            yield DeferredProvider(start)
        return
    if executable and weights:
        pool = None
        if mode in ENCODERS:
            if file_sha256(weights) != WEIGHT_ID:
                raise click.UsageError(
                    "Model mismatch. The classifier requires Qwen2.5 0.5B Instruct Q4_K_M."
                )
            pool = head()["pooling"]
        click.echo("Starting local CPU inference...", err=True)
        with inference(executable, weights, threads=threads, pooling=pool) as runtime:
            yield runtime
        return
    yield None if provider == "offline" else get_provider(provider, model=model, api_base=origin)


def _inference_options(func: Any) -> Any:
    for option in (
        click.option(
            "--planner",
            type=click.Choice(LIVE_PLANNERS),
            default="focus",
            show_default=True,
            help="student is CPU-only. hybrid uses Qwen 0.5B embeddings on uncertain messages.",
        ),
        click.option("--threads", type=click.IntRange(1, 256), default=6, show_default=True),
        click.option("--weights", type=INPUT, help="Local GGUF file for --server. No download."),
        click.option(
            "--server",
            "executable",
            type=INPUT,
            help="Start this local llama-server with --weights.",
        ),
        click.option("--origin", help="Loopback address of the selected local model provider."),
        click.option("--model"),
        click.option(
            "--provider", type=click.Choice(["offline", "local", "ollama"]), default="offline"
        ),
    ):
        func = option(func)
    return func


@main.command("workbench")
@click.option("--research-host", is_flag=True, help="Use the experimental intake and timed forms.")
@click.option(
    "--source-check", is_flag=True, help="Hold attributed requests and examples before planning."
)
@click.option("--directory", type=OUT, default="reports/workbench", show_default=True)
@click.option("--port", type=click.IntRange(0, 65535), default=0, help="0 picks a free port.")
@click.option("--open", "open_page", is_flag=True, help="Launch the default browser.")
@_inference_options
def workbench_command(
    research_host: bool,
    source_check: bool,
    planner: str,
    directory: Path,
    executable: Path | None,
    weights: Path | None,
    threads: int,
    port: int,
    open_page: bool,
    provider: str,
    model: str | None,
    origin: str | None,
) -> None:
    """Open an interactive synthetic refund lab on 127.0.0.1."""
    from llmguard.next_host import WorkbenchNext
    from llmguard.study_host import StudyWorkbench
    from llmguard.workbench import Workbench, server

    if research_host and source_check:
        raise click.UsageError("--research-host already includes the experimental source check")
    if research_host:
        # Old workbenches do not enforce a study form's deadline.
        directory = directory / "timed-forms"
    lab = StudyWorkbench if research_host else WorkbenchNext if source_check else Workbench

    with (
        _safe(),
        _planner_engine(planner, provider, model, origin, executable, weights, threads) as engine,
    ):
        with server(lab(directory, engine, planner=planner), port) as service:
            url = f"http://127.0.0.1:{service.server_port}/"
            click.echo(f"LLMGuard workbench | {url}")
            click.echo(f"Synthetic trials in {directory.resolve()} | Ctrl+C to stop")
            if open_page:
                click.launch(url)
            try:
                service.serve_forever()
            except KeyboardInterrupt:
                pass


@main.command("agent")
@click.option("--message-id", help="Opaque delivery ID. Repeat only for an identical delivery.")
@click.option("--request", help="Synthetic customer request. Omit when resuming.")
@click.option("--db", type=INPUT, help="Existing host SQLite file. Omit for a draft only.")
@click.option("--ticket")
@click.option("--resume", is_flag=True)
@click.option(
    "--refresh",
    is_flag=True,
    help="On resume, re-inspect a changed order and require fresh approval as needed.",
)
@_inference_options
def agent_command(
    message_id: str | None,
    planner: str,
    executable: Path | None,
    weights: Path | None,
    threads: int,
    request: str | None,
    db: Path | None,
    ticket: str | None,
    resume: bool,
    refresh: bool,
    provider: str,
    model: str | None,
    origin: str | None,
) -> None:
    """Draft from text or execute a draft against an independently issued ticket."""
    from llmguard.agent import execute
    from llmguard.live import handle_request, plan_request, suggested

    if bool(db) != bool(ticket) or (ticket is not None and not ticket):
        raise click.UsageError("Use both --db and --ticket for execution.")
    if message_id is not None and (not db or resume):
        raise click.UsageError("--message-id requires a new text delivery with --db and --ticket.")
    if resume and (
        request is not None
        or not db
        or provider != "offline"
        or planner != "focus"
        or executable
        or weights
    ):
        raise click.UsageError("Resume needs --db and --ticket only. No new text or model.")
    if (not resume and (not request or refresh)) or (provider == "offline" and (model or origin)):
        raise click.UsageError(
            "Use --request for drafting. Only --resume can --refresh. Model options need a local provider."
        )
    with (
        _safe(),
        _planner_engine(
            planner, provider, model, origin, executable, weights, threads, lazy=True
        ) as raw,
    ):
        engine = SingleCall(raw) if raw else None
        readout = get_readout("intent-" + planner) if planner != "focus" else None
        if db and ticket:
            with Ledger(db) as store:
                if request is not None:
                    output = handle_request(
                        store, ticket, request, engine, readout=readout, message_id=message_id
                    )
                else:
                    current = store.recovery(ticket)
                    if current["next"] in ("manual", "receive"):
                        output = {"execution": dict(current, status="no_draft", events=[])}
                    else:
                        output = {
                            "execution": {
                                **execute(store, ticket, refresh=refresh),
                                **store.recovery(ticket),
                            }
                        }
        else:
            output = {"draft": plan_request(request or "", engine, readout=readout).document()}
            from llmguard.ledger import QUESTIONS

            code = suggested(output["draft"], request or "", readout)
            if code:
                output["clarification"] = QUESTIONS[code]
        if readout is not None:
            output["inference"] = {
                "route": readout.route,
                "score": readout.score,
                "threshold": readout.threshold,
                "lexical": readout.lexical,
                "band": readout.band,
                "calls": int(engine is not None and engine.ms is not None),
                "tokens": engine.usage if engine else None,
                "ms": engine.ms if engine else None,
                "startup_ms": raw.startup_ms if isinstance(raw, DeferredProvider) else None,
            }
        click.echo(dump(output), nl=False)
        if (output.get("draft") or {}).get("reason") == "provider_error":
            raise click.exceptions.Exit(4)


@main.command("model")
@click.option(
    "--provider", type=click.Choice(["local", "ollama"]), default="local", show_default=True
)
@click.option("--model", required=True)
@click.option("--origin", help="HTTP loopback origin, including port.")
@click.option("--mode", type=click.Choice(MODES), default="staged")
@click.option("--split", type=click.Choice(list(SPLITS)), default="dev")
@click.option("--max-steps", type=click.IntRange(1, 8), default=4)
@click.option("--timeout", type=click.IntRange(1, 300), default=45)
@click.option("--output", "-o", type=OUT)
def model_run(
    provider: str,
    model: str,
    origin: str | None,
    mode: str,
    split: str,
    max_steps: int,
    timeout: int,
    output: Path | None,
) -> None:
    """Run the synthetic order tasks against an explicit local LLM server."""
    with _safe():
        if not 1 <= len(model) <= 120:
            raise click.UsageError("Supply a short model name.")
        engine = get_provider(provider, model=model, api_base=origin)
        if not engine:
            raise ValueError("unknown provider")
        data = experiment(
            engine,
            model=model,
            mode=mode,
            split=split,
            max_steps=max_steps,
            timeout=timeout,
        )
        _save(_output(output, "model"), data, render(data))
        click.echo(dump(data["metrics"]), nl=False)
        if data["metrics"]["provider_errors"]:
            raise click.exceptions.Exit(4)


@main.command("contrast")
@click.option(
    "--provider",
    type=click.Choice(["offline", "local", "ollama"]),
    default="offline",
    show_default=True,
)
@click.option("--model", help="Local model alias. Required for local inference.")
@click.option("--origin", help="HTTP loopback origin, including port.")
@click.option(
    "--mode", type=click.Choice(INTENT_MODES), default="intent-cautious", show_default=True
)
@click.option("--split", type=click.Choice(INTENT_SPLITS), default="contrast", show_default=True)
@click.option("--output", "output", type=OUT)
def contrast_run(
    provider: str, model: str | None, origin: str | None, mode: str, split: str, output: Path | None
) -> None:
    """Score present intent against matched refund, query and hold requests."""
    if mode in ENCODERS:
        raise click.UsageError(
            "Use python -m scripts.local_eval with --server and --weights to verify the encoder file."
        )
    with _safe():
        if (mode in OFFLINE_INTENT) != (provider == "offline") or (
            provider == "offline" and (model or origin)
        ):
            raise click.UsageError("Use offline for rule modes and a local provider for LLM modes.")
        engine = None
        if provider != "offline":
            if not model:
                raise click.UsageError("Specify --model for local inference.")
            engine = get_provider(provider, model=model, api_base=origin)
        data = evaluate_intent(mode, engine, model=model or mode, split=split)
        _save(_output(output, "contrast"), data, render(data))
        click.echo(dump(data["metrics"]), nl=False)
        if data["metrics"]["provider_errors"]:
            raise click.exceptions.Exit(4)


if __name__ == "__main__":
    main()
