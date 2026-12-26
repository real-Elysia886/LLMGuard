"""One read-only prediction. Start the offline CPU server lazily, only on explicit opt-in."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llmguard.providers import ProviderError
from scripts.qwen_base import FILES, sha
from scripts.refund_context import MODES, route
from scripts.refund_deploy import FROZEN
from scripts.refund_eval import read
from scripts.refund_q8 import LIMIT, arguments, predict, runtime
from scripts.refund_trial import LOCK, REPORT


def run(
    message,
    mode,
    base,
    cpu,
    server,
    use_model,
    experiment=Path("."),
    *,
    phase="new",
    follow_up=False,
    explain_intent=False,
):
    ref = read(experiment / FROZEN)
    lock = read(experiment / LOCK)
    if lock["source"] != sha(experiment / FROZEN) or read(experiment / REPORT)["lock"] != sha(
        experiment / LOCK
    ):
        raise ValueError("mismatched CPU reference")

    def tokenize(text):
        from importlib.metadata import version

        from tokenizers import Tokenizer

        tok = base / "tokenizer.json"
        if sha(tok) != FILES[tok.name][1] or version("tokenizers") != ref["runtime"]["tokenizers"]:
            raise ValueError("incorrect tokenizer")
        tokenizer = Tokenizer.from_file(str(tok))
        ids = tokenizer.encode(text).ids
        if tokenizer.truncation is not None or not ids or ids[-1] != 151643:
            raise ValueError("invalid tokenizer configuration")
        return ids if len(ids) <= LIMIT else []

    def infer(ids):
        fit = cpu / "fit.json"
        if sha(fit) != ref["fit"] or sha(server) != ref["runtime"]["server"]:
            raise ValueError("mismatched head or server")
        with runtime(cpu, base, server, ref["build"]["gguf"]) as encoder:
            return predict(encoder.embed(ids), read(fit)["head"])

    extra = {}
    if mode == "agent-v3":
        from scripts.refund_agent import AgentContext, Router
        from scripts.refund_agent_eval import MANIFEST, RESULT

        plan = read(experiment / MANIFEST)
        router = Router(lock)
        if (
            plan["source"] != sha(experiment / LOCK)
            or plan["screen"] != router.model["screen"]
            or read(experiment / RESULT)["lock"] != sha(experiment / MANIFEST)
        ):
            raise ValueError("mismatched Agent experiment")
        result = router.route(
            message, AgentContext(phase, follow_up), tokenize, infer if use_model else None
        )
        chosen = router.model
        if explain_intent:
            from scripts.refund_advice import explain, reviewer

            if experiment.resolve() != Path(".").resolve():
                raise ValueError("review classifier is bound to the local v3 experiment")
            model = (
                reviewer()
                if result["path"] in ("student", "q8", "manual", "needs_review")
                else None
            )
            extra["triage"] = explain(model, message, result, chosen["screen"])
    else:
        if phase != "new" or follow_up or explain_intent:
            raise ValueError("state requires agent-v3")
        result = route(message, mode, ref, lock["model"], tokenize, infer if use_model else None)
        chosen = lock["model"] if mode in ("student", "combined") else ref
    return dict(
        preview_only=True,
        mode=mode,
        **result,
        **extra,
        cutoffs={k: chosen["screen"][k] for k in ("student", "teacher")},
    )


def main():
    from scripts.refund_agent import PHASES

    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("message", help="a synthetic message only")
    parser.add_argument("--mode", choices=(*MODES, "agent-v3"), default="cautious")
    parser.add_argument(
        "--phase", choices=PHASES, default="new", help="simulate a host phase with agent-v3"
    )
    parser.add_argument(
        "--follow-up", action="store_true", help="simulate a new message on the same grant"
    )
    parser.add_argument(
        "--experiment",
        type=Path,
        default=Path("."),
        help="use the manifests from a completed replication",
    )
    parser.add_argument("--review", action="store_true", help="allow at most one local Q8 call")
    parser.add_argument(
        "--explain",
        action="store_true",
        help="attach the optional four-intent review note in agent-v3",
    )
    args = parser.parse_args()
    try:
        result = run(
            args.message,
            args.mode,
            args.base,
            args.cpu,
            args.server,
            args.review,
            args.experiment,
            phase=args.phase,
            follow_up=args.follow_up,
            explain_intent=args.explain,
        )
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        ProviderError,
        RuntimeError,
        ImportError,
    ) as exc:
        parser.exit(
            2,
            f"Preview unavailable ({type(exc).__name__}). Check docs/refund-agent.md and docs/refund-lab.md.\n",
        )
    print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=not args.explain))


if __name__ == "__main__":
    main()
