# Contributing to LLMGuard

Follow the [development and reproduction guide](DEVELOPMENT.md). The implementation lives in `llmguard/` and the offline acceptance and training tools in `scripts/`. Use synthetic requests only.

## Review checklist

- State the behavior change, give the smallest reproducer and add a regression test.
- Keep proposal generation independent from grants, labels, balances and approval. Preserve review and replay across follow-ups, retries and restarts.
- Retain published fixtures and classifiers. Evaluate new decision rules under a new version with fresh held-out groups. Report misses and unnecessary interventions alongside correct actions.
- Run `python -m pytest -q`, `ruff check llmguard scripts`, `mypy llmguard` and `python -m scripts.acceptance`. For browser changes run the browser check in the development guide.
- Include attribution for any new dataset. Exclude raw logs, model binaries, databases, customer content and credentials. See [security boundaries](SECURITY.md).

An offline replay verifies consistency with its inputs. A change in deployment claims needs independent measurements and a clear evaluation protocol.
