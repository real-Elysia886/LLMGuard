# LLMGuard changes

## Unreleased · read-only Qwen3 experiments

- Added state-aware routing and live withdrawal tests across SQLite connections. Preserved the standalone Q8 errors, remaining misses and calibration trade-offs in the [Agent report](docs/refund-agent.md).
- Trained and calibrated a four-class int8 student. Run it offline in the browser, inspect human review priorities and replay how stale entries leave the queue.

- Recorded two LoRA trials, including the failed withdrawal case, with frozen synthetic splits and reproducible CPU-only metric checks.
- Added a two-thread Q8_0 review path and a five-policy comparison. The offline viewer replays 352 messages. See [results and reproduction](docs/refund-lab.md).
- Kept the workbench, default planner, approval rules and ledger behavior at 0.4.0. The research bundle includes the trained int8 heads and synthetic inputs. External base weights, adapters, tokenizer and model runtime stay outside the distribution.

## 0.4.0 · 2026-12-26 · evaluation release

- Added a synthetic refund workbench with durable proposals, ticket-scoped approval, revision checks, clarification and bounded reissue. Follow-ups are serialized with commits.
- Added CPU-only lexical and selective embedding classifiers, a one-call inference budget and on-demand startup. The base model remains frozen.
- Added a standalone Chinese lab, paired original-message evaluation, an interactive budget replay and a separate BANKING77 triage benchmark.
- Added SQLite crash recovery, duplicate submission drills, portable receipt audits, bundled experiment replay and an offline acceptance command.
- Added a reproducible breakdown of missed refunds by decision path and a [small-model adaptation plan](docs/small-model-adaptation.md). The base model stays frozen.
- Preserved the original text screening interface. See [results](RESULTS.md) for the measured limits and rejected classifier experiment.

## 0.1.0 · 2026-12-25

Initial Python text screening, validators, CLI, JSON and HTML reports.
