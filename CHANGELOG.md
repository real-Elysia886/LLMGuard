# LLMGuard changes

## Unreleased

- Added a reproducible breakdown of missed refunds by decision path and a [small-model adaptation plan](docs/small-model-adaptation.md). The shipped model and thresholds are unchanged.

## 0.4.0 · 2026-12-26 · local release candidate

- Added a synthetic refund workbench with durable proposals, ticket-scoped approval, revision checks, clarification and bounded reissue. Follow-ups are serialized with commits.
- Added CPU-only lexical and selective embedding classifiers, a one-call inference budget and on-demand startup. The base model remains frozen.
- Added a standalone Chinese lab, paired original-message evaluation, an interactive budget replay and a separate BANKING77 triage benchmark.
- Added SQLite crash recovery, duplicate submission drills, portable receipt audits, bundled experiment replay and an offline acceptance command.
- Preserved the original text screening interface. See [results](RESULTS.md) for the measured limits and rejected classifier experiment.

## 0.1.0 · 2026-12-25

Initial Python text screening, validators, CLI, JSON and HTML reports.
