# LLMGuard · Small-model agents on CPU

**Can a specialized 0.6B encoder handle two decisions in a refund conversation?** We test when to ask for an amount and whether the reply justifies a separate confirmation. [Ten studies](docs/research-summary.md) separate training data, linear heads, LoRA and the host. The [live comparison](docs/refund-v10-results.md) uses 12 new synthetic businesses. The shared encoder handled 231/252 tickets correctly, versus 237/252 for a general 7B model. All seven branches passed in 25/36 and 24/36 groups respectively. The shared model missed its research targets. [Reading all 144 replies separately](docs/refund-v10-direct.md) shows a large gain from changing the training examples and classifier, with uncertain extra benefit from LoRA.

After installing the base package from the source tree, run `python -m scripts.refund_v10_cases` and open `output/amount-v10/v10.html`. For one offline trace, run `python -m scripts.refund_v10_demo --example P00-zh`. [Reproduction instructions](docs/refund-clarify-replay.md) cover the other experiments. The published workbench below retains its separate planner.

[Download v0.4.0](https://github.com/real-Elysia886/LLMGuard/releases/tag/v0.4.0) · [中文快速开始](README_zh.md) · [小模型适配路线](docs/small-model-adaptation.md) · [实验与失败样本](RESULTS.md) · [90 秒演示](INTERVIEW.md) · [Reproduction](DEVELOPMENT.md) · [Licenses](THIRD_PARTY.md) · [交接清单](HANDOFF.md)

**LLMGuard is a CPU-only refund agent with a bilingual intent model and a replayable SQLite ledger.** The model can keep or veto one candidate and suggest which rejected requests deserve a human review. The host controls the order, amount, approval and transaction.

## What can a host learn from the product catalogue?

Run `python -m scripts.refund_spec_report` and open `output/LLMGuard-Spec.html`. Compare a durable display cup with a breakaway prop. Both orders produce identical masked text and model readings. The [opt-in host check](docs/refund-spec.md) uses a trusted component specification to decide when to defer. Try a premature failure and a missing specification. The results apply to synthetic, paired breakage scenarios.

## Did the customer already get a refund?

Run `python -m scripts.refund_repair_report` in the source checkout and open `output/LLMGuard-Review.html`. Under 已退款复核, search for AUZ002. Compare the thank-you note with a current request. On a separate synthetic holdout, screening removed 12 false questions and lost four valid Chinese clarifications. The [research route](docs/refund-repair.md) remains disabled in the default agent. Use `python -m scripts.refund_verify` for offline checks.

## A broken fence or an ordinary pattern?

From the installed source tree, run `python -m scripts.refund_sequence_report` and open **`output/LLMGuard-Sequence.html`**. Compare a correct request for clarification with a false one on the same fence repair order. Replay what happens if a customer withdraws while the model is running.

In [study 16](docs/refund-sequence.md), a bidirectional GRU checked the complaint span selected by the agent using one local Q8 read. On 60 new synthetic services, correct clarification suggestions rose from 194 to 224 and false suggestions fell from 9 to 4. The paired interval included zero, 1,683 of 1,920 eligible requests were missed, and two study criteria failed. The read-only experiment leaves the default agent and approval path unchanged.

## Would you ask this customer to restate the request?

Run `python -m scripts.refund_compare_report` from the installed source tree and open `output/LLMGuard-Spans.html`. The offline viewer links 11,870 bilingual messages from four studies to the host checks, model scores, and simulated receipts. The current workbench and approval rules remain unchanged.

In [study 13](docs/refund-span.md), the host marked the complaint within a masked request. A specialized Q8 embedding and local classifier checked the interpretation together. Across 48 new synthetic services, correct clarification suggestions rose from 102 to 198 out of 768 eligible requests. The agent kept the same 18 valid proposals and missed 552 requests. It incorrectly suggested clarification on 2 of 1,536 main negatives and 3 of 2,570 external negatives. Neither set had a false proposal. The three external errors share one source utterance.

## Try a withdrawal during inference

Open **LLMGuard-Agent.html** in the full research bundle. From source with the project installed, run `python -m scripts.refund_agent_report` and open `output/LLMGuard-Agent.html`. The release link above points to the earlier workbench. The research demo has four offline views in Chinese.

- Replay two SQLite connections racing a customer withdrawal against a real local Q8 call. In the Chinese example, withdrawal took effect at 6.8 ms and the model returned at 165.2 ms. The host discarded its suggestion.
- Compare 1,904 routing decisions. On 192 new synthetic messages the revised gate kept **40/96** valid requests, up from **31/96**, for 66 vs 47 Q8 calls. All 96 negatives stopped before Q8. Running Q8 alone on every message would have misclassified seven negatives.
- Inspect a fixed-size review queue. The revised classifier covered 14 missed requests in 16 slots on a new 128-message set. The original score ranking covered 15. The classifier did better on two earlier sets. No queue entry becomes a proposal.
- Edit a synthetic message to run the trained **80 KiB int8 student** directly in the browser. Only the four-class student runs live. Q8 predictions and host actions are recorded.

Open any of the 480 review records to inspect its host outcome. Each of 71 retained requests was tested under 13 independent SQLite scenarios. The other 409 messages stopped before approval. All 1,332 scenarios use saved scores and scripted host actions. The browser checks every step and audit against the archive.

[Protocol, failure cases and reproduction](docs/refund-agent.md) · [One-page project card](docs/project-card.html)

![The agent discards a late suggestion after withdrawal](docs/refund-agent.png)

## Earlier five-policy Q8 experiment

The [read-only Qwen3 experiment](docs/refund-lab.md) fine-tunes 81,920 LoRA parameters in Qwen3-Embedding-0.6B, merges them into a 639 MB Q8_0 model and runs it on two CPU threads. A small int8 classifier screens each message. The host masks the order and amount before inference.

On 32 new bilingual synthetic scenarios, the combined policy recovered **61/128** refund requests, up from **40/128** with the cautious policy. Across the test and stress sets it made **108 calls** versus 78, with **0 false proposals on 176 negatives** and **94 missed requests**. The original Q8 route made 152 calls and five false proposals. No production risk estimate follows from this sample. This path has no transaction interface.

From a source checkout with the project installed, run `python -m scripts.refund_report` and open `output/LLMGuard-Q8.html`. It verifies and replays 1,760 recorded decisions offline. No weights or GPU required. The v0.4.0 download covers the earlier workbench below.

![Compare five policies on the same customer message](docs/refund-lab.png)

## The v0.4.0 workbench

**Which requests are worth a 0.5B model call?** On 180 synthetic Chinese and English messages, a CPU cascade made 45 embedding requests, proposed 27 of 60 intended refunds correctly and made zero wrong refund proposals. It missed **33** intended refunds. Each proposed refund still needs independent approval in the interactive workbench.

Selective inference cut calls from **88 to 45** (−48.9%) and raised exact actions from **133 to 141** compared with encoding every eligible candidate. The base model is frozen. Only the lexical and embedding classifiers were trained.

![The offline lab compares lexical, selective and all-candidate inference on the same 180 messages](docs/small-model-lab.png)

## Try it locally

For the offline demo, extract the complete archive from the release and open LLMGuard.html in a modern browser. From a source checkout, use an isolated Python 3.10+ environment and run

```sh
python -m pip install .
python -m llmguard demo
python -m llmguard workbench --planner student --open
```

Open the printed `index.html` in a modern browser. The single file contains seven interactive views in Chinese. Open **小模型实验**, move the budget slider and inspect individual regressions. The report works offline. The workbench runs on loopback, accepts new text and writes synthetic trials to SQLite. Stop it with Ctrl+C. Neither path needs model files. Use only invented data.

## One message, one bounded decision

1. The host records intake and derives a typed candidate from the message. Currency uses integer cents and exact fractions. A clarification closes the original grant.
2. In `hybrid`, the parser handles clear cases. A sparse lexical classifier sees the masked sentence next. Only low-margin candidates need a mean-pooled Qwen2.5-0.5B embedding. A fitted int8 head keeps or vetoes the candidate. The model generates no text and cannot change the order or amount. Base weights are frozen.
3. The ledger checks the host grant, order revision, balance, approval and unique receipt inside a SQLite transaction. A follow-up can revoke the grant during inference. Resume uses a stored proposal without another model call.
4. Replay reconstructs transitions and compares receipts and balances. The exported audit excludes customer text. Consistency alone cannot authenticate an operator or prove the source of an inference log.

| Frozen synthetic triads | Exact actions | Correct refunds | Wrong refunds | Encoder calls |
| --- | ---: | ---: | ---: | ---: |
| Lexical only | 136/180 | 22/60 | 0 | 0 |
| All eligible candidates encoded | 133/180 | 19/60 | 0 | 88 |
| Selective 0.5B | **141/180** | **27/60** | 0 | **45** |

On the separate BANKING77 English routing task, a 36.8 MB BGE-small encoder plus an int8 head scored 2,706/3,080 top-1. This benchmark measures queue selection only. A 16-process SQLite test recorded one receipt and 799 duplicates for 800 submissions on one ticket. See [results](RESULTS.md) for protocols and limitations.

## What should we train next?

Of the 33 missed refunds, **20** reached the embedding classifier, **7** stopped at the lexical classifier and **6** stopped before classification. With routing fixed, even perfect embedding decisions could recover at most 20 of those misses. Run `python -m scripts.adaptation` to reproduce this analysis.

The [original plan](docs/small-model-adaptation.md) led to two [Qwen3 LoRA runs and a CPU comparison](docs/refund-lab.md). These used new synthetic partitions. Independent human labeling and evaluation on authorized messages remain open. The Qwen2.5 and Qwen3 cohorts differ, so their raw recall figures cannot establish an improvement between model families.

## Check the evidence

```sh
python -m llmguard samples
python -m llmguard replay --strict
python -m llmguard routing
python -m llmguard verify evidence/stress.json
python -m scripts.clarifications
python -m scripts.acceptance --stress
```

The last three commands use the source distribution. The wheel includes the fitted classifiers, traces and report assets. External model runtimes and weights are optional and distributed separately. Legacy text screening remains available as an independent interface. See [trust boundaries](SECURITY.md).
