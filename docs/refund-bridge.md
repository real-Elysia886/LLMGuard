# 第十七轮 · 把被挡住的原话安全送入澄清

本轮从第十六轮的失败记录出发。`context_guard` 仍挡住 313 条真实退款申请，其中有些原话已经同时包含故障和完整退款申请，只是上游分句或部件检查没有把它交给小模型。目标是提高陌生句式的可达性，同时保持模型只能触发固定 `intent` 澄清，不能生成退款提案、修改金额或写入收据。

## 设计

- `scripts/refund_bridge_agent.py` 复用冻结的 `SequenceAgent`、订单快照、目录表、账本检查和并发版本检查。
- `request_prefix` 只在脱敏文本中同时找到订单、金额和退款词时截出故障前缀。选择第一个完整申请边界，避免把前面的申请句误当成故障。
- 宿主硬否决继续保留。附带操作、额外任务、竞争意图、撤回、改额、历史冲突、目录变化和模型异常都不能进入桥接。
- `possible_instruction`、`unknown_part`、`ambiguous_negation` 是有限的软持有状态。它们只有在完整句向量分数达到冻结门槛再加 0.05 时才允许进入固定澄清。这个入口没有提案通道。
- Agent 只调用一次既有 Q8 读出，成功结果只写 `intent` 问题。桥接失败返回 `review/model_failure`，与既有 Agent 保持相同的安全方向。

## 冻结盲测

证据文件为 `evidence/sequence/bridge-live.json.gz`，包含 1,403 条先前被 `context_guard` 拦下的脱敏向量。`evidence/sequence/bridge-model.json` 是独立路径导出的 Q8 兼容桥接头。`scripts/refund_bridge_eval.py` 会重算宿主范围、模型分数和最终路由，并将逐条结果写入 `evidence/sequence/bridge-report.json`。

```powershell
python -m scripts.refund_bridge_eval
python -m pytest -q llmguard/tests/test_refund_bridge.py
```

当前冻结结果如下。

| 项目 | 数值 |
|---|---:|
| 盲测条目 | 1,403 |
| 有效退款申请 | 313 |
| 宿主允许进入硬门或软门 | 711 |
| 固定澄清 | 8 |
| 其中正确 | 8 |
| 误问 | 0 |
| 提案或收据 | 0 |

中英文分别为中文 7 条、英文 1 条。其余 305 条正例仍保守转人工或被上游范围检查挡下。这个结果只证明在冻结合成盲测上的安全路由，不代表生产准确率，也没有改变默认 Agent 的提案、审批和入账边界。

## 失败保留与下一步

本轮没有删除第十六轮的四条误问和 313 条上下文遗漏。`live.json.gz`、`bridge-live.json.gz` 和 `bridge-report.json` 均保留逐条证据，报告中的 `false_accepts` 必须为空。下一轮优先收集“完整故障 + 退款尾句”的新业务族，使用按业务分组的开发/盲测拆分重新校准软门，不能在同一盲测上调阈值。

