# 第十九轮 · 小模型与宿主的双重协作

[第十八轮方案](refund-focus-plan.md)保持冻结。本轮只新增一个 opt-in 研究入口 `scripts/refund_dual.py`，默认 Agent、审批、账本和固定 intent 表单都没有替换。它针对两个已观察到的边界做了改进。

1. 对宿主判为 `incomplete_request`、但仍有同订单故障和完整金额申请的消息，重新核对字符、部件目录和金额模板后才补一次 Q8。订单、金额、授权和来源仍由宿主绑定。
2. 对已有一次 Q8 读取的建议，复用同一份读出，同时检查前向 GRU 的操作峰值。峰值达到第十八轮开发阶段使用的 1.0 阈值时转人工。小模型只能产生分数和证据，不能指定订单、金额或写账本。

## 新业务首测

首测沿用第十八轮已经冻结的 3,040 条消息，包含中文和英文各 240 条完整申请及各 1,280 条反例。它不是新盲测，作用是检验实现和安全回归。原 `focus` 路由和 `dual` 路由观察相同工单、相同 Q8 权重和相同回放向量。

| 指标 | `focus` 冻结路由 | `dual` 第二版 | 变化 |
| --- | ---: | ---: | ---: |
| 正确澄清请求 | 103 | 141 | +38 |
| 中文正确澄清 | 56 | 77 | +21 |
| 英文正确澄清 | 47 | 64 | +17 |
| 负例误问 | 1 | 0 | −1 |
| 正确提案 | 3 | 3 | 0 |
| Q8 调用 | 732 | 785 | +53 |
| Q8 token | 18,576 | 20,003 | +1,427 |

Dual 新增的 53 次调用全部来自原路由未调用模型的完整申请扩展。每条消息最多读取一次，所有调用都绑定消息、token、offset 和向量摘要。停止和丢弃决定与原路由逐条一致。`focus-fresh-dual-v1.json.gz` 保留了第一版 0.0 操作峰值门槛的全量失败对照。它有 137 条正确澄清和 0 条误问，说明第二版的 1.0 门槛带来 4 条额外正确澄清，同时继续通过这批盲测回归。

### 外部表达单独核对

`focus-fresh-dual-report.json.gz` 将同一回放拆成 2,080 条主测消息和 960 条来自未参与拟合的外部表达。外部子集全部是反例，中文 480、英文 480。两种语言均为 0 条误问、0 条误提，且相对旧路由的误问增量为 0。这个结果只支持本批外部表达上的安全回归，不能代表完整申请的召回率。

主测中的 480 条正例来自五个未参与拟合的业务族。Dual 与旧路由的正确澄清数按业务族分别为无障碍 48→58、运动 20→21、展示 37→40、餐饮 36→63、活动 33→55。每个业务族的中英文子集都没有回退，原始分语言数保存在报告的 `positive_families` 字段。

这批数据仍不能证明稳定的跨业务收益。它没有真实客户标注，所有订单和金额都是合成的。漏提仍然很多，正确澄清也不是退款成功。

## 宿主安全回归

`scripts/refund_dual_host.py --save` 使用两张独立 SQLite 连接，针对中英文各一条冻结恢复用例，覆盖模型不可用、超时、空读出、14 种恶意读出变形，以及 17 种分词后、推理后和写表单前的撤回、订单或目录变化。第二版的结果保存在 `evidence/sequence/focus-dual-host.json.gz`。每类分别有 3、14、17 个结果，迟到建议均被丢弃或转人工，重试不追加模型调用，也不产生收据。

## 复现

以下命令只读复核已有证据，不需要模型权重。

```powershell
python -m pytest -q llmguard/tests/test_refund_dual.py
python -m scripts.refund_dual_host
python -m scripts.refund_dual_check
python -m scripts.refund_dual_eval --help
```

需要重跑 53 条新增 Q8 读取时，准备与第十八轮相同的本地 CPU、tokenizer 和 `llama-server.exe`，使用新的输出路径。

```powershell
python -m scripts.refund_dual_eval --save --output evidence/sequence/focus-fresh-dual-repeat.json.gz
```

源码回放默认使用离线 `focus` 证据。`focus-fresh-dual-v1.json.gz`、`focus-fresh-dual.json.gz`、`focus-dual-host-v1.json.gz` 和 `focus-dual-host.json.gz` 均保留，方便面试时展示阈值放宽前后的取舍。
