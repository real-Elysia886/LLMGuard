# LLMGuard · 面向小模型的本地退款 Agent

**研究问题**　在极窄的退款场景里，约 6 亿参数的编码器经过特化训练，能承担哪些多轮判断？[十轮总结](docs/research-summary.md)给出训练样本、LoRA、工具合同、未见业务和与 7B 的同题对照。[第九轮](docs/refund-v9-results.md)拆分换样本与继续微调的效果。[第十轮](docs/refund-v10-results.md)在 12 种新业务上按完整工单现场计时。通用 7B 和共享专项 0.6B 正确处理 237/252 与 231/252，七分支整组通过 24/36 与 25/36。共享模型未达研究标准。[追加诊断](docs/refund-v10-direct.md)中，基座旧头、新头和短答 LoRA 的正确数为 72、133 和 135，分母都是 144 句。

安装基础依赖后，执行 `python -m scripts.refund_v10_cases`，打开 `output/amount-v10/v10.html`，或执行 `python -m scripts.refund_v10_demo --example P00-zh`。档案回放不需要权重。新输入、重训和完整核验见[复算说明](docs/refund-clarify-replay.md)。以下保留工作台与早期研究入口。

**项目目标是让小模型在有限的 CPU 和内存预算下可靠地参与 Agent 工作流。** 首个场景是中英文退款。模型判断是否保留一笔候选退款，并给出人工复核优先级。订单、金额、权限、审批和写入由宿主控制。

客户说“送来的伞撑不开。麻烦退回 13.20 元”，系统要判断客户是否现在申请退款、订单和金额能否唯一确定、当前授权能否执行。三件事各有独立记录。

**先看小模型实验，再做一笔合成退款。** [下载 v0.4.0](https://github.com/real-Elysia886/LLMGuard/releases/tag/v0.4.0) · [小模型专项训练计划](docs/small-model-adaptation.md) · [一页项目卡](docs/project-card.html) · [面试流程](INTERVIEW.md) · [实验结果](RESULTS.md) · [安装与复现](DEVELOPMENT.md) · [模型和数据许可](THIRD_PARTY.md) · [交接清单](HANDOFF.md)

## 杯壁一敲就碎，应该追问吗？

运行 `python -m scripts.refund_spec_report` 并打开 `output/LLMGuard-Spec.html`，对比展览用耐摔杯和魔术道具。相同脱敏句对应同一份模型判断，宿主按独立的部件规格决定是否转人工。切换到到货损坏，再模拟缺少规格，观察两张工单的变化。[商品规格实验](docs/refund-spec.md)列出了原始失败、独立复测和遗漏的中文样本。

## 客户是在申请退款，还是感谢已退款？

在源码根目录运行 `python -m scripts.refund_repair_report`，打开 `output/LLMGuard-Review.html`。在“已退款复核”搜索 AUZ002，然后去“新业务留出”查看拦下的误问和丢失的正例。新筛查消除了留出集的 12 次误问，也漏掉 4 条有效中文申请。保留只读研究，默认 Agent 和审批入账流程不变。[修复与复验](docs/refund-repair.md)中列出了每轮的失败、分支覆盖和复现命令。

## 同一笔竹篱订单，换句话会怎样？

在已安装的源码根目录运行 `python -m scripts.refund_sequence_report`，打开 **`output/LLMGuard-Sequence.html`**。先看“竹条风一吹就整排脱落”，再点“普通属性”和“追加短句”。用“并发撤回”查看另一连接在模型返回前修改订单，宿主如何丢弃迟到的建议。

[第十六轮](docs/refund-sequence.md)给特化 Q8 加上双向 GRU，宿主圈定本单故障，模型检查完整分句和每个位置。60 项新合成业务上，正确澄清建议从 194 增至 224，误问从 9 降至 4。两版调用次数相同。1,920 条有效申请仍漏 1,683 条，按业务重采样的净变化区间包含零。未达上线条件，研究演示只读。

## 陌生业务中，该不该请本人重新说明？

在源码根目录运行 `python -m scripts.refund_compare_report`，打开 `output/LLMGuard-Spans.html`。从“最细一档还全是大颗粒”开始。宿主检查身份来源、工单与金额，划出故障原文。模型同时考虑故障和完整申请。只在前面加“结晶池”，它就犯了一次有代价的误问。切换撤回、简短肯定和重新授权，检查三种结果。

[第 13 轮首测](docs/refund-span.md)采用 48 个新合成业务。768 条有效申请中，正确澄清从 102 增至 198，正确提案保持 18 条，尚有 552 条遗漏。1,536 条主测负例和 2,570 条外部负例各有 2 和 3 次误问，两组均无误提。保留失败和全部对照。研究分支只读，默认 Agent、审批和账本不变。

## 模型还在计算，客户已经撤回

完整研究包里双击 **LLMGuard-Agent.html**。从本地源码运行时，先安装项目，再执行 `python -m scripts.refund_agent_report`，打开 `output/LLMGuard-Agent.html`。四页都可离线使用。上方 v0.4.0 下载只包含早期工作台。

1. **工单回放**。另一条 SQLite 连接在 6.8 ms 时完成撤回。Q8 在 165.2 ms 时返回保留建议。旧授权已经失效，重试也没有收据。
2. **路由对照**。在新增的 192 条双语合成消息上，正确提案从 31/96 到 40/96，多调用 19 次 Q8。96 条负例全在调用前停下。单独运行 Q8 会错认其中 7 条。
3. **复核队列**。另测 128 条咨询对照，补样后的学生在 16 个名额中覆盖 14 笔漏提，比原分数少 1 笔。另两组回归则更好。可以回放排队后的撤回和递补，复核不会产生新提案。
4. **本地试句**。浏览器用 80 KiB 的 int8 权重实时运行四分类学生。试着让客户改口，或检查一次高分误判。页面里的 Q8 结果和账本事件来自回放。

想现场抽查，可以在“复核队列”点“保留提案”，任选一条后点“查看这条消息的工单”。71 笔保留项各走 13 种独立流程，另 409 条分别在送审前停止。1,332 个场景共 5,788 步，使用存档分数和模拟审批，均可以追到对应账本。

[训练、分区、原始失败和复现](docs/refund-agent.md) · [投递与现场路线](INTERVIEW.md)

![客户在模型推理期间撤回](docs/refund-agent.png)

## 早期的五种 Q8 分流策略

[Qwen3 专项实验与复现](docs/refund-lab.md) 用两轮 LoRA、双线程 Q8_0 和五种分流策略回答这个问题。在 32 组新双语合成测试上，组合策略比保守策略多识别 21 笔，**40/128 → 61/128**。加上 12 组压力场景，调用从 78 增至 108 次，176 条负例未观察到误提，仍漏掉 94 笔有效请求。原 Q8 路径调用 152 次，误提 5 笔。

从这份源码根目录执行 `python -m scripts.refund_report`，打开 `output/LLMGuard-Q8.html`。可离线查看 352 条消息的 1,760 个决定，不需要权重或 GPU。此页只读，工作台和账本独立运行。上方 v0.4.0 下载对应下面的旧版工作台。

![双语消息的五路对照与漏提分布](docs/refund-lab.png)

## v0.4.0 工作台

工作台冻结 Qwen2.5-0.5B，只训练字词和向量分类头。与所有合格候选都取向量相比，在 180 条合成消息上，调用从 88 次降至 45 次，完全匹配从 133 条增至 141 条。

![在同一批 180 条中英文合成消息上调整小模型推理预算](docs/small-model-lab.png)

## 下一步训练什么

旧实验的 33 笔漏提中，20 笔被向量头否决、7 笔被字词头否决、6 笔在分类前停止。`python -m scripts.adaptation` 可复核分布。新实验在另一套语料上检验了 LoRA、蒸馏和分流，不能用两套语料直接比较模型胜负。下一步需要经授权的独立人工标注，重点检查漏掉的 51 笔学生筛选错误所代表的表达方式。详见 [原始路线](docs/small-model-adaptation.md)。

## 无需模型的演示

先下载并解压完整交付包，再用新版 Edge、Chrome、Firefox 或 Safari 双击其中的 `LLMGuard.html`。页面内置数据，不发送网络请求。点击“小模型实验”，切换“仅用字词”“发布版”“全部候选用向量”，展开“改错”查看被漏掉的请求。预算模拟只改变上方卡片。同题对照表记录实际运行结果。选择“规则筛选后全保留”，再切换自动处理上限，观察旧授权对误入账的影响。

如果从源码开始，请在 Python 3.10 以上的独立环境运行以下命令。每次生成报告会打印新路径。

```powershell
python -m pip install .
python -m scripts.acceptance
python -m llmguard demo
python -m llmguard workbench --planner student --open
```

工作台只监听本机。在“缺金额，试试追问”预设下开始演练，输入“R601 请退我 12 元。”，在独立授权框填写 12。新工单生成后先批准再提交，重发同一笔退款。100 元余额应剩 88 元，收据仍为 1 张。下载 JSON 后可用页面给出的命令重新核账。Ctrl+C 关闭服务。请只使用虚构信息。

## 实际调用小模型

```powershell
$server = 'reports/local-model/runtime/llama-server.exe'
$qwen = 'reports/local-model/qwen2.5-0.5b-instruct-q4_k_m.gguf'
python -m llmguard agent --planner hybrid --server $server --weights $qwen --request 'GJ430 送来的伞撑不开。麻烦退回 13.20 元。'
python -m llmguard workbench --planner hybrid --server $server --weights $qwen --open
```

路径对应开发机的本地文件。其他环境请按 [来源与摘要](THIRD_PARTY.md) 准备文件。工作台常驻模型，单条 CLI 按需启动。`student` 只用字词，`linear` 对所有合格候选提取向量，`hybrid` 按需调用。为保留旧调用方式，省略 `--planner` 仍使用历史 `focus` 方案。

## 代码导读

| 问题 | 入口 | 可核对的行为 |
| --- | --- | --- |
| 金额从哪里来 | [selection.py](llmguard/selection.py)、[utterance.py](llmguard/utterance.py) | 解析订单、元角分和数量，拒绝不确定的金额，向量头只做保留或否决 |
| 何时值得调用模型 | [fit_utterance.py](scripts/fit_utterance.py)、[budget.py](llmguard/budget.py) | 用校准集选择阈值，按同一原文回放预算变化 |
| 如何撤回和恢复 | [agent.py](llmguard/agent.py)、[dialogue.py](llmguard/dialogue.py) | 先记录收件再推理，追问关闭旧授权，按持久化草案恢复 |
| 谁能写入 | [guard.py](llmguard/guard.py)、[ledger.py](llmguard/ledger.py) | 宿主签发准确金额，人工审批绑定版本，唯一收据和余额在同一事务提交 |
| 如何复核 | [audit.py](llmguard/audit.py)、[drill.py](llmguard/drill.py) | 从开账状态和事件重建，实际终止测试进程并恢复 |
| 哪些结果能外推 | [contrast.py](llmguard/contrast.py)、[benchmark.py](llmguard/benchmark.py) | 自建退款任务与公开英文分流分开计分 |

冻结退款集每种意图各 60 条。混合路径答对 141/180，调用 45 次，相比全候选向量对照减少 48.9% 调用，多答对 8 条。退款仅识别 27/60，漏掉 33 条。本次未观察到错误退款提议，不能承诺未来零错误。未微调底模。工作台只操作合成账本，没有接入真实支付、客户身份核验或线上客服系统。
