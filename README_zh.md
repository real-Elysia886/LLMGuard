# LLMGuard · 面向小模型的本地退款 Agent

**项目目标是让小模型在有限的 CPU 和内存预算下可靠地参与 Agent 工作流。** 首个场景是中英文退款。模型只判断是否保留一笔候选退款，订单、金额、权限、审批和写入由宿主控制。

客户说“送来的伞撑不开。麻烦退回 13.20 元”，系统要判断客户是否现在申请退款、订单和金额能否唯一确定、当前授权能否执行。三件事各有独立记录。

**先看小模型实验，再做一笔合成退款。** [下载 v0.4.0](https://github.com/real-Elysia886/LLMGuard/releases/tag/v0.4.0) · [小模型专项训练计划](docs/small-model-adaptation.md) · [一页项目卡](docs/project-card.html) · [面试流程](INTERVIEW.md) · [实验结果](RESULTS.md) · [安装与复现](DEVELOPMENT.md) · [模型和数据许可](THIRD_PARTY.md) · [交接清单](HANDOFF.md)

当前版本冻结 Qwen2.5-0.5B，只训练字词和向量分类头。与所有合格候选都取向量相比，在 180 条合成消息上，调用从 88 次降至 45 次，完全匹配从 133 条增至 141 条。

![在同一批 180 条中英文合成消息上调整小模型推理预算](docs/small-model-lab.png)

## 下一步训练什么

漏掉的 33 笔退款中，20 笔被向量头否决、7 笔被字词头否决、6 笔在分类前停止。`python -m scripts.adaptation` 可以复核分布。先用独立标注数据重训分类头，随后计划对比 0.5B 编码器的 LoRA 专项微调和更小双语编码器的知识蒸馏。评价重点是在同等误提与资源约束下能否找回更多有效退款。详见 [适配路线和验收条件](docs/small-model-adaptation.md)。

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
