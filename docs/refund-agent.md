# 退款 Agent 怎样处理撤回、漏提和复核排队

**先打开完整包里的 LLMGuard-Agent.html。** 选“工单回放”看一次推理期间的撤回。切到“本地试句”，在同一笔申请后加一句“等等，机器又吐出几张，先不退。”，观察分数变化。选“高分误判”看一个分类失败的例子。浏览器只运行四分类学生，Q8 分数与工单事件均为存档回放。页面无外部依赖。请只用虚构资料。

![并发撤回与工单审计](refund-agent.png)

## 为什么先改交接

复核[上次五路对照](refund-lab.md)时，组合策略漏掉 94 笔有效请求。其中学生拦截 51 笔，Q8 否决 26 笔，转交人工 12 笔，宿主先停下 5 笔。只训练 Q8 无法覆盖大多数漏提。改进分三步进行。

1. 重新校准学生筛选阈值，测出多调用 Q8 的代价。一次消息至多一次编码，保持 Q8 权重、阈值、末句策略和执行程序不变。
2. 把申请、同条追加确认、撤回、其他拆开，训练一个独立的四分类学生。对学生和 Q8 都可能误拒的消息，各用同样数量的人工复核名额比较排序。分类只提供解释和优先级。
3. 复查建议的有效期。新工单收件后才能评分，模型返回、排入队列和打开条目时都检查宿主状态。追加一条消息会关闭未入账的旧授权，即使内容是“同意”。订单版本有变也丢弃过期观察。收据一旦提交，迟到的消息不能直接冲销。

评测设计参考了 [CheckList 的行为测试](https://aclanthology.org/2020.acl-main.442/)、[τ-bench 的会话终态核对](https://arxiv.org/abs/2406.12045) 和 [Guo 等的温度缩放](https://proceedings.mlr.press/v70/guo17a.html)。这里使用自行编写的合成对照和固定对话脚本，没有运行这些论文的基准。样本、策略和标签来自同一开发过程，不能代替独立人工标注。分区按主题分组，并按遮盖、去标点后的文本查重，仍可能有近似表达和模板偏差。

## 1　多调用 19 次，新增 9 笔正确提案

[探索记录](../evidence/refund-agent-probe.json) 看过 352 条的分数，后续只用于回归。[登记](refund-agent-goal.md) 后，在开发集 91 条可分类消息中限制调用至 30 次，先要求零误提，再最大化正确数、最小化调用。选定学生阈值 −0.168883，Q8 阈值保留 0.3463775，实际调用 28 次。该预算只约束开发集。[冻结清单](../evidence/refund-agent-lock.json) 使用新的 24 个中英文配对主题，每组 8 条。两种策略交错执行。

| 双语合成分区 | 有效 / 总数 | 组合策略 → v3 正确提案 | v3 误提 / 负例 | Q8 调用 | v3 输入 token | v3 热运行 P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 新增测试 | 96 / 192 | 31 → 40 | 0 / 96 | 47 → 66 | 1,566 | 176.65 ms |
| 探索后回归 | 176 / 352 | 82 → 97 | 0 / 176 | 108 → 135 | 2,822 | 170.40 ms |
| 历史回归 | 160 / 408 | 52 → 55 | 0 / 248 | 73 → 91 | 1,821 | 163.72 ms |

新增测试召回从 32.29% 升至 41.67%。按 24 个主题配对重采样 10,000 次，差值的 95% 区间为 +5.21 到 +14.58 个百分点。中文从 13/48 到 20/48，英文从 18/48 到 20/48。两种语言的提升不同。v3 仍漏提 56 笔，学生和 Q8 各 26 笔，转人工 3 笔，宿主拦下 1 笔。

[原始结果](../evidence/refund-agent-v3.json) 与[另一次构建上的复测](../evidence/refund-agent-repeat.json.gz) 逐条比较了 1,904 个决定，除时间外一致。双线程服务器启动和文件校验耗时 4.48 秒，服务进程峰值 762 MiB。表中时间包含本地路由及按需推理，排除服务启动、工单读写、四分类说明和人工审批。新增测试中实际走 Q8 的 66 条单独计算 P95 为 190.76 ms。

**为何不能把零误提归功于 Q8？** 这 96 条负例全部在调用前停下，全部 952 条里仅 4 条负例进入 v3 的 Q8。[事后隔离实验](../evidence/refund-agent-isolation.json) 让编码器单独看全部 192 条遮盖消息，识别 56 笔有效请求，同时错认 7 条负例，其中 5 条撤回。原路由挡住 7 条误判，也错失 16 笔编码器本可认出的请求。第二次实跑的分数与 token 数完全相同。隔离结果不参与提案或阈值选择。

## 2　四分类分数能否改善复核队列

[第一版登记](refund-intent-goal.md) 从 32 组训练消息构造 512 条对照，用另外 16 组共 128 条校准。全文对照使用字词和字符特征。候选再加入末句、语气和特征组合。四个岭回归分类头各自量化到 int8，增强版共 81,920 字节权重，JSON 另含缩放因子和元数据。它与前一轮 LoRA 恰好同为 81,920 这个数，单位和用途不同。

锁定后先测 160 条复杂表达，末句模型在 20 个名额内覆盖 19 笔漏提，原分数覆盖 16 笔且选中两条撤回。回看 192 条旧消息，末句模型以 19 比 22 落后。“其他”训练样本普遍引用了完整申请，缺少普通咨询。按[补充登记](refund-intent-revision.md)只加入 48 条来自原训练分区的负例，温度在原开发集从头选择，得到 0.19。再锁定另外 16 组共 128 条咨询对照，保持 v3 和所有预算不变。

| 复核分区 | v3 漏提 | 可排队正负例 | 名额 | 原分数 | 仅全文 | 加入末句 | 再补 48 条 | 最后仍在队外的漏提 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 新增咨询 128 条 | 49 | 47 | 16 | **15** | 6 | 11 | 14 | 35 |
| 复杂表达 160 条 | 64 | 69 | 20 | 16 | 12 | 19 | **20** | 44 |
| 旧样本 192 条 | 56 | 122 | 24 | 22 | 7 | 19 | **23** | 33 |

每个分区的额外名额为消息数的八分之一。只排序被学生或 Q8 否决的工单，已有人工转交、宿主停止和已保留提案都不占名额。原分数为最后一个模型的分数减相应阈值，两模型量纲可能不同。其余三种用申请与确认的校准分数之和排序，同分按遮盖文本排序。**表里的覆盖数只统计进入队列的真实漏提，不能加进正确提案数。** 补样后每个分区均未选中撤回，但在新增咨询集上仍少于原分数 1 笔。没有选定线上默认排序。

| 补样版四分类 | 末句 → 补样宏 F1 | 中文 / 英文宏 F1 | “其他”识别变化 | 温度缩放前 → 后 NLL | 10 箱 ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 新增咨询 | 0.696 → 0.859 | 0.872 / 0.843 | 5 → 23 / 32 | 0.949 → 0.403 | 0.065 |
| 复杂表达 | 0.753 → 0.832 | 0.849 / 0.814 | 22 → 34 / 40 | 0.963 → 0.453 | 0.031 |
| 旧样本 | 0.585 → 0.822 | 0.870 / 0.771 | 5 → 42 / 48 | 0.979 → 0.533 | 0.044 |

分类诊断覆盖全部消息，包括宿主会提前拦住的样本。下面的新增咨询集矩阵按行列出真实类别，按列列出预测。32 条其他中有 9 条误判为申请。IQZ016-t-3 只问清洗费计算方法，却得到了 95.6% 的申请分数并占用一个复核名额。旧样本 AVE019-0 则把直接申请误判成确认。删句高亮显示移除哪段原文后预测类别的原始分数下降最多，超过八段则用全文。分数也可能上升。该分析只能反映敏感性。

| 标注 ＼ 预测 | 申请 | 确认 | 撤回 | 其他 |
| --- | ---: | ---: | ---: | ---: |
| 申请 | 29 | 1 | 0 | 2 |
| 确认 | 1 | 27 | 3 | 1 |
| 撤回 | 0 | 0 | 31 | 1 |
| 其他 | 9 | 0 | 0 | 23 |

[第一版报告](../evidence/refund-intent-report.json) 和[补样报告](../evidence/refund-inquiry-report.json) 含逐条 logits、错分编号、校准指标、入队名单及两次 CPU 实跑文件的摘要。“香薰蜡片碎了两块”中的数量会被解析为第二笔金额。评测冻结前改用“两片”，[原句及三条宿主决定](../evidence/refund-intent-quantity.json) 单独固定为回归，未修改默认解析器。

![浏览器运行补样学生并高亮输入片段](refund-student.png)

## 3　工单状态比模型建议更晚变化

[26 条中英对话](../evidence/refund-agent-dialogues.json) 用两条合成请求和已记录的 Q8 分数，逐步重演 13 种流程、140 个步骤。宿主独立模拟追问重签、审批拒绝、重复请求与恢复。预期有 6 张收据，均逐笔核对。另做[双连接真实推理](../evidence/refund-agent-race.json)，中文撤回在 6.84 ms 生效，Q8 于 165.16 ms 返回。英文分别为 7.86 和 125.04 ms。两笔都丢弃迟到的保留建议，重试不能提交。

[队列集成验收](refund-inbox-goal.md) 再次实跑上面 480 张合成工单。对同一订单的不同表达分别发放测试工单。宿主在 SQLite 中收件，用第二个连接让每批原队列的首尾工单失效。6 个失效条目都不能再次打开，6 个空位由剩余最高分递补，零次追加推理、零张收据。复核代码只读状态，只有测试宿主登记及追加消息。下面是[实测结果](../evidence/refund-inbox.json)，可在“复核队列”展开排队后的撤回说明。

| 消息数 | Q8 调用 | 每笔观察 P95 | 刷新队列耗时 | 失效 → 递补 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 24 | 181.49 ms | 3.10 ms | 2 → 2 |
| 160 | 30 | 188.97 ms | 3.03 ms | 2 → 2 |
| 192 | 66 | 202.03 ms | 8.56 ms | 2 → 2 |

每笔观察时间包含工单快照、分流、按需编码、分类和解释，排除服务就绪的 2.95 秒、宿主收件写入和人工操作。每批只测一次刷新。队列仅在单个会话内使用，打开条目后状态仍可能改变，不能据此执行。持久化、多消费者及跨系统一致性尚未验证。

## 如何复核

从完整包的 source 或仓库根目录执行。离线核验只需基本 Python 环境和项目运行依赖。构建页面会先重算结果，需要数十秒，输出路径必须未被占用。

```powershell
python -m pip install .
python -m scripts.refund_agent_check
python -m scripts.refund_intent_eval
python -m scripts.refund_inquiries
python -m scripts.refund_inbox_check
python -m scripts.refund_agent_report -o output/demo-agent.html
```

可选的浏览器验收使用已安装的 Edge。检查 6 种宽度、全部工单步骤和路由决定、480 条队列记录、无网络请求。浏览器直接计算 560 条训练、128 条校准、480 条评测及 5 条额外输入，和 Python 比较遮盖、分类、logits、四类分数及删句片段，数值容差 1e-7。仅验证这些输入，浏览器试句会拒绝含额外数字、多个订单或多笔金额的文本，未承诺覆盖所有 Unicode 写法。

```powershell
python -m pip install ".[browser]"
python -m scripts.refund_agent_browser output/demo-agent.html --channel msedge
```

### 重新拟合学生

无需下载基座。两次拟合均用 NumPy 2.2.6，在本机重新生成的两个 JSON 各与对应的存档逐字节一致。其他数值库、平台和版本可能产生差异。

```powershell
python -m pip install numpy==2.2.6
New-Item -ItemType Directory reports/refit-example
python -m scripts.refund_intent --output reports/refit-example/intent.json
python -m scripts.refund_inquiries train --model reports/refit-example/inquiry.json
Get-FileHash reports/refit-example/*.json,evidence/refund-intent-model.json,evidence/refund-inquiry-model.json
```

### 运行本地 Q8

按[部署说明](refund-lab.md)准备已锁定的 CPU 目录、分词器和 llama.cpp。只读预览默认不启动 Q8，给出 `--review` 后按需调用。真实的工单状态需要由宿主读取，CLI 中的状态参数只模拟流程。最后一条在分词前停止，可直接用基本环境运行。

```powershell
python -m scripts.refund_preview --mode agent-v3 --explain '请给AVZ004 退回16元刺绣加急费，店里只做了普通单。'
python -m scripts.refund_preview --mode agent-v3 --explain --review '请将SNZ007 里面多付的洗衣费16元原路退回。'
python -m scripts.refund_preview --mode agent-v3 --phase approved_pending_commit --follow-up --explain '我同意。'
```

第一条中原路由停止，四分类建议参加额外排序。第二条保留候选，仍需审批。第三条不输出分类或依据。若未安装分词器或缺少模型，可直接在离线页的“本地试句”运行学生。网页不会启动 Q8 或写数据库。

以下命令重新执行相同配置，使用新目录，保留所有原始记录。可分别用 `--cpu`、`--base`、`--server` 指定已锁定文件。新测量是对原实验的一次重复。下面的命令不会把新结果写入既有报告。若服务器、模型、分词器、拟合头或参考摘要不一致，检查会中止。不要改写旧清单以通过检查。

```powershell
New-Item -ItemType Directory reports/agent-live
python -m scripts.refund_agent_eval evaluate --raw-dir reports/agent-live --output reports/agent-live/pair.json
python -m scripts.refund_agent_check --collect reports/agent-live/pair.json --archive reports/agent-live/repeat.json.gz
python -m scripts.refund_agent_isolation --measure --output reports/agent-live/isolated.json
python -m scripts.refund_agent_race --measure --output reports/agent-live/overlap.json
python -m scripts.refund_intent_eval measure --trial reports/agent-live/complex.json
python -m scripts.refund_inquiries measure --trial reports/agent-live/inquiries.json
python -m scripts.refund_inbox_check --measure --output reports/agent-live/inbox.json
```

源码历史中，v3 的登记、冻结与首轮记录是 `4446b00 → 081e3e9 → da5ccc9`。四分类是 `240ffd4 → 8c2365c → 96c32c8`。补样是 `0c5fba6 → 5717997 → 3ddbdc7`。队列集成是 `a5bc8fc → 8aa9984 → c24546a`。离线复核不依赖远端提交。历史证据只能说明记录内部一致，不能认证操作者或证明线上安全率。
