# LLMGuard 交接手册

从源码目录执行 `python -m scripts.refund_verify --full` 可离线复算工单。另装研究依赖后，执行 `python -m scripts.refund_verify --refit` 可从归档特征重新拟合八组分类头。第七轮的系数对线性代数线程数敏感，统一入口固定子进程线程数，详见[复算说明](docs/refund-clarify-replay.md)。

[首问和短答的交叉回放](docs/refund-v10-cross.md)解释同一批题上为何现场工单和短答单测排序不同。用 `python -m scripts.refund_v10_cross export` 导出逐笔证据。这些组合没有新增现场计时。

先打开第十轮的 `amount-v10/v10.html`。源码检出可运行 `python -m scripts.refund_v10_cases`，页面位于 `output/amount-v10/`。切换到通用 7B，勾选共同读到的短答与动作差异，对照英文选定、中文上限和犹豫。再从[完整结果](docs/refund-v10-results.md)查看没有进入短答判定的工单。第九轮的 [同样本预算对照](docs/refund-v9-results.md)单列训练数据和微调的作用。只读档案、实际推理和模拟支付的范围见[复现指南](docs/refund-clarify-replay.md)。

Agent 工单与复核队列研究版 · 内含 0.4.0 工作台 · 适用于 Agent 工程面试与实验复现

**限定领域小模型实验**　先看[研究总结](docs/research-summary.md)与[复算说明](docs/refund-clarify-replay.md)。在源码根目录运行 `python -m scripts.refund_clarify_cases`，打开 `output/LLMGuard-Research.html`，可切换首轮追问、请求来源、金额短答、指代与完整对话。所有任务使用合成案例。模型不具备直接支付权限。见[修复与限制](docs/refund-next-status.md)。

**历史修复版**　完整解压 `LLMGuard-Verified.zip`，打开 `LLMGuard-Spec.html`。先对比相同脱敏句和不同商品，再点“查看漏问”。[复测与复现](docs/refund-spec.md)说明了哪些结论依赖人工定义的规格。投递可使用独立的 `LLMGuard-Showcase.zip`，解压后打开 `index.html`。此前的 Dual v6 仅留作历史对照。

<!-- begin: product-controls -->
在 192 条双语合成消息中，宿主按订单和部件核对商品规格，72 条反例中的误问从 21 次降至 0 次，正确澄清保持 109/120，Q8 调用保持 160 次。两款商品共享脱敏句，判据依赖人工提供的商品规格。该实验仅覆盖特定破裂场景，未接入默认 Agent。
<!-- end: product-controls -->

打开 `LLMGuard-Review.html` 可复核已退款致谢和新业务留出。源码生成命令为 `python -m scripts.refund_repair_report`。

<!-- begin: refund-review -->
在 512 条复核消息上，把明确误问从 2 次降到 0 次，正确澄清维持在 12/128。另取 1,480 条合成消息验证故障筛查，1,240 条明确反例中的误问从 12 次降至 0 次，200 条正例中的正确澄清从 32 次降至 28 次。留出集实际读取 480 次，提案 0 次。中文保留率及反例覆盖未达标，研究路由未接入默认 Agent。
<!-- end: refund-review -->

[修复清单、模型环境和逐轮复验](docs/refund-repair.md) · [第 18 轮失败](docs/refund-focus.md) · [第 19 轮重算](docs/refund-dual.md) · [新业务验收约定](docs/refund-field-plan.md)

[限定小领域研究成果总结](docs/research-summary.md) · [当前修复状态](docs/refund-repair-status.md) · [下一版开发计划](docs/refund-next-plan.md)

**第十六轮入口**　从源码运行 `python -m scripts.refund_sequence_report`，打开 `output/LLMGuard-Sequence.html`，或直接打开完整交接包中的同名页面。对比 SQZ019-0、SQZ019-14 和 SQZ019-28。按[复核说明](docs/refund-sequence.md)分别重算模型、工单和并发结果。两个验收条件未过，保留研究分支，禁止将澄清建议计为退款。以下为此前的分段实验。

**离线复验**　在已安装基础依赖的源码根目录运行 `python -m scripts.refund_verify`。加 `--full` 后还会逐条重放新旧业务并检查实际工单。退出成功仅表示实验和存档相符，未通过的研究门槛仍保留。

**也可打开 `LLMGuard-Spans.html`，看海盐研磨和只改一个名词的误问，再检查谁能发问、审批和入账。** [首测限制与复核](docs/refund-span.md) · [专项实验与逐条证据](docs/refund-agent.md) · [投递文案与 90 秒操作](INTERVIEW.md) · [历史实验](RESULTS.md) · [完整复现命令](DEVELOPMENT.md) · [模型和数据许可](THIRD_PARTY.md)

## 交付了什么

| 位置 | 内容与使用方式 |
| --- | --- |
| `LLMGuard-Verified.zip` | 完整包。先整体解压，打开 `START_HERE.md`。下列路径相对解压后的交付目录。 |
| `LLMGuard-Spec.html` | 相同文字在 12 组中英双语商品上的 96 对实测，含缺失规格和 11 条中文漏问。 |
| `LLMGuard-Review.html` | 修复前后对照、历史 Focus 与 Dual、独立业务和分支实到数量。支持查原文和工单编号。 |
| `LLMGuard-Sequence.html` | 第 16 轮的 8,424 条历史建议、四个误问、审批和并发撤回。 |
| `LLMGuard-Spans.html` | 第 10 至 13 轮共 11,870 条消息，23,740 次实测决定，20,088 个模拟分支，80 条双连接并发记录。只读回放入口。 |
| `LLMGuard-Agent.html` | 回放 26 段工单对话、1,904 条路由决定和 480 张工单。复核页可逐条追溯到 1,332 个脚本场景的状态和账本。可实时运行内置四分类学生，回放的 Q8 分数不用于新输入。 |
| `LLMGuard-Q8.html` | 双语只读回放，切换 352 条合成消息和五种策略。无网络、无权重、无工具调用。 |
| `LLMGuard.pdf` 和 `LLMGuard.html` | 一页中文项目卡和单文件离线实验室。后者支持预算、同题比较、并发退款、审批和故障演练。输入新消息和中途撤回请用工作台。 |
| `llmguard-0.4.0-py3-none-any.whl` | Python 安装包，内含分类头、前端和回放材料。运行依赖为 Click 与 Requests。 |
| `acceptance/` | 本次构建的验收汇总 `acceptance.json` 和可核账的合成订单 `audit.json`。 |
| `source/` | 完整的交付源码、测试、脚本、文档和精选证据。本手册在此处。可编辑的项目卡在 [docs/project-card.html](docs/project-card.html)。 |
| `SHA256SUMS.txt` | 包内各文件的相对路径和 SHA-256，清单自身除外。 |

开发机的 `output/` 还保留同名展开目录、单独的 `LLMGuard-Verified-source.zip` 和两个 ZIP 共用的 `LLMGuard-Verified.sha256`。纯源码包与完整包内的 `source/` 等价。检查副本时，请先从可信来源取得摘要。文件校验只能说明内容一致，不能证明操作者身份或实验发生时间。

两个 ZIP 放在同一目录时，可以在源码根目录运行 `python -m scripts.bundle --verify 路径/LLMGuard-Verified.zip --source 路径/LLMGuard-Verified-source.zip`，校验完整包内的摘要清单，再比较两包源码的相对路径和每个文件的内容。

## 五分钟接手

只需现场演示时可用轻量包。生成方式为在源码根目录运行 `python -m scripts.refund_showcase --release 完整包解压根目录 --output output/LLMGuard-Showcase`，输入目录需含一页 PDF。输出包含首页、四个离线网页、项目卡、许可文本和校验清单。若文件已存在，请改用新名称。

### 先用安装包核账

以下 PowerShell 命令在解压后的完整包根目录执行。使用独立环境可避免导入开发机的工作区。安装依赖可能需要联网，后续步骤无需模型或外网。

```powershell
python -m venv .venv
$py = '.venv/Scripts/python.exe'
& $py -m pip install ./llmguard-0.4.0-py3-none-any.whl
& $py -m llmguard --version
& $py -m llmguard samples
& $py -m llmguard replay --strict
& $py -m llmguard verify acceptance/audit.json
& $py -m llmguard verify source/evidence/stress.json
& $py -m llmguard workbench --planner student --port 18763 --directory reports/workbench --open
```

预期看到版本 0.4.0、155 次内置运行验证成功、24 个案例中 64 个标注裁决无偏差。工作台只监听本机。选择“缺金额，试试追问”，答复“R601 请退我 12 元。”，在宿主授权框独立填写 12，批准后再提交。重发后余额仍为 88 元，只有一张收据。Ctrl+C 结束服务。

### 再从源码重做验收

在完整包根目录可先执行 `.venv/Scripts/Activate.ps1`，再执行 `Set-Location source`。纯源码包可直接进入项目根目录。使用 Python 3.10 至 3.13 和独立环境。

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
python -m scripts.refund_metrics
python -m scripts.refund_review
python -m scripts.refund_trial
python -m scripts.refund_recheck
python -m scripts.refund_agent_report -o reports/handoff-agent.html
python -m scripts.refund_inbox_check
python -m scripts.refund_host_replay
python -m scripts.acceptance --stress -o reports/handoff-01
python -m llmguard verify reports/handoff-01/audit.json
python -m scripts.clarifications
```

请保持输出路径未被占用。验收会独立启动 CLI 进程，重走收件、追问、重签、审批、恢复和重发，重新进行 16 进程竞争与两次进程终止测试。工作台阻塞期间撤回、移动端排版和浏览器导出另由 [浏览器验收](scripts/browser_check.py) 覆盖。开发中另测过模型重载和缓存重训，见 [实验记录](RESULTS.md)。本机 Windows 验收不代表远端 Linux CI 已执行。

## 接手时要守住的行为

| 环节 | 阅读入口 | 约束 |
| --- | --- | --- |
| 收件和提议 | [agent.py](llmguard/agent.py)、[dialogue.py](llmguard/dialogue.py) | 先提交收件再推理。规划器看不到宿主的授权金额、余额或答案。一张授权只对应一条消息。 |
| 小模型 | [utterance.py](llmguard/utterance.py)、[fit_utterance.py](scripts/fit_utterance.py)、[budget.py](llmguard/budget.py) | 宿主提取唯一候选并遮盖订单与金额。模型只能保留或否决。`student` 离线，`linear` 编码所有合格候选，`hybrid` 按需编码。省略参数仍采用早期 `focus`。 |
| 授权和入账 | [guard.py](llmguard/guard.py)、[ledger.py](llmguard/ledger.py) | 整数分。核对订单、授权、余额和版本。自然语言退款须人工审批。收据按工单唯一，收据和余额同事务提交。 |
| 中断和撤回 | [workbench.py](llmguard/workbench.py)、[drill.py](llmguard/drill.py) | 推理期间不持有写锁。撤回先提交则关闭旧授权，入账先提交则保留收据并记录迟到消息。澄清时只能同订单、不增额地重签，旧审批不会继承。 |
| 回放与证据 | [audit.py](llmguard/audit.py)、[verify.py](llmguard/verify.py)、[samples.py](llmguard/samples.py) | 对照开账状态、事件、收据和余额。不要手工改账本、冻结记录或基准答案来消除差异。 |
| 复核队列 | [refund_advice.py](scripts/refund_advice.py)、[refund_inbox.py](scripts/refund_inbox.py) | 一次收件最多调用一次 Q8。只对未保留的学生或编码器决定排序。按最新快照重新检查，打开条目也不获得执行权限。 |
| 公开分流 | [benchmark.py](llmguard/benchmark.py)、[banking_fit.py](scripts/banking_fit.py) | BANKING77 只评估英文队列选择，与退款执行分开报告。 |

## 重启、重试与故障排查

- 工作台每轮在 `--directory` 下独立创建一个 SQLite 文件。保留完整浏览器地址中的 `#` 后缀。重启时使用同一目录和端口，再打开原地址。使用随机端口时将后缀带到新地址。数据库与演练链接只留在本机。
- 通过 CLI 操作时，已有持久化草案的传输重试使用 `python -m llmguard agent --db <数据库> --ticket <工单> --resume`。不要再次附原文或模型。订单版本变化后可加 `--refresh` 重新读取，按新版本重新审批。中断在草案持久化之前时应先核账，不能假设已有可提交动作。
- 查看故障时先下载审计 JSON，运行 `python -m llmguard verify <文件>`。用于重放的记录不含客户原文。账本一致性有疑问时应保留原文件并停止在该副本上继续提交。独立新演练使用新目录。
- `hybrid` 真实推理需要对应散列的 Qwen2.5-0.5B Q4_K_M 和 llama.cpp。不要用同名不同量化文件代替。安装失败或没有模型时可用 `student` 走通执行流程，用离线报告查看已有模型轨迹。分类头训练不改动底模权重。

## 哪些数字可复核

- [分段实验](docs/refund-span.md)单独说明两处未达标的首测门槛。按 `de70f2d → dad9d8b → 9e20816 → f8fa090` 追踪立项、方法、试题和实测。只读命令行 `python -m scripts.refund_compare --study 13 --case SPZ001-11` 重现误问，在末尾添加 `--state withdrawn` 复查旧结果失效。模型读出及完整对照都在 `evidence/span/` 与 `evidence/compare/v4/`。

- [v3 与复核队列](docs/refund-agent.md) 将新分区、回归和事后诊断分开保存。v3 新增测试识别 40/96，仍漏 56 笔。补样版队列另测 128 条，16 个名额覆盖 14 笔漏提，比原分数少 1 笔。优先用新标注验证这一差异。没有真实人工复核结果，入队不能计为退款成功。
- Qwen3 两轮的原始实验和 CPU 对照在 `source/evidence/refund-*`。第二轮验收结果应为 False，原 Q8 也保留一次旧误提。五路主比较通过。当时的常规测试与压力合计 82/176 笔正确提议，176 条负例未观察到误提。学生拦截的 51 笔推动了后来的 v3 实验。
- [独立重建记录](evidence/refund-rebuild.json.gz) 只含两轮 CPU 评测的第二份输出与对照。解压后的源码中用 `python -m scripts.refund_recheck` 验证 2,984 个决定。在本地开发仓库可按 `946b775 → f8c462a → 7356805` 和 `ca08f05 → 34ca96a → 9e67007` 查阅两次目标、锁定与结果。登记文件中的提交链接需对应提交在远端可用，离线核对不依赖这些链接。

- 冻结的 60 组三联请求共 180 条。字词、全向量、按需分别答对 136、133、141 条，模型调用 0、88、45 次。按需识别 27/60 笔有效退款，漏掉 33 笔。本组零误提，不能外推为线上零错误。报告中的预算滑块、旧授权金额模拟和脚本化理想回复均为事后分析。
- [并发记录](evidence/stress.json) 为同一工单提交 800 次，1 张收据、799 次重复。提交前后终止测试进程均可恢复。只覆盖单 SQLite 账本，未对接外部支付、身份系统、跨库事务或真实客户。
- [拟合特征](evidence/utterance-features.json.gz) 支持离线复训两个分类头和[未采用的方案](evidence/routed-rejected.json)。公开分流可由内置排名重算指标，重新提取向量需要另备数据与模型。新进程耗时见 [原始计时](evidence/startup.json)，不同设备会变化。

## 后续开发和归档

1. 优先补齐低召回评估。另收集经过授权、去标识化且有独立标注的自然请求与回复。按订单和模板组隔离训练、校准和测试，预先锁定误提、漏提、误打扰、调用预算及失败计数。禁止把已读过的 `unseen` 再当新盲测。
2. 保留 [冻结清单](evidence/unseen-freeze.json)、原始材料和历史权重。若改动冻结逻辑，另建版本与对照，记录数据和实现摘要、模型版本、阈值和评价协议。新增功能须覆盖旧草案、并发、撤回和恢复路径。
3. [v0.4.0 下载页](https://github.com/real-Elysia886/LLMGuard/releases/tag/v0.4.0) 保存早期工作台。新研究包与旧发布分开，保留 0.4.0 的程序版本。用 [构建说明](DEVELOPMENT.md) 生成新目录，脚本会拒绝覆盖已有包。
4. [归档脚本](scripts/bundle.py) 从指定目录选取 Python 文件，按清单选入文档、前端和实验材料。新增资源时同步修改清单。`reports/`、历史 `output/`、私有配置、凭据、日志、数据库、环境目录、模型、原始数据缓存和可执行文件均不得随包发送。演练只用虚构数据。详见 [信任边界](SECURITY.md)。
