# 修复交接与第 20 轮实验

**默认 Agent 和真实审批边界保持原样。研究分支只用于合成工单。** 第 20 轮的故障筛查没有通过[预先冻结的验收条件](refund-field-plan.md)。完整数据见[实验记录](../RESULTS.md)，原始读出、模型与历史失败位于 `evidence/sequence/`，修复和迁移实验位于 `evidence/repair/`。

## 修复选择

复核时间点以前的研究路径也曾把已退款致谢当成新申请。整体回退会留下已知问题，并丢失早期可复现的失败。保留训练和历史评分材料，重构多个研究入口重复实现的观测、资格校验与写表流程。历史研究策略继续与默认业务隔离。

| 复核问题 | 修复位置与验证方式 |
| --- | --- |
| 源码包缺 16 项上游输入，历史报告写死开发机路径 | `bundle.py` 纳入上游证据、页面、实验锁及说明，构建时从副本运行关键命令。Dual v2 使用仓库相对标识。旧报告先核对历史原始摘要，再对照语义。 |
| 时间变化误报和回读自证 | `refund_trial_verify.py` 先核对内存结果与新文件，再和独立基准比较。只去掉逐条顶层有效耗时，保留向量、位置、次数、失败和嵌套数据。新输出排他创建。 |
| 退款已经完成仍追问，预览与实际写表不同 | `refund_form_guard.py` 在研究分支汇合处复查原文、当前意图和工单绑定。将已完成和不明确致谢留给人工，保留明确礼貌请求。Bridge 先检查整个前缀和部件，再考虑软判断。详见[第 17 轮](refund-bridge.md)。 |
| 推理期间工单变化、扩展重复读取 | `refund_research_host.py` 集中管理同一观测，核验来源、快照、请求和调用次数，写前复读订单与目录。每条最多一次、128 token。固定意图表单关闭当前工单，完整重述、授权和人工审批仍需另走流程。 |
| 分词边界与向量顺序未绑定，读出类型异常 | 读出器保留 tokenizer 产生的编码，逐项核对字符区间和 token，绑定依序序列化的位置向量、末位及文本。拒绝错误边界、乱序、键名列表、不完整读出和非有限值。该检查能定位传递错误，无法证明模型服务本身诚实。 |
| 日志冲突、旧锁和演示跨版本误差 | 采集共享写入口在日志目录持有进程锁，旧事故保留主记录 1,944 条及重复记录 122 条。第 16 轮 gzip 头固定 OS 字节。历史源码和当前读者分别验证，恢复文本不执行。 |
| 误读联合头、业务族数字和分支覆盖 | [Focus](refund-focus.md) 报告消融，[Dual](refund-dual.md) 报告后退业务与新增读取分母。新实验按业务划分并锁定评分器。面试、交接、实验汇总和五族表通过逐条重算检查。 |

原始研究快照位于 Git 提交 `3b9ccab`。原工作区的 174 项清单、原 ZIP、训练日志与审计记录单独保存在开发机，不包含在投递材料中。第 20 轮第一次结果位于 `ec63887`。训练样本生成器在类型整理时发生变量重名，已恢复插入位置和原文本的分离。修复清单 `field-maintenance.json.gz` 固定了 3 项变更的旧文本和新摘要。其余冻结输入仍须逐项相符。修后重新运行两组 Q8，逐条读出与决策一致。

后续类型检查覆盖了部件、逐位置、上下文、Bridge、Focus、Dual 和第 20 轮代码。第二份维护记录 `typing-revisions.json.gz` 保存 28 个受影响文件在 `0b1c451` 的文本、原摘要和当前摘要。先核验实际运行的源码，再按版本复核旧实验。历史脚本只作为文本参与比对。新冻结的题面使用当次工作区的文件摘要。原始锁均未重写。

第 20 轮首次在 Windows 工作区冻结了 3 个采用 CRLF 的只读输入，分别是 `llmguard/grounding.py`、`planner.py` 和 `replay.py`。Git 检出时按仓库配置统一为 LF。仅复核旧实验时，对这 3 个路径的纯 LF 文本还原 CRLF 后再比对原摘要。混合换行、代码改动、丢失末尾换行均会拒绝。新实验始终使用文件实际字节。

## 自己核对每次写表

使用 Python 3.10 至 3.13，从交付包的 `source/` 或纯源码根目录执行。安装可能需要联网。基础复核无需 GGUF、PyTorch 或模型服务。

```powershell
python -m pip install -e ".[dev]"
python -m scripts.research_types
python -m scripts.refund_verify
python -m scripts.refund_repair_report
python -m pytest -q
python -m llmguard replay --strict
```

打开 `output/LLMGuard-Review.html`。完整包解压后可直接打开根目录同名文件。默认生成命令不会覆盖内容不同的文件，另存可加 `-o output/another-review.html`。仅在维护四段自动表格时显式使用 `--check --update-docs`。默认检查会拒绝内容不符的表格。

运行 `python -m scripts.refund_verify --full` 还会对照原始 Bridge、Focus 和 Dual，重放复核样本、开发与留出集、追加诊断和 20,952 条旧题。该命令需要较长时间。通过只表示代码与档案吻合。可单独执行以下模块定位问题。

| 命令（在前面加 `python -m scripts.`） | 可以验证什么 |
| --- | --- |
| `refund_lineage`、`refund_sequence_source --audit` | 两代源码摘要、1,152 条训练样本和 576 条开发样本的区间与隔离 |
| `refund_bridge_eval`、`refund_bridge_ood evaluate` | 原始候选与真实表单的差异、诊断头的失败 |
| `refund_focus_history` | 重算 8,424 条历史工单。此处的 Bridge 列为当时的候选数，实际写表请用上一行命令核对 |
| `refund_read_check` | TKZ002-1、FCZ001-4、FCE003-4 的正常读出均能提问，错位或交换位置后均转人工 |
| `refund_expanded_host` | 两个实际扩展样本，100 项模拟检查和 24 场实机重叠存档。模拟项包括 26 个推理异常、34 个读出变形、34 个状态变化、4 个重试和 2 个不可用场景 |
| `refund_audit_replay` | 1,552 条消息分别运行 Focus 和 Dual。对照 320 条时态、80 条明确完成、640 条配对和 512 条新业务复核消息 |
| `refund_route_controls` | 第 14 至 20 轮七条研究路径，每条复核 400 句申请时态和明确完成时对照。按路径分别核对实际写表、预览、调用和收据 |
| `refund_field_eval` | 两个分组的锁、分词、实际写入、重试和配对汇总。每个业务双语同步划分，提案和歧义单列 |
| `refund_reach_probe`、`refund_separation`、`refund_perforation` | 旧题同尾句反例、正常分离对照和中文换词诊断。三者均为事后检查 |
| `refund_retrospective` | 对第 14 至 16 轮和第 18、19 轮题面，用同一观测跑两个独立内存账本，核对原始动作、提案、实际表单和零收据 |

## 结果如何解读

追加的[商品规格实验](refund-spec.md)单独保留了 14 次目录相关误问，并通过新商品复测验证了只允许转人工的规格检查。它依赖额外的宿主信息，不能用于改写下列研究成绩。完整离线命令也包含 `refund_spec_eval`。

七条研究路径均用不同的 SQLite 工单各做 400 次预览和 400 次允许写表的回放。240 条明确反例和 80 条歧义句均未写表、未提案。80 条当前申请中，第 14 至 20 轮分别正确澄清 9、9、16、16、18、32、32 次。第 14 至 18 轮在这些英文申请上均没有问对，第 19 和 20 轮各问对中文 17 条、英文 15 条。原始 Dual 没读到的 1 条中文申请由 Bridge 单独读取，使用本地双线程 Q8 补齐。逐项结果在 `evidence/repair/route-controls.json.gz`，全部 5,600 次观察均无收据。在离线页的“申请时态”和“明确完成时”选中任一条消息，下方表格会展示七个入口各自的调用次数、结论与原因。

- 在两组明确已退中文各 40 条中，历史 Dual 各误问 17 条。修复后均为零。对应 80 条当前申请保留原有 32 次正确澄清。512 条专项复核里，明确误问 2→0，歧义追问 4→0，正确澄清 12→12，调用 125→113。这里的样本已经用于修复，不能计算独立泛化收益。
- 新业务开发集 888 条，正确澄清 4→4，误问 4→0。正确结果只来自一个英文业务。留出 1,480 条，误问 12→0，但中文 12→8，低于保留八成的门槛。英文 20→20。12 次误问出自 3 个业务的同一种布局表达，中文丢失的 4 条都属于 RG025。两个分组都没有产生提案或收据。
- 旧题 20,952 条的错误澄清 2→0，代价为少问对 50 条。旧题参与过规则设计，不能和新业务相加。新筛查只允许将已有候选收紧为人工复核，不能恢复早期漏问。
- 旧题追加 560 条配对诊断，正确澄清 29→29，误问 4→0。另做 216 条部件正常分离对照，中文 72 条反例全部被宿主判为歧义。中文换词只改这 72 条，66 条进入模型，只有 1 条进入前向检查，0 条到达最终写前筛查。首次仅传 108 条中文给双语评分器，在汇总英文时出现 KeyError，保留初始题锁和 Git 提交 `b6ecb21`。第二次加入未改的英文对照，逐条复核全部 144 条未改记录。两个 216 条对照都问对 43 次，未误问。重复题面不能合并计分。
- 新业务留出集的中文反例没有到达联合头可实际影响结果的阶段、前向判断和最终候选。单列补测也没有满足每个分支每种语言各 3 个业务的正反例门槛。不要按这些数据调整阈值或把筛查接入默认流程。

## 重训、实机与浏览器

进行重训或实机复验前，在源码根目录用 PowerShell 运行 `New-Item -ItemType Directory -Path reports -Force` 建立本地输出目录。已有同名结果时请指定新文件名，保留首次证据。

重新拟合 Focus 另备 Python 3.12、NumPy 2.2.6 和 psutil 7.2.2。执行 `python -m scripts.refund_focus_model --fit --path reports/focus-repeat.json` 使用包内训练读出，按新路径写入。默认不带 `--fit` 只加载和验证已有模型。重训时分别核对刚写入的文件和原冻结模型。上游 LoRA 重训另见[开发说明](../DEVELOPMENT.md)。

双线程 Q8 实机还需与[原 CPU 记录](../evidence/refund-deploy-lock.json)相符的 GGUF、分词器及 llama-server。文件不在 ZIP 内。安装 `python -m pip install -e ".[research]" numpy==2.2.6 psutil==7.2.2 tokenizers==0.22.2`。可通过 `--base` 指定分词器目录，`--cpu` 指定含 refund-q8.gguf 的目录，`--server` 指定服务可执行文件。以下命令使用新文件名及本机标准路径。

```powershell
python -m scripts.refund_dual_eval
python -m scripts.refund_dual_eval --save --output reports/dual-repeat.json.gz
python -m scripts.refund_audit_replay --live
python -m scripts.refund_route_controls --measure --output reports/controls-repeat.json.gz
python -m scripts.refund_expanded_host --measure --output reports/expanded-repeat.json.gz
python -m scripts.refund_field_eval measure --fold dev --output reports/dev-repeat.json.gz
python -m scripts.refund_field_eval measure --fold hold --output reports/hold-repeat.json.gz
```

浏览器回归使用 `python -m pip install -e ".[browser]"` 和 `python -m playwright install chromium`，随后执行 `python -m scripts.review_browser`。已有浏览器可用 `--executable` 指定 Chromium 路径。页面完全只读，测试在离线浏览器中运行。
