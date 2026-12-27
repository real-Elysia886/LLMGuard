# 开发与复现指南

[交接清单](HANDOFF.md) · [实验与局限](RESULTS.md) · [许可与文件摘要](THIRD_PARTY.md) · [现场路线](INTERVIEW.md)

以下命令从解压后的源码根目录运行。Python 3.10 至 3.13 在 Windows 上实际跑过测试。控制台示例采用 PowerShell。输出目录请使用新名字，避免覆盖历史实验。安装依赖可能需要网络。已有环境可直接运行离线命令。

双向模型实验请看[第十六轮逐步复现](docs/refund-sequence.md)。已安装项目后运行 `python -m scripts.refund_sequence_report` 生成离线页面，`python -m scripts.refund_sequence_preview --case SQZ019-0` 只用存档。另有[逐词实验](docs/refund-token.md)和[部件目录实验](docs/refund-components.md)。每轮单独核验，避免串用不同批次的题面与阈值。

第十九轮 Dual 路由的只读证据和边界说明见[双重协作](docs/refund-dual.md)。它不改变默认 Agent。已有证据可用 `python -m pytest -q llmguard/tests/test_refund_dual.py` 和 `python -m scripts.refund_dual_host` 复核。重跑新增 Q8 读取时必须使用新的输出路径，避免覆盖冻结结果。

## Qwen3 专项实验

从项目根目录运行 `python -m scripts.refund_compare_report`，在 `output/LLMGuard-Spans.html` 打开四轮复查页面。运行 `python -m scripts.refund_compare_check` 从源码比对 11,870 条回放和本机试句证据。逐项重建、可选的本地模型和离线浏览器验证见[分段实验](docs/refund-span.md)和[前三轮](docs/refund-compare.md)。重新拟合线性层需要 `experiments` 依赖和对应模型材料。

复核队列从源码运行 `python -m scripts.refund_agent_report -o output/demo-agent.html`，会核对两次 Q8 实跑、隔离对照、四分类、队列和工单记录，再生成可离线试句的页面。在有 Edge 和 Playwright 的环境中执行 `python -m scripts.refund_agent_browser output/demo-agent.html --channel msedge`。命令、输入文件、实验登记与校准方法见 [Agent 实验指南](docs/refund-agent.md)。

从源码根目录执行 `python -m scripts.refund_trial` 核验 CPU 记录，执行 `python -m scripts.refund_report` 生成离线回放。两条命令仅需基本运行依赖。新数据、分区锁定、只读预览、依赖版本、量化和独立重跑见 [专项实验指南](docs/refund-lab.md)。完整包另含 `LLMGuard-Q8.html`。工作台的 wheel 不包含研究脚本。

早期五路对照版本在 Python 3.10.20、3.11.15、3.12.13 和 3.13.2 上均通过 168 项测试。当前版本的试验和交付核验见 [交接清单](HANDOFF.md)。在源码目录运行 `python -m scripts.refund_recheck` 还可校验同机第二次独立构建的 2,984 条决定。时间指标因设备及负载而异。

## 快速验收

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -e ".[dev]"
python -m scripts.acceptance --stress -o reports/acceptance
python -m llmguard verify reports/acceptance/audit.json
python -m llmguard demo -o reports/lab
python -m llmguard workbench --planner student --open
```

若环境由 uv 管理且没有 pip，可用 `uv pip install -e ".[dev]"`。工作台运行期间占用当前终端，Ctrl+C 停止。桌面报告直接打开 `reports/lab/index.html`。工作台默认使用随机端口，指定 `--port 18763 --directory reports/workbench` 可在下次启动时继续使用同一演练 URL。不要将数据库发给他人。

`scripts.acceptance` 校验 155 次内置运行，重算预算、误入账模拟、公开分流和策略结果，启动独立 CLI 进程走通追问、重签、审批、恢复和重发，实际执行两次进程故障注入。默认竞争规模为 4 × 3，加 `--stress` 改为 16 × 50。它不加载大模型。`acceptance.json` 为汇总，`audit.json` 为可用 `verify` 核对的订单记录。

## 分步复查与回归

```powershell
python -m pytest -q
ruff check llmguard scripts
mypy llmguard
node --check llmguard/assets/lab.js
node --check llmguard/assets/workbench.js
node --check scripts/viewer/agent.js
node --check scripts/viewer/intent.js
python -m llmguard replay --strict
python -m llmguard verify evidence/stress.json
python -m llmguard samples -o reports/records
python -m llmguard compare reports/records/unseen-fit05/intent-student.json reports/records/unseen-fit05/intent-hybrid.json
python -m llmguard impact -i reports/records/unseen-fit05/intent-pass.json
python -m llmguard impact -i reports/records/unseen-fit05/intent-hybrid.json
python -m llmguard routing
python -m scripts.adaptation
python -m scripts.clarifications
```

`samples` 校验固定文件清单、数据摘要、环境和逐项动作。向量轨迹会以保存的 int16 特征重新计算分类分数。`verify` 可以核对回放、模型、原文、配对、账本、分流等报告。冻结清单、拟合参数、启动计时和澄清模拟有各自脚本或单元测试，不能直接当作 `verify` 输入。

浏览器测试需要 Node.js 以检查脚本语法，实际页面流程使用 Python Playwright。已有 Edge 可使用下列命令。若改用 Playwright 提供的 Chromium，先运行 `python -m playwright install chromium` 并省略 `--channel msedge`。

```powershell
python -m pip install -e ".[browser]"
python -m scripts.browser_check reports/lab/index.html --channel msedge
```

测试在临时目录启动环回 HTTP 服务。它覆盖七个面板、预算切换、澄清、重启、导出、重复提交和模型阻塞中撤回。截图保存在 `output/playwright`。报告不依赖前端构建服务。

## 小模型适配诊断

`python -m scripts.adaptation` 从内置轨迹统计 33 笔漏提的处理路径，并在候选和路由都不变的条件下计算只改向量判断的理论上限。无需外部模型。详见 [适配实验计划](docs/small-model-adaptation.md)。

## 离线重训读出层

```powershell
python -m pip install -e ".[experiments]"
$env:OPENBLAS_NUM_THREADS = '1'
python -m scripts.fit_utterance
python -m scripts.fit_routed --replay
```

两个脚本使用 [缓存特征](evidence/utterance-features.json.gz) 核对语料、模型和池化。前者应复现发布权重，后者复现未采用的难例专训权重与模拟结果。数值库版本、线程和浮点实现可能改变末位。要检查差异可以指定新的 `--output reports/candidate.json`，保留原文件。只做此项需要 NumPy，PyArrow 仅供下方公开数据流程使用。

## 真实本地推理

先按 [第三方清单](THIRD_PARTY.md) 准备对应的模型和 llama.cpp。各路径都可换成本机文件。推理使用 CPU 6 线程，环回地址，显式指定文件，结束后由启动程序关闭服务。外部权重和可执行文件未随源码分发。

```powershell
$server = 'reports/local-model/runtime/llama-server.exe'
$qwen = 'reports/local-model/qwen2.5-0.5b-instruct-q4_k_m.gguf'
$larger = 'reports/local-model/qwen2.5-1.5b-instruct-q4_k_m.gguf'
$bge = 'reports/local-model/bge-small-en-v1.5-q8_0.gguf'
python -m llmguard agent --planner hybrid --server $server --weights $qwen --request 'GJ430 送来的伞撑不开。麻烦退回 13.20 元。'
python -m scripts.local_eval --server $server --weights $qwen --split unseen --modes intent-student intent-linear intent-hybrid intent-host intent-pass --output reports/retest-encoder
python -m scripts.local_eval --server $server --weights $qwen --split unseen --modes intent-structured --output reports/retest-chat05
python -m scripts.local_eval --server $server --weights $larger --split unseen --modes intent-structured --output reports/retest-chat15
python -m scripts.local_eval --server $server --weights $larger --split transfer --modes exact select plain --output reports/retest-transfer
python -m scripts.measure_startup --server $server --weights $qwen --output reports/retest-startup.json
python -m scripts.utterance_features --server $server --weights $qwen --output reports/fit-features
python -m scripts.fit_utterance --input reports/fit-features/utterance-features.json.gz
```

单条 CLI 按需加载。明确请求跳过推理，也不会验证未使用的模型内容。工作台 `--planner hybrid` 会在启动时核对权重并加载。若要比较日志，用 `python -m llmguard evidence --input reports/retest-encoder --output reports/retest-manifest.json` 生成摘要。请勿把服务器日志放入发布包。

## 公开英文分流

```powershell
python -m scripts.banking_data --data reports/public --fetch
python -m scripts.banking_data --data reports/public --server $server --weights $qwen --pooling mean --output reports/retest-mean
python -m scripts.banking_data --data reports/public --server $server --weights $bge --pooling cls --output reports/retest-bge
python -m scripts.banking_fit --data reports/public --features reports/retest-mean reports/retest-bge --output reports/retest-routing
python -m llmguard verify reports/retest-routing/routing.json
python -m llmguard triage --server $server --weights $bge --request 'My card was lost. What should I do?'
```

第一条命令下载固定版本的两个公开 parquet 文件并核对摘要。已备好原始数据时省略 `--fetch`。提取两份缓存各需要 13,083 次请求。拟合仅用官方训练划分，测试排名在阈值确定后评估。已有缓存可直接执行 `banking_fit`。

## 构建交付

```powershell
python -m build --wheel
python -m scripts.bundle --output output/next-release
```

第二条命令使用当前环境的 build 和 setuptools，从明确选入的源码快照构建 wheel、单文件演示、项目卡 HTML、交接材料与校验清单，并运行 `scripts.acceptance --stress`。可加 `--pdf output/project-card.pdf`，加入从 [项目卡](docs/project-card.html) 按 A4、无边距、保留背景、无页眉页脚打印并检查过的 PDF。

展开目录、完整 ZIP、纯源码 ZIP 和 `.sha256` 文件须使用新名称。脚本先在临时目录构建和校验。任何文件变更后重新生成整包。以下第一条命令只依赖 Python 标准库，逐项检查完整 ZIP 的文件名和内容。后两条命令用于与可信的外部副本比对两个 ZIP 的摘要。

```powershell
python -m scripts.bundle --verify output/next-release.zip
Get-FileHash -Algorithm SHA256 output/next-release.zip,output/next-release-source.zip
Get-Content output/next-release.sha256
```
