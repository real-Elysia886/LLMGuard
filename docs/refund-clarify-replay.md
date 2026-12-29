# 复核退款追问研究

在项目根目录使用 Python 3.10 至 3.13。下面的离线复算只依赖基础安装，无需下载模型或连接外部服务。全部输入是合成场景，使用内存账本。第一轮的宿主代码随后发生变动，档案命令核验输入、原始模型选择、已记录动作、分组、耗时和重采样区间，不会声称重建了当时的宿主。第二轮按冻结的当前源码重新执行工单和模拟回复。

```powershell
python -m pip install -e .
python -m scripts.refund_clarify_archive
python -m scripts.refund_clarify_eval verify
python -m scripts.refund_clarify_stress verify
python -m scripts.refund_clarify_7b verify
python -m scripts.refund_clarify_roles_eval verify
python -m scripts.refund_clarify_reply_eval verify
python -m scripts.refund_clarify_context verify
python -m scripts.refund_clarify_reference_eval verify
python -m scripts.refund_clarify_chain_eval verify
python -m scripts.refund_clarify_audit
python -m scripts.refund_clarify_cases
python -m scripts.refund_clarify_demo --request "Q701 请退款。" --reply "Q701 请退我20元。" --reply-grant 2000
```

演示默认用新训字词分类头。宿主订单 Q701、实付 100 元、授权 2,000 分。首次消息应问金额。新签票据收到完整回复后进入待审，余额不变、收据为零。修改订单或授权可用 `--order`、`--grant`，金额均按分。只有直接输入的新消息才会触发新推理。模型未提出有效追问时，`reply_skipped` 标识回复未获处理。给出回复时必须独立填写重签金额，不能超过前一张票。只输入虚构消息。

## 从向量重新拟合分类头

在源码根目录执行下列命令。基础安装的 `python -m scripts.refund_verify --full` 重放归档判断与工单。下面的可选步骤会从归档特征重新求分类头系数。它不启动推理服务，不重训 LoRA，不改动已存结果。

```powershell
python -m pip install -e ".[research]"
python -m scripts.refund_verify --refit
```

命令依次检查第二轮首问、第三轮来源、第四轮回复和末句、第五轮指代，以及第七、九、十轮的金额判断。各轮保留原校验条件。第二轮允许系数在规定数值误差内且留出决定一致，第七、九、十轮要求摘要一致。每项使用独立进程，在导入 NumPy 前设置 OpenBLAS、MKL 和 OpenMP 为双线程。研究环境的内存检查仍有效。

在本机 Windows、Python 3.13.2 和 NumPy 2.5.5 上，单独运行第七轮 `refit` 时，默认线程及单线程产生的系数与归档最多相差约 2×10⁻¹⁵，严格摘要因此不符。两种设置下阈值、开发正确数和两遍 12 条路线共 5,760 个分类结果都未变。这些结果包含多个方案共用的输入。双线程复算六个分类头的系数与归档逐位相同。其他平台或数值后端仍可能产生差异，遇到不一致请保留失败输出及环境信息。

## 如何阅读逐题回放

打开 `output/LLMGuard-Research.html`。页面离线运行。第一、二、三页签分别来自第二轮首句、第三轮请求来源、第四轮金额短答。第四页签提供第五轮 36 组指代题，每组四条，交换提问顺序或改选另一项都应改变参考动作。最后一个页签是第六轮。每组含本人请求的四种后续回复和独立背景句。未问出时，回复不会送给模型。点击“查看脱敏输入”核对实际读取的文本。分支共享首句，不能把五个页签的行数相加当作独立样本量。

## 模型与数据

- `evidence/clarify` 是第一轮，`evidence/clarify-v2` 是第二轮。各自的 lock 记录权重摘要、程序、脱敏输入、分词与门控。heads 保存五个线性输出、开发网格、选取阈值。fit 是训练和开发读出，first 和 repeat 分别是正序和反序的两次独立服务采集。report 保存逐行模型读出对应的首轮决策、后续分支和汇总。
- 第二轮 `task` 代表追问专项 LoRA，`adapted` 代表原退款 LoRA，`base` 为同结构未微调 Q8，`general` 为 1.5B 通用指令模型。前者从 288 条追问训练样本更新，后三者不在本轮更新底层权重。`words` 是新训字词头。三个 Q8 和字词头都单独拟合岭回归头。后缀 `_binary` 复用同一读出，取消模型选字段，不追加推理。`confidence=1` 仅为离散选项的接口标记，不能当成置信概率。
- `evidence/clarify-speaker` 是看过第二轮首遍结果后追加的诊断。原样复用第二轮分类头、阈值和宿主。每组三句话共享主体内容，前缀分别代表本人、他人、手册。只在实际到达模型时推理。该诊断没有进入第二轮验收。
- 第三轮 `clarify-roles` 的 720 条首句只有首遍。第四轮 `clarify-reply` 的 288 条回复来自 36 条首句，`clarify-context` 只重拟合使用末句的分类头。第五轮 `clarify-reference` 将两个分类目标与同一顺序交叉。第六轮 `clarify-chain` 不再训练，在 12 个新增业务上按可达路径重放两个旧头。其采集阶段独立读出 69 个首句和 72 个潜在短答，漏问后的短答只用于诊断。完整任务计数只接受工单实际到达的判断。
- `clarify-audit/cases.json.gz` 是七份旧审计表的回归集。各表按原文去重，保留表间的两个重复。旧规划器只出提案。新宿主另外执行收件、外部审查、批准和撤回。遇到旧提案选错的订单或金额，故意提供与旧提案相符的授权。案例已用于修复，不能作为未见业务证据。
- `python -m scripts.refund_verify --full` 还执行历史研究验收。退出成功表示档案一致。是否达到研究门槛须查看各轮 report 和研究总结。

## 复训和本地推理

可选依赖 `python -m pip install -e ".[research]"`。用 `python -m scripts.refund_clarify_eval refit` 从保存的特征重训分类头，比较开发选择、系数及留出决定。可通过 `--arm task` 将上面的演示换成实际专项模型，也可用 `base`、`adapted`、`general`。需要下列本地文件，与 lock 中的摘要相符。无权重时使用默认字词演示即可，交接包不含本地权重。

| 位置 | 内容 |
| --- | --- |
| reports/specialize/base | 固定 BF16 基座及分词器，见 scripts/qwen_base.py |
| reports/specialize/cpu/refund-q8.gguf | 原退款 LoRA 的 Q8，构建说明见 docs/refund-lab.md |
| reports/clarify/base-q8.gguf | 未微调 Q8，可用 scripts.refund_clarify_base 由同一基座生成 |
| reports/clarify/task/cpu/refund-q8.gguf | 新追问专项 Q8 |
| reports/local-model/runtime/llama-server.exe | 已锁定的本地 llama.cpp 服务 |
| reports/local-model/qwen2.5-1.5b-instruct-q4_k_m.gguf | 通用 1.5B 对照 |
| reports/local-model/contrast7 | 通用 7B 两个 Q4_K_M 分片，名称和摘要见 scripts/refund_clarify_7b.py |
| reports/clarify/roles、reply | 来源和回复模型目录，各自的 cpu 下存放 Q8 |
| reports/clarify/reference/action、slot | 指代实验两种训练目标，各自的 cpu 下存放 Q8 |

专项训练单独使用装有 CUDA 的 Python 3.12 环境。此次训练使用 torch 2.9.1+cu128、transformers 4.57.6、tokenizers 0.22.2、safetensors 0.8.0、NumPy 2.2.6、gguf 0.17.1、psutil 7.2.2 和 nvidia-ml-py 13.620.70。训练不下载文件。下面的命令默认要求目标目录尚不存在，已有任务目录时应给 train 和 export 传入相同的全新 `--output`。分类头重拟合与底层 LoRA 重训分开。

```powershell
python -m scripts.refund_clarify_train train
python -m scripts.refund_clarify_train export
```

如需重新计时，在已备齐默认路径下的权重和运行时后，切回 CPU 环境并使用全新目录。保留首轮原始 lock 供校验。原目录有文件时写入会失败。不要为重跑删除档案。冻结后修改源文件将使验证退出，后续实验应另存版本和协议。

```powershell
$dest = "reports/clarify/reproduction"
python -m scripts.refund_clarify_collect freeze --folder $dest
foreach ($model in "base","adapted","task") {
  python -m scripts.refund_clarify_collect fit --arm $model --folder $dest
}
python -m scripts.refund_clarify_eval fit --folder $dest
foreach ($model in "base","adapted","task","general") {
  python -m scripts.refund_clarify_collect first --arm $model --folder $dest
}
foreach ($model in "general","task","adapted","base") {
  python -m scripts.refund_clarify_collect repeat --arm $model --folder $dest
}
python -m scripts.refund_clarify_eval report --folder $dest
python -m scripts.refund_clarify_eval verify --folder $dest
```

追加诊断使用已发布的第二轮头。用 `python -m scripts.refund_clarify_stress freeze --folder reports/clarify/speaker-repeat` 开始，在同一目录依次将 freeze 改成 collect、report、verify。生成和推理路径分离，后续不得将上述已读数据重命名为新盲测。

## 追加实验的复算与重新采集

可在装有 NumPy 的环境依次运行以下命令。它们只从存档中的特征重拟合读出，不重训 LoRA，也不重测速度。

```powershell
python -m scripts.refund_clarify_roles_eval refit
python -m scripts.refund_clarify_reply_eval refit
python -m scripts.refund_clarify_context refit
python -m scripts.refund_clarify_reference_eval refit
```

若要重训第三至第五轮，在同一训练环境中分别运行 `scripts.refund_clarify_roles_train`、`scripts.refund_clarify_reply_train`、`scripts.refund_clarify_reference_train`。前两者依次传入 `train`、`export`，第三轮用 `--output`，第四轮用 `--folder`。第五轮分别执行 `train action`、`export action`、`train slot`、`export slot`，保持同一新 `--folder`。更换硬件、版本或重新训练后，新权重可能与原始摘要不同。保留工作目录并生成独立锁，勿替换已有档案。

模型和运行时均已准备好时，可按下表从新目录采集。模块名的共同前缀是 `python -m scripts.refund_clarify_`。每一步给同一实验传入相同的 `--folder`，各轮使用不同目录。若某步失败应停止。后续使用的是仓库已冻结的上游模型、读出与输入，复核历史成绩只需本页开头的离线命令。

| 实验 | 顺序 |
| --- | --- |
| 追加 7B | `7b` 依次执行 freeze、first、repeat、speaker、report、verify |
| 来源 | `roles_collect freeze`，依次用 `fit --arm` 采 base、task、role，再 `roles_eval fit`。用 `hold --arm` 采上述三组和 general7，最后 `roles_eval report` 与 verify |
| 金额短答 | `reply_collect freeze`，用 `fit --arm` 采 base、reply，再 `reply_eval fit`。用 `open --arm task` 采首句，`first --arm` 采 base、reply、general7，`repeat --arm` 反序。最后 `reply_eval report` 与 verify |
| 末句 | `context` 依次运行 fit、refit、report、verify |
| 指代 | `reference_collect freeze`，用 `fit --arm` 采 base、action、slot，再 `reference_eval fit`。用 `first --arm` 采三组和 general_action、general_slot，`repeat --arm` 反序。最后 `reference_eval report` 与 verify |
| 完整对话 | 无训练或阈值选择。按下方顺序重新计时并核对工单 |

```powershell
$dest = "reports/clarify/repeat-chain"
python -m scripts.refund_clarify_chain_collect freeze --folder $dest
if ($LASTEXITCODE) { throw "freeze failed" }
foreach ($phase in "first","repeat") {
  $arms = @("base","task","reply","general7")
  if ($phase -eq "repeat") { [array]::Reverse($arms) }
  foreach ($arm in $arms) {
    python -m scripts.refund_clarify_chain_collect $phase --arm $arm --folder $dest
    if ($LASTEXITCODE) { throw "capture failed" }
  }
}
python -m scripts.refund_clarify_chain_eval report --folder $dest
if ($LASTEXITCODE) { throw "report failed" }
python -m scripts.refund_clarify_chain_eval verify --folder $dest
```

第六轮比较两步模型看见的不同内容。两步专项分别启动独立服务，各步只统计该服务实际收到的请求，未测模型切换、部署编排、人工等待和支付。原始摘要可以核对文件一致性，无法独立证明采集时间或第三方盲测。

## 第七至十轮离线核验

源码目录带有训练清单、分类头、计时、原始读出和重放材料。核验和生成网页只使用基础安装，不需要 CUDA、权重文件或外部模型服务。先验证再导出。用 `python -m scripts.refund_verify --full` 可以同时核验历史档案和下列各轮。完整检查还会重放旧题，耗时较长。

```powershell
python -m scripts.refund_research_regression
python -m scripts.refund_v7_eval verify
python -m scripts.refund_v7_context verify
python -m scripts.refund_v8_eval verify
python -m scripts.refund_v9_eval verify
python -m scripts.refund_v9_analysis verify
python -m scripts.refund_v10_eval verify
python -m scripts.refund_v10_direct verify
python -m scripts.refund_v7_cases
python -m scripts.refund_v8_cases
python -m scripts.refund_v9_cases
python -m scripts.refund_v10_cases
```

打开 `output/amount-v10/v10.html`，对比一份专项模型、两份 0.6B、7B 的整组表现与完整工单时间。切换“五种都读了两次”或“五种都送审”，可排除一方提前退出造成的速度差异。页面的原句属于脚本给出的分支，只有模型输入区出现的句子才实际送入模型。`v10-cases.csv` 中 delivered_reply 表示短答是否递交宿主，两组 call 字段记录每笔真实调用，工具参数、耗时和重述另列。每笔使用独立内存账本。

第九轮的 `output/amount-v9/v9.html` 比较全部短答与实际工单结果。`v9-cases.csv` 含 8,064 行，opening_signal 和 reply_signal 两列包括未到达的模型判断，called 和 reached 分别标识首问和短答能否进入相应判定。第七、八轮同理。重复采集、复用向量和多种门槛对照不能当成独立样本。

## 两种演示

档案模式从真实记录重放，验证输入文本，逐步显示模型读出、宿主行动与收据。下面第二条仅更换英文礼貌问句的宿主解释，第三条演示历史价格。演示止于建议、关闭或待审，不执行结算。

```powershell
python -m scripts.refund_v9_demo --example N06-en
python -m scripts.refund_v9_demo --example N06-en --modal
python -m scripts.refund_v9_demo --example N00-zh --branch history --arm s411
```

新输入模式需要本地追问专项与短答权重、分词器和锁定的运行时。示例中的 2200 是宿主独立签发的金额，单位为分，即 22 元。将完整重述去掉或改为另一金额，不应进入送审。每个演示调用单独启动服务，速度请看第十轮常驻服务实测。

```powershell
python -m scripts.refund_v9_demo --modal --order A12 --grant 2200 --request "May I have a refund for tea service on order A12?" --reply "我确认退22元" --restatement "A12 请退我22元。"
```

## 头的重拟合与重新采集

第九轮的 `python -m scripts.refund_v9_eval refit` 和第十轮的 `python -m scripts.refund_v10_collect refit` 使用归档特征重新求岭回归系数，需研究依赖。不同线性代数后端的浮点差异可能使完全相同摘要的检查失败。基础离线核验直接加载系数，重新计算分数、阈值、行动和统计量，不验证 GPU 训练过程。

第七轮模型默认位于 `reports/next-v1/final-models`。第九轮新模型默认位于 `reports/study-v9/models`。两者均按种子 411、587、941 分目录。第九轮还使用第七轮的 411 作历史对照。已备齐前述基座、追问专项、旧 411、通用 7B 与运行时后，可在训练环境中选择一个全新目录训练三次。需另外准备上文列出的 CUDA 依赖。每一项失败都应停止，不要覆盖正式材料。

```powershell
$models = "reports/replica-nine/models"
foreach ($seed in 411,587,941) {
  python -m scripts.refund_v9_train train $seed --folder $models
  if ($LASTEXITCODE) { throw "train failed" }
  python -m scripts.refund_v9_train export $seed --folder $models
  if ($LASTEXITCODE) { throw "export failed" }
}
```

在 CPU 环境中，以下采集使用新权重目录。第九轮独立保存重新训练的数据。第十轮是冻结权重对比，必须使用第九轮正式档案指定摘要的 411。若重训得到不同权重，需保留新的训练结果并另起实验，不能替换正式的第十轮输入。

```powershell
$dest = "reports/replica-nine/data"
foreach ($phase in "freeze","fit") {
  python -m scripts.refund_v9_collect $phase --folder $dest --models $models
  if ($LASTEXITCODE) { throw "capture failed" }
}
python -m scripts.refund_v9_eval fit --folder $dest
if ($LASTEXITCODE) { throw "head failed" }
foreach ($phase in "first","repeat") {
  python -m scripts.refund_v9_collect $phase --folder $dest --models $models
  if ($LASTEXITCODE) { throw "capture failed" }
}
python -m scripts.refund_v9_eval report --folder $dest
if ($LASTEXITCODE) { throw "report failed" }
python -m scripts.refund_v9_eval verify --folder $dest

$dest = "reports/replica-ten/data"
foreach ($phase in "freeze","fit","refit","first","repeat") {
  python -m scripts.refund_v10_collect $phase --folder $dest
  if ($LASTEXITCODE) { throw "live run failed" }
}
python -m scripts.refund_v10_eval report --folder $dest
if ($LASTEXITCODE) { throw "report failed" }
python -m scripts.refund_v10_eval verify --folder $dest
```

第十轮中断后可对同一目录重新调用对应的 first 或 repeat。完整路线先复核，缺失路线从第一笔开始。若存在无法解析的半写文件，请保留原始现场并在新目录重新采集。单笔中断不能恢复。正式档案摘要用于检查本地一致性，不提供独立时间证明。

## 第十轮演示与英文短答复测

可直接读取档案。首例是 23 元的完整工单，第二例是上限，第三例是误拦的已知题。档案示例会回放工单事件，显示当时的计时与实际脱敏输入。

```powershell
python -m scripts.refund_v10_demo --example P00-zh
python -m scripts.refund_v10_demo --example P01-zh --route general7 --branch ceiling --phase repeat
python -m scripts.refund_v10_demo --example P06-en
```

给定本地运行时与锁定的相应权重后，可以在研究环境中运行新输入。只用授权为 4,200 分的合成订单。去掉 `--present` 可观察原宿主停止。去掉 `--restatement` 时不得进入待审。新输入演示不执行批准与撤回。两处用户消息均由调用者提供。切换模型用 `--route`，选项为 shared、base、two、two411、general7。

```powershell
python -m scripts.refund_v10_demo --present --route shared --order RP549 --grant 4200 --request "Please return my money for bicycle bell tuning order RP549." --reply "I have made my choice and want 42 yuan returned" --restatement "RP549 请退我42元。"
```

回放页中勾选“五种方案都读到的短答”和“只看两种方案的动作差异”，选择专项共享与通用 7B，对照明确选择的四个分歧。该选项只过滤个案。上方的同题短答表始终按每遍全部 120 个共同到达分支统计，主表完整组为 36 组。

## 第十轮事后诊断的复核与采集

原工单和追加直接判断共用同一批题，分开保存。直接执行 `python -m scripts.refund_v10_cases`，查看页面上的“如果让模型单独判断全部 144 条短答，会怎样？”和逐笔回放下方的独立判断。也可以只执行 `python -m scripts.refund_v10_direct export`，得到 `output/amount-v10/v10-direct.csv`。288 行对应两轮各 144 条。各方法列中，1 为邀请确认，0 为停止，空白表示无效，均与 target 比较。common 表示五种工单路线都读过该题，near 表示与第九轮训练、开发或校准中的最近一句的字符相似度至少 0.70。

离线核验不用模型。重新采集另需本机锁定的基座、追问专项、通用 7B、第九轮三个短答权重及上述运行时。使用新目录和原来的第九轮模型目录。两遍会串行推理共 1,728 次。脚本核对已有整条路线，未完成路线从第一句开始。不要覆盖原始数据。

```powershell
$direct = "reports/replica-direct"
python -m scripts.refund_v10_direct_collect --folder $direct
if ($LASTEXITCODE) { throw "direct capture failed" }
python -m scripts.refund_v10_direct report --folder $direct
if ($LASTEXITCODE) { throw "direct report failed" }
python -m scripts.refund_v10_direct export --folder $direct --output "$direct/direct.csv"
```

[事后诊断的设计](refund-v10-direct-plan.md)与[诊断结果](refund-v10-direct.md)单列。直接分类不发出工具调用，不可用来替换工单完成率。

## 业务名替换诊断

在源码根目录运行 `python -m scripts.refund_v10_opening export`，离线核对两份分类头、四份现场读出和原工单对应的首问。打开 `output/amount-v10/v10-openings.csv`，按 model、phase、frame、lang、kind 分组。每组有 12 个业务。anchor 标明原题，prior 是原工单决定，value 是本次判断。score 达到 threshold 时提出追问。宿主工具未参与。

只有在本机具备前述第十轮运行时、分词器与两个小模型权重时才需要重新采集。在新目录依次运行以下命令，不覆盖原档案。重测后应单独保存耗时与摘要。

```powershell
$dest = "reports/repeat-openings"
foreach ($phase in "freeze","capture","report","verify") {
    python -m scripts.refund_v10_opening $phase --folder $dest
    if ($LASTEXITCODE) { throw "opening check failed" }
}
python -m scripts.refund_v10_opening export --folder $dest --output "$dest/openings.csv"
```

[预先固定的诊断方法](refund-v10-opening-plan.md)和[结果](refund-v10-opening.md)说明为什么这些组合不计入新业务留出。

## 第十轮两步交叉回放

离线执行 `python -m scripts.refund_v10_cross export`，按原档案核验两遍现场调用、直接判断和交叉结果。详细解释见[固定首问与短答](refund-v10-cross.md)。在 `output/amount-v10/` 中查看 `v10-cross.csv` 的 40 组结果和 `v10-cross-cases.csv` 的 10,080 行逐分支记录。用 opening 和 reply 列选择 task、base 或 general7。ideal 直接使用标签，stop 为短答全部停止。重复使用原题，只解释误差来源，没有新增模型耗时。
