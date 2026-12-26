# 客户改口后，Agent 还应保留退款候选吗？

**组合策略在常规测试中识别 61/128 笔有效退款，保守策略识别 40/128 笔。** 组合策略放行明确的确认、催办和致谢，再让编码器判断。两组合计调用从 78 增至 108 次，176 条负例上未观察到误提。仍有 94/176 笔有效请求被漏掉。当前结论只支持离线演示和独立人工评估。

[投递文案](../INTERVIEW.md) · [常规消息](../evidence/refund-context.txt) · [压力消息](../evidence/refund-edge.txt) · [评测前锁定](../evidence/refund-context-lock.json) · [实测记录](../evidence/refund-trial.json)

![选中一笔订单，对照原话、末句、学生筛选和最终决策](refund-lab.png)

## 两分钟离线复核

完整包直接打开 `LLMGuard-Q8.html`。有源码时，从源码根目录执行下列命令。项目基础依赖为 Click 和 Requests。回放不启动服务器，无需 PyTorch、权重、GPU 或网络。输出路径须是新文件。

```powershell
python -m scripts.refund_metrics
python -m scripts.refund_review
python -m scripts.refund_deploy
python -m scripts.refund_trial
python -m scripts.refund_recheck
python -m scripts.refund_report -o output/LLMGuard-Q8.html
```

复核器从已保存的分数、标签和分流路径重算汇总。第二轮和原 Q8 的 `passes` 应为 `False`。它们忠实保留了误提。复核成功说明记录与规则一致，重新跑模型需要另备权重。

1. 点“确认后找回”。客户说“SNZ001 这袋猫粮破了个小口，给我退15元吧。谢谢你们。”组合策略中学生分数 0.248 高于 0.146，Q8 分数 1.024 高于 0.346。两者都是分类分数。保守策略把致谢转人工。
2. 点“改口叫停”。客户说雨衣可以自己粘，“退款也免了吧”。组合策略转人工，Q8 调用为零。可以切换同一订单的四种意图，再换英文核对。
3. 点“转述误提”。同事说过要退款，客户自己在转述。仅放行末句的版本会误提，组合策略在轻量筛选处停止。再点“仍有漏提”，检查筛选器挡掉的有效请求。
4. 切到独立的 `LLMGuard.html` 或 [工作台](../HANDOFF.md)，演练授权和版本失效。实验不提供审批、退款工具或账本接口。转人工仅是一条路由记录，没有真正分派工单。单条消息内的改口与审批后的跨消息撤回属于两项独立验证。

## 同一批消息，五种策略

[预先登记](refund-context-goal.md) 的主比较是组合策略对保守策略。32 组常规、12 组压力场景，每组中英文各一笔订单，每笔固定金额，比较直接请求、追加确认、撤回与其他意图。每组前两种为正例。先查订单和遮盖文本重叠，再锁定材料。逐条轮换五路执行顺序，汇总按实测调用计。每条至多一次编码，零生成。拒绝或转人工的正例都计为漏提。

| 路径 | 常规正确 / 128 | 压力正确 / 48 | 常规 + 压力误提 | 调用 / 352 | 输入 token | 热运行 P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原 Q8 | 81 | 22 | 3 + 2 | 152 | 3,370 | 189.8 ms |
| 保守策略 | 40 | 15 | 0 + 0 | 78 | 1,515 | 152.6 ms |
| 仅换学生 | 36 | 12 | 0 + 0 | 68 | 1,336 | 155.7 ms |
| 仅改末句 | 68 | 22 | 0 + 1 | 122 | 2,540 | 176.0 ms |
| **组合策略** | **61** | **21** | **0 + 0** | **108** | **2,259** | **174.0 ms** |

- **改口叫停。** 两组共有 88 条撤回。原 Q8 送出 17 次复核，仍误提 4 笔。组合策略在宿主处拦下 10 条、学生处拦下 73 条、另有 5 条转人工，未调用 Q8。原 Q8 的第五笔误提来自转述。这 88 条只检验一条完整消息里的意图变化。
- **收益与代价。** 常规集新增 25 笔，失去 4 笔，净增 21 笔。召回从 31.25% 到 47.66%，按双语场景配对重采样 10,000 次，差值 +16.4 个百分点，95% 区间为 +9.4 至 +23.4。压力集从 15/48 到 21/48，区间为 0 至 +25 个百分点。组合策略比原 Q8 少调 44 次，也少识别 21 笔。原 Q8 召回更高，违反零误提门槛。
- **语言与漏提。** 常规集中文 30/64，英文 31/64。压力集中文 13/24，英文 8/24。94 笔漏提中宿主 5、学生 51、转人工 12、Q8 否决 26。仅换学生在常规集少识别 4 笔。不能将组合收益归因于某个组件。
- **时延。** i7-14650HX 上只用两个 CPU 计算线程。计时包含候选检查、遮盖、分词、筛选与按需编码，排除服务启动、人工等待和审批入账。组合策略两集合计 P50 为 1.09 ms，P95 为 174.05 ms。真正送到 Q8 的 108 条 P50 为 149.91 ms，P95 为 198.00 ms。常规与压力整条路径 P95 分别为 180.93 和 166.22 ms。服务就绪 2.57 秒，服务进程峰值 762 MiB，客户端峰值 156 MiB，最低采样可用内存 1,788 MiB。
- **适用范围。** 新分区由同一开发过程编写。场景配对有助于控制订单、金额和语言差异，仍有合成模板偏差。区间只描述本批场景。独立标注、自然语言覆盖、线上风险、人工处理耗时和外部支付均未验证。历史 v0.4.0 的 27/60 属于另一套测试，不能直接与本表比较。

点离线页面的“学生筛选”可以逐条查看这一环节漏掉的请求。下表按组合策略最后停在哪一步分组，用每条实测记录的起止时间计算。每一行均为该组完整耗时，不能相加。转人工行只计判断时间。

| 最后环节 | 消息 | 漏提 | P50 | P95 |
| --- | ---: | ---: | ---: | ---: |
| 宿主 | 30 | 5 | 0.14 ms | 0.44 ms |
| 学生筛选 | 197 | 51 | 0.92 ms | 1.65 ms |
| 转人工 | 17 | 12 | 1.16 ms | 1.82 ms |
| Q8 复核 | 108 | 26 | 149.91 ms | 198.00 ms |

## 为什么保留三次失败

| 阶段 | 在首测前固定的设计 | 观察与决策 |
| --- | --- | --- |
| [首轮](training-goal.md) | [899 条训练输入](../evidence/refund-lock.json)，对照冻结头、LoRA、硬标签学生和蒸馏学生 | [测试](../evidence/refund-pilot.json)进入向量路径的 28 笔有效请求中，冻结头找回 2 笔，LoRA 找回 5 笔，差值区间跨零。向量路径达到预设门槛，但整条路径在常规和压力上分别误提 1 和 2 笔。 |
| [配对增强](refund-routing-goal.md) | 从训练区的 64 条明确请求生成 512 条同订单不同结尾的消息。共 1,411 条训练输入。[固定两轮校准](../evidence/refund-review-lock.json) | [新测试](../evidence/refund-review.json)原方案 11/64，只换训练数据 27/64，只改分流 7/64，同时改 28/64。测试和压力合计调用 74 → 67。SFE005-1 已找到尺子仍误提，未通过。 |
| [CPU 量化](refund-cpu-goal.md) | [原蒸馏学生与新 Q8 向量头](../evidence/refund-deploy-lock.json)，重测 192 + 72 条，再加 36 组共 144 条[确认与撤回对照](../evidence/refund-corrections.txt) | [原 Q8](../evidence/refund-deploy.json)相对 BF16 在 192 条中新增 2 笔正确提议，72 条结果不变，尺子误提仍在。408 条中原 Q8 识别 61/160，误提 1，调用 109 次。保守策略识别 41/160，误提 0，调用 64 次。 |
| [末句与学生筛选](refund-context-goal.md) | 新学生只用原 1,411 条训练输入与硬标签。切分全文、末句与意图特征，量化成 27,376 字节的 int8 分类器。原来的 91 条校准候选中均送出 22 条，正例从 17 增至 21，Q8 阈值不降低 | [五路记录](../evidence/refund-trial.json)见上表。另在 408 条历史消息中识别 31/64、4/24、17/72，未复现尺子误提。历史集只作回归。 |

保守规则在退款请求后又出现不明确补充时转人工。组合策略仅对最多三个全部匹配确认、催办或致谢的短分句放行。显式再次要求退款的旧规则保留。中间夹有撤回再致谢时，不能仅凭最后的致谢走例外。无标点、转述或讽刺仍可能误判。规则见 [refund_policy.py](../scripts/refund_policy.py) 和 [refund_context.py](../scripts/refund_context.py)。

## 第二次构建是否改变了决定？

从同一份第二轮适配器开始，在新目录中重新合并和量化，重新提取训练与校准向量，拟合向量头并训练轻量筛选器。向量拟合期间两次触发系统可用内存保护，恢复后从同一批输入的缓存继续。没有复用初次实验的测试预测。两次 GGUF 文件摘要、筛选参数和阈值一致。重建后组合策略的热运行 P95 为 171.0 ms，主表仍列首次测量。

[重建记录](../evidence/refund-rebuild.json.gz) 保存了两路部署、五路实验和历史回归的第二份锁定文件与逐条输出。`python -m scripts.refund_recheck` 在临时目录核对重建证据，重算指标，再与首次实验逐条比较。408 × 2 + 352 × 5 + 408 = **2,984 条决定**，路径、是否保留、调用次数、输入 token 数均一致。它检验的是同一台机器上的可重复性，样本量没有翻倍。

## 本机只读预览

以下命令从已准备原实验文件的源码目录执行。默认 `cautious`，显式选择 `combined` 可体验组合策略。未给 `--review` 时，合格请求只返回 `needs_review`，不会启动模型。请用合成输入。程序会核验分词器、本地权重、分类头和运行时，缺文件或版本不符会退出，无自动下载或云端回退。

```powershell
$py = 'reports/specialize/env/Scripts/python.exe'
& $py -m scripts.refund_preview --mode combined 'SNZ001 这袋猫粮破了个小口，给我退15元吧。谢谢你们。'
& $py -m scripts.refund_preview --mode combined --review 'SNZ001 这袋猫粮破了个小口，给我退15元吧。谢谢你们。'
& $py -m scripts.refund_preview --mode combined --review 'SNZ026 雨衣开胶，给我退26元吧，我自己粘。胶水有人送了，退款也免了吧。'
```

前两次分别预期 `needs_review` 和 `q8`，第三次预期 `manual`。每次 CLI 按需独立启动和释放服务，墙钟时间包含校验和冷启动。第一次部署对照记录了 4.79 秒服务就绪、约 150 ms 首个校准探针。不能将批量热运行分位数当成 CLI 冷启动耗时。

## 在独立目录重新运行

原始权重、适配器、运行时、原始向量和私有环境不随包提供。解压包若只需要看结果，直接按本文开头复核。真正重新训练需要兼容 NVIDIA BF16 的显卡和本地 llama.cpp。CPU 部署阶段不需 GPU。

- 实测 Windows x64、Python 3.12.13、NumPy 2.2.6、tokenizers 0.22.2、psutil 7.2.2、gguf 0.17.1、safetensors 0.8.0、Requests 2.34.2。训练环境另用 torch 2.9.1+cu128、transformers 4.57.6、nvidia-ml-py 13.620.70。具体版本和种子 411 见各轮锁定文件。复核和浏览器脚本无需训练依赖。
- [固定输入](../scripts/qwen_base.py)默认放在 `reports/specialize/base`。预先准备 [llama.cpp build 13712](../THIRD_PARTY.md) 的本机可执行文件及配套 DLL，默认位置 `reports/local-model/runtime/llama-server.exe`。可用 `--base`、`--server` 指定路径。CPU 只监听回环地址，传入带末位池化 token 的完整序列，至多 128 token，检查返回数量和 1,024 维单位向量。
- 训练采用微批 8、4 轮、学习率 0.001。冻结前 24 层，仅更新最后四层 Q/V 的秩 4 低秩因子，共 81,920 个可训练参数。第二轮训练进程记录 46.56 秒、显存分配峰值 1,319 MiB、最高采样 52°C。训练启动要求至少 5 GiB 可用显存，限制分配至 4 GiB，系统可用内存低于 1 GiB 或温度达到 80°C 中止。CPU 量化按 512 行分块，原始合并耗时 18.17 秒，最终文件大小 639,145,856 字节。
- GPU、CPU 浮点实现和硬件会影响复现。每次重跑生成自己的锁定文件，不能用首次实验的时间和摘要替换。所有输出使用新目录，不覆盖 `evidence/`。

在专用环境中按需准备依赖。下载仅在显式运行安装或 `--download` 时发生。

```powershell
python -m pip install -e . numpy==2.2.6 tokenizers==0.22.2 psutil==7.2.2 gguf==0.17.1 safetensors==0.8.0
python -m scripts.qwen_base --download
python -m scripts.qwen_base
```

根据本机已有材料选择一条路径。输出目录名字可换。每条路径都会产生自己的 `LLMGuard-Q8.html`、`evidence/` 和 `comparison.json`。

```powershell
# 已有 cpu/fit.json、cpu/refund-q8.gguf 和分词器。只重跑 CPU 决策。
python -m scripts.refund_reproduce reports/replay-q8

# 已有第二轮 paired/adapter.safetensors、heads.json 和基座。重新合并和拟合。
python -m scripts.refund_reproduce reports/rebuild-q8 --stage rebuild

# 从基座开始，另需匹配的 NVIDIA 驱动与 PyTorch。此模式会使用 GPU。
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.57.6 nvidia-ml-py==13.620.70
python -m scripts.refund_reproduce reports/train-q8 --stage train
```

`rebuild` 使用原实验的适配器和训练头，`train` 使用自己生成的版本。若 `rebuild` 在完成量化后、写入 `fit.json` 前因内存不足退出，待资源恢复可用原命令附加 `--resume-fit`。先校验量化模型和训练记录，再复用已完成的训练及校准向量。其他阶段若中断，使用新输出目录。比较文件逐条检查路径、是否保留、调用数和 token 数。计时与浮点分数可另查逐条记录。

用重建出来的模型预览时，指定同一次重建的锁定文件和 CPU 目录。若只重跑决策，`--cpu` 应指向当时实际使用的权重目录。

```powershell
python -m scripts.refund_preview --experiment reports/rebuild-q8 --cpu reports/rebuild-q8/reports/specialize/cpu --mode combined --review 'SNZ001 这袋猫粮破了个小口，给我退15元吧。谢谢你们。'
```

要检查离线页面，另装 `.[browser]`，使用已安装的 Edge 或 Playwright Chromium。在源码根目录运行下列命令。检查包括六种宽度、案例切换、离线加载和 1,760 条 DOM 决策。

```powershell
python -m scripts.refund_browser output/LLMGuard-Q8.html --channel msedge
```
