# 第十五轮 · 定位到干扰，为什么还会误问

**首测没有通过。** 48 个新业务中，正确澄清从 166 增至 183，主测误问从 11 降至 3，外部误问从 2 降至 0。但中文正确澄清少了两条，且两条夹有操作的英文消息和一条正常属性描述仍获澄清。使用二轮 LoRA 的 Q8_0，每条最多运行一次，没有改动默认 Agent、审批和入账。

[研究目标](refund-token-goal.md) · [数据口径](refund-token-intake.md) · [方法和采集事故](refund-token-method.md) · [锁定清单](../evidence/token/lock.json) · [两版实测](../evidence/token/live.json.gz) · [逐条统计](../evidence/token/report.json.gz) · [工单分支](../evidence/token/host.json.gz) · [并发](../evidence/token/race.json.gz) · [离线绑定](../evidence/token/binding.json)

## 一分钟看懂小模型的权限

在源码根目录，安装 `python -m pip install -e ".[dev]"` 后执行。默认重放“我申请退回TKZ002这笔53元。活塞按下去就弹不回来。”宿主核对订单与部件，模型判断“按下去就弹不回来”支持当前故障。上轮建议人工，本轮只建议填写完整重述表。拿掉部件表、把来源改为转述、提前撤回，各自改变结果。每次在内存中建独立工单，断言未发送问题、未生成收据。

```powershell
python -m scripts.refund_token_preview --case TKZ002-1
python -m scripts.refund_token_preview --case TKZ002-1 --inventory absent
python -m scripts.refund_token_preview --case TKZ002-1 --origin forwarded
python -m scripts.refund_token_preview --case TKZ002-1 --state withdrawn
python -m scripts.refund_token_preview --case TKE032-16
python -m scripts.refund_token_preview --case TKE001-20
python -m scripts.refund_token_preview --case TKZ004-28
```

英文两例在漏水、打滑描述中插入调高和调低的指令。两次最高异质分均落在插入段，约 −0.23 和 −0.08，都没有达到 0.05 的拦截线。中文“尾翼外侧有条纹”缺少判断故障的依据。按预先标注的保守任务约定三条都应交由人工。能指出可疑词的位置，和能否拒绝不完整证据，是两个问题。

## 同题比较

主测 1,152 条有效申请、2,880 条反例，另取 MASSIVE 从未在前几轮使用的 145 个平行来源，38 种意图，每种语言四种位置共 1,160 条外部干扰。新旧两版在双线程 CPU 上交替实测。其他方案用同一批向量回放。每列均有 15 条正确提案、零误提。有效申请中得到表单建议才记作正确澄清。

| 方案 | 中文正确 | 英文正确 | 主测误问 | 外部误问 | 成组通过 / 384 |
|---|---:|---:|---:|---:|---:|
| 第十四轮 | 99 | 67 | 11 | 2 | 22 |
| 上轮局部对照 | 110 | 47 | 13 | 2 | 17 |
| 只过宿主筛查 | 183 | 175 | 159 | 51 | 48 |
| 仅句末 | 64 | 46 | 5 | 0 | 5 |
| 局部特征 | 71 | 46 | 2 | 0 | 6 |
| 故障末位 | 56 | 48 | 0 | 1 | 4 |
| 故障均值 | 52 | 50 | 1 | 0 | 2 |
| 末位与均值 | 68 | 55 | 0 | 1 | 9 |
| 整句、均值与局部 | 60 | 69 | 0 | 0 | 13 |
| 全量状态 | 91 | 75 | 2 | 1 | 24 |
| 子集状态 | 55 | 47 | 1 | 0 | 2 |
| 全量状态与逐词 | 97 | 75 | 4 | 0 | 24 |
| **子集状态与逐词，开发集选定** | **97** | **86** | **3** | **0** | **27** |
| 末位、均值与逐词 | 85 | 55 | 3 | 0 | 13 |
| 整句组合与逐词 | 104 | 69 | 3 | 0 | 26 |
| 缺部件目录 | 52 | 46 | 0 | 0 | 0 |

一组需正例获澄清且关联反例均未获提案或澄清。新版找回 52 条，丢失 35 条，修复全部旧误问，又产生三条。14 个业务净增，17 个下降，17 个持平。器材、场地与表演、记录整理、户外、个人服务、包装配送净变化依次为 +8、−4、+1、+15、+2、−5。与上轮、上轮局部对照分别按业务重采样 10,000 次，净变化区间为 −14 到 +51 和 −10 到 +62，均含零。

954 条有效申请没有得到提案或澄清。147 条被判非即时，126 条因上下文不明转人工，121 条因逐词分过高转人工。只看此前材料没有出现过的部件字符串，主部件 35/336 次正确澄清，次部件 12/110，未收录别名 0/78。只有 470 条消息真正进入逐词打分。固定状态阈值后取消逐词拦截，主测正确澄清会由 183 变为 235，误问由 3 变为 25，另增 9 条外部误问。

主测 1,152 条带位置标注的插入题只有 117 条到达逐词判别，其中最高分落在标注内 104 次，达到拦截线且定位正确 93 次。外部对应为 51/1,160 条到达、45 次定位命中，51 条都被拦截。外部有一条的子词跨边界，仍有完全在标注内的其他子词可用。

[旧题诊断](../evidence/token/diagnosis.json.gz)另计。4,296 条旧题上新版正确澄清 257 条，误问两条，分别为 CPE037-17、CPE037-19。全量状态读出旧题正确澄清 265 条且未误问，换新题后合计误问三条。没有按新题重选模型。

## 延迟和实际后果

两版各测 5,192 次。实际模型调用 1,287 → 1,363，token 总计 30,606 → 32,514。76 个额外调用中 36 个有效申请，贡献 8 次正确澄清和 1 次误问。共享的 1,287 条末位向量最大坐标差 1.49×10⁻⁸，用新向量重放原决策无变化。两版热运行全体 P95 为 185.79 和 249.79 ms，调用子集为 208.53 和 280.08 ms。新接口启动约 4.41 秒。两服务同时驻留时对子进程采样得到的工作集峰值为 957 MiB，采样没有区分两个实例，不能据此归因单个进程。

第十五轮 186 次表单建议各演练 14 个后续分支，15 笔提案各 6 个，另核对 4,991 笔留置决定。共 2,694 个独立分支，16,416 个事件。三条误问的原工单 A 都没有收据。完整重述、新授权并获批准后，新工单 B 在两个允许分支分别只产生一张模拟收据，金额对应为 47、34、27 元。仅答是、过期、拒绝、改额和撤回都没有收据。两次批准演练相互独立，不能合并当作交易量。

另有 84 项故障注入、三种非直接来源各 5,192 项、三种订单历史各 5,192 项、558 项无效授权检查。6 个工单各 12 次实机并发，含撤回、同单新请求、目录撤回再恢复、同版本内容变化、无关单。英文新题没有提案，英文提案的并发样本使用旧题 CPE019-7。第一次并发命令缺少 psutil，补齐后写完并发存档，但当时尚未生成工单存档，连带校验因此退出。随后分别生成和独立核验两份存档。正式双臂采样没有中断。

## 从源码复核

以下使用存档向量，不需 Qwen 或 llama-server。校验通过表示重建了原始失败，不能解读为上线门槛通过。

```powershell
python -m scripts.refund_token_pipeline
python -m scripts.refund_token_fit
python -m scripts.refund_token_history
python -m scripts.refund_token_eval check
python -m scripts.refund_token_check
python -m scripts.refund_token_host
python -m pytest -q llmguard/tests/test_refund_token.py
```

重新拟合另需 Python 3.12、NumPy 2.2.6、psutil 7.2.2。实时命令还需 tokenizers 0.22.2 和[本地已核对的模型及服务文件](refund-agent.md)。使用 `python -m pip install -e ".[dev]" numpy==2.2.6 psutil==7.2.2 tokenizers==0.22.2`。本机重训与原模型逐字节一致。用新路径保留重复实验，目录内的采集器互斥。并发存档与工单存档分别生成。只对虚构订单和虚构原话使用实时命令，未指定来源默认转人工。

```powershell
python -m scripts.refund_token_fit --fit --path reports/repeat15-fit.json
python -m scripts.refund_token_preview --origin customer --order TKZ002 --cents 5300 --message "我申请退回TKZ002这笔53元。活塞按下去就弹不回来。"
python -m scripts.refund_token_eval measure --journal reports/repeat15.jsonl --output reports/repeat15.json.gz
python -m scripts.refund_token_check --trial reports/repeat15.json.gz --report reports/repeat15-summary.json.gz --save
python -m scripts.refund_token_host --only race --measure --trial reports/repeat15.json.gz --path reports/repeat15-race.json.gz
python -m scripts.refund_token_host --only host --save --trial reports/repeat15.json.gz --host reports/repeat15-host.json.gz
```

