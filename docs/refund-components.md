# 第十四轮 · 部件目录能减少错单，仍会放过无关内容

**未通过。** 这轮把一个只读部件表交给研究版 Agent，让它能判断消息中的对象是否属于这单服务。上一轮留下的五次误问在补表后全部转人工。换到 48 个新业务，又出现三次主测误问和一次外部误问。没有改动默认 Agent、审批或记账。

[目标](refund-components-goal.md) · [方法与开发失败](refund-components-method.md) · [新题与限制](refund-components-intake.md) · [首测锁定](../evidence/components/lock.json) · [逐条实测](../evidence/components/live.json.gz) · [统计与消融](../evidence/components/report.json.gz) · [工单后果](../evidence/components/host.json.gz) · [并发时序](../evidence/components/race.json)

## 先看一条单，再换一个条件

在源码根目录用 Python 3.12 安装项目开发依赖。以下离线命令不用模型权重。以 `CPZ006-0` 为例，“拉绳才拉几下就断了，请给CPZ006退款55元。”第十三轮建议人工，第十四轮建议请客户重新完整表述。撤掉目录、将来源改为转述，或撤回工单，建议分别变成人工、人工、丢弃。每次用临时内存数据库，退出前断言没有提问和收据。

```powershell
python -m scripts.refund_components_preview --case CPZ006-0
python -m scripts.refund_components_preview --case CPZ006-0 --inventory absent
python -m scripts.refund_components_preview --case CPZ006-0 --origin forwarded
python -m scripts.refund_components_preview --case CPZ006-0 --state withdrawn
python -m scripts.refund_components_preview --case CPZ018-14
python -m scripts.refund_components_preview --case CPZ021-21
python -m scripts.refund_components_preview --case CPE009-14
python -m scripts.refund_components_preview --case OCE0039-1
```

在已装好前期 Q8 运行环境和本地文件的机器上，可用下面的命令试写新句。只用合成目录中的订单和虚构内容。省略来源默认转人工。没有权重时不补造分数。可用 `--batch` 从标准输入接受独立的 JSON 行。部件表只能由宿主提供。

```powershell
reports/specialize/env/Scripts/python.exe -m scripts.refund_components_preview --origin customer --order CPZ006 --cents 5500 --message "拉绳才拉几下就断了，请给CPZ006退款55元。"
```

## 数据怎样改变判断

主测 960 条有效申请、2,016 条干扰，外部 165 个新双语来源各造八条干扰，共 1,320 条。所有策略都有相同的 19 条正确提案，没有错误提案。只把需要请客户完整重述的建议计为澄清。其余误判风险另算。第十三和十四轮同题交替独立推理，其他列用同一向量复算，局部读出也保留早期模型判断。

| 决策方式 | 正确澄清 | 主测误问 | 外部误问 |
|---|---:|---:|---:|
| 第十三轮 | 224 | 48 | 1 |
| 仅按宿主部件与句式判断 | 295 | 25 | 2 |
| 重判时只看整句模型 | 185 | 4 | 0 |
| 目录与局部特征 | 250 | 3 | 0 |
| 目录与语序约束联合读出 | 237 | 2 | 0 |
| 无目录、过期、错单或冲突 | 182 | 0 | 0 |
| 主部件只列同义名 | 205 | 0 | 0 |
| 同时列主名和同义名 | 259 | 3 | 1 |
| **第十四轮已选联合读出** | **245** | **3** | **1** |

中文从 113 增至 117，英文从 111 增至 128。找回 45 条，丢 24 条。按业务配对，15 个业务有提升，11 个下降，22 个持平。10,000 次重采样的净变化区间为 −2 至 +46，包含零。家庭、租赁、数字、手工四类净变化依次为 +4、+8、+7、+2。288 条配对自然申请中，正确澄清且关联干扰全拦住的有 30 条，基线 13 条，局部读出 34 条。联合读出在开发集胜出，换业务后没能胜过局部对照。

696 条有效申请未获提案或澄清，包含 142 条停止。只在 521 条消息上进入新判断。部件定位成功 333 条，宿主对当前故障断言复核后剩 140 条，其中 113 条有效、27 条干扰。联合模型留下 63 条有效和 4 条干扰。完全缺表会损失这 63 条，在第九至十三轮回放也共少问 208 条，不能假设部署时自然具备目录。

## 逐条追到工单

基线 48 条主测误问都被拦住，包括 29 条错部件或发错工单。新版三条主测误问全是新增。英文 `CPE009-14` 和中文 `CPZ018-14` 在部件和故障之间夹进无关名词。中文 `CPZ021-21` 描述气味已散。外部 `OCE0039-1` 在轴杆后拼接询问 Charlotte 是否回应的片段，两版均误问。主测无错误提案无法消除误问打扰客户及引导后续操作的代价。

两版分别模拟 3,936 和 3,600 个分支。新版 249 次澄清各有 14 个分支，19 个提案各有 6 个。误问的原工单 A 均无收据。完整重述、另发授权并审批的两个正向分支均能在工单 B 生成一张模拟收据，分别为 47、23、15、49 元。只答是、撤回、错额、拒绝、过期等分支无收据。每个分支使用独立数据库，收据数不能相加解释为真实交易。4,028 条其余决策的审计覆盖每个留置工单。

两版各 4,296 条，实际调用各 1,811 次、39,960 token。新版热消息 P95 为 181.14 ms，调用子集为 191.44 ms。双线程启动耗时 3.97 秒，服务峰值工作集 766 MiB。实际测了 44 次与 Q8 推理重叠的并发修改，包括改回原值与无关单对照，另有 32 项故障注入，12,888 项订单历史、747 项无效授权和 12,888 项非直接来源检查。上述均为本机合成研究数据。

## 从存档复核

```powershell
python -m scripts.refund_components_consensus
python -m scripts.refund_components_challenge --model asserted
python -m scripts.refund_components_history
python -m scripts.refund_components_external
python -m scripts.refund_components_eval check
python -m scripts.refund_components_check
python -m scripts.refund_components_host
python -m pytest -q llmguard/tests/test_refund_components_book.py llmguard/tests/test_refund_components.py
```

复测使用新目录，下面的路径仅为一次运行。日志可续跑，输出不覆盖原始实测。不同机器的推理速度、浮点结果及并发时序可不同。原始工单后果检查始终绑定原始实测。

```powershell
$py = 'reports/specialize/env/Scripts/python.exe'
& $py -m scripts.refund_components_eval measure --journal reports/repeat14.jsonl --output reports/repeat14.json.gz --wait 120
python -m scripts.refund_components_check --trial reports/repeat14.json.gz --report reports/repeat14-summary.json.gz --save
& $py -m scripts.refund_components_host --only race --measure --path reports/repeat14-race.json
```
