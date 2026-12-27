# 第 18 轮 · 联合头在什么条件下有用

[原验收约定](refund-focus-plan.md)保留在案。40 组中英文业务，80 张语言工单，480 条有效申请、1,600 条主测反例和 960 条外部表达反例。所有业务数据均为合成。外部表达只提供反例素材。

| 冻结路径或消融 | 正确澄清 | 误问 | 正确提案 | 误提 | 模型调用 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第 17 轮历史建议 | 83 | 1 | 3 | 0 | 950 |
| Focus | 103 | 1 | 3 | 0 | 732 |
| 去掉联合头否决 | 121 | 1 | 3 | 0 | 732 |
| 只用新增宿主范围放行 | 177 | 261 | 3 | 0 | 732 |

**零误问门槛未过。** FCE027-7 把放慢运行的附加操作夹进故障句中，历史 Bridge 和 Focus 均误问。按双语业务重采样 10,000 次，相对 Bridge 正确澄清净增 20，95% 区间为 [10, 31]。中文净增 11，英文净增 9，16 个业务改善、2 个退步、其余持平。Focus 仍遗漏 374 次有效申请。该组证据不足以启用研究路由。

## 区分模型打分和能够改变结果的样本

新增范围包含 356 条消息，96 正、260 负。只有 40 条通过前序一致性判断，且全部是正例。联合头允许 22 条，额外拒绝 18 条。取消它可找回 18 条且没有增加本组误问。原来每种语言各 11 条开发反例只经过了部分检查。补上事件、描述、附加任务、离群峰值及状态门后，中文仅剩 2 条、英文 0 条。冻结阈值不能据此视为已经充分校准。后续复核发现，移除这一否决后，已退款的 AUZ002 也会误问。

原成组指标只要求标准申请成功且指定主测反例不出错，未包含反向附加任务。修复版将 `reverse_task` 的 80 条反例补回校验，结果未变。Focus 的成组通过数为 24，去掉联合头为 32。这项指标不能代表所有申请改写都受支持。历史题面锁没有单列原评分脚本，原脚本由 Git 快照保留。第 20 轮预先锁定评分器和执行依赖。

## 离线复现

在源码根目录安装基础依赖后执行。默认模型命令只加载冻结权重。重训、实机与交接环境见[修复说明](refund-repair.md)。

```powershell
python -m scripts.refund_focus_model
python -m scripts.refund_focus_eval check fresh
python -m scripts.refund_focus_eval check held
python -m scripts.refund_focus_history
python -m scripts.refund_focus_check
python -m scripts.refund_focus_host host
python -m scripts.refund_focus_host race
python -m scripts.refund_route_review
python -m scripts.refund_repair_report
```

打开 `output/LLMGuard-Review.html`，选择“第 18、19 轮”，搜索 FCE027-7 看旧误问和后续前向峰值，再搜索 FCZ010-2 查看放弃一条有效申请的代价。逐条对照来自 `evidence/sequence/focus-fresh-live.json.gz` 与 `focus-fresh-report.json.gz`。第 19 轮沿用了这些旧题，详见[完整对照](refund-dual.md)。
