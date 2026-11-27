# TRELLIS 视觉准入（显式绑定候选）

本轮保留 TRELLIS agent 的几何先验/网格修正能力，只改变原始 TRELLIS
阶段的审核目的。候选之后的 B 引导接口修复是另一条路径，不替代此能力。

## 审核标准

- 技术准入、文件/产物哈希、观察 A、已接受 MM 与当前多视图仍须有效。
- 主要形状合理，无已知明显主体缺失、严重变形、关键开口封堵或异常连接。
- 做过网格修正时，自动附上同一运行中修正来源的历史多视图，并核验前后证据；
  在已有类别说明中评估修改效果和整体保留，不增加一次模型审核。
- 不能把关键位置看不清或已发现的真实缺陷直接判为通过。
- 缺少圆度、平面度、间距、对称性、全孔壁覆盖、远处数值保真证明，不再构成
  本阶段拒绝、警告或延期认证义务。普通小尺度不规整不强制修成理想几何。
- 数值工具仍可用于修形、定位，或排查具体可见疑点，但不再默认运行整套
  `geometry_review_v1` 数值认证包。

## 启用

在**新运行初始化**、源码冻结及 spec 哈希绑定之前使用：

```python
from pipeline_core import trellis_use, rule_delivery

spec = trellis_use.bind_spec(spec)
if rule_delivery.POLICY in spec:
    spec[rule_delivery.POLICY] = rule_delivery.binding()
```

也可运行 `.venv/bin/python -B reports/trellis_visual_admission_20261106/export_config.py`
导出 `spec_overlay.json` 与候选源码哈希；它不创建、改绑或启动运行。
overlay 中的规则投递绑定用于当前已有全量规则投递策略的版本，不要将其直接写入旧运行。

需保留已有 `workflow_convergence_v1.geometry_candidate_checks=geometry_candidate_v1`。
显式绑定 `trellis_display_ready_v1` 校验实现哈希；未绑定运行保持原行为。
不可直接修改已冻结运行 spec。暂停案例的版本迁移、未决请求核对和恢复须单独执行。
旧 `review_efficiency_v1` 数值缺陷延期机制若同时启用，配置明确拒绝，不能悄悄清空
旧缺陷账本；当前十例未启用该旧机制。

`geometry_review` 保留原五类字段，增加 `review_level=visual_admission`、
`visual_evidence` 和 `comparison_attempt`；不做修正时后者为空。
各类 `metric_ids=[]`。通过表示视觉上足够进入后续，不代表数值精密合格。
通过仍需真实 agent 审核、当前 artifact token、技术检查和有效图片；程序不自动判通过。

## 范围与兼容

- 规则、工具 schema、验证器、全局协调上下文同步使用同一策略。
- 修改前图像明确标记历史版本，不能作为当前测量。权限不增加，B/GT 仍不进入 TRELLIS。
- 模型、经验检索、生成/修正执行器、恢复次数、磁盘安全线均不改变。
- MM、清理、尺度、实体化、候选、repair、最终装配标准不改变。
- 本轮不迁移运行、不发布新正式版本、不移动标签、不启动付费实验。

## 测试

`pipeline_core/tests/test_trellis_use.py` 覆盖无测量准入、真实缺陷和证据不足拒绝、
修形前后来源绑定、文件/图片哈希、越权引用、旧模式兼容、重复规则清理、原有图片和方法
内容保留，以及诊断包在计算预约前拒绝。
离线模拟通过只说明执行链符合新标准，不意味着 10900 已通过真实视觉审核。
