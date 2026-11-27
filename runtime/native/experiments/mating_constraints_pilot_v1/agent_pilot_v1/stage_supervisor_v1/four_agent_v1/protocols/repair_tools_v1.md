# v1 局部二维几何工具与装配证据分类

## 2026-10-29 回退：当前生效机制

按用户要求，撤销新增局部覆盖机制的运行接入。正常单例、可见确认、串行入口保持不变，
但 MM 已恢复 `visible_geometry_v1`：白底绘制几何预测，整体替换原遮挡区域，保留未遮挡观测。
不再提供 `local_geometry_contract`，不再将 MM 执行/检查转发给局部覆盖 worker。
主体审核、全局 B 指导及装配 `evidence_ids` / `failure_refs` 分类保持原样。
局部覆盖专用试验与续跑入口已停用；旧运行不升级、不续跑、不改写。下文局部工具说明仅为历史记录，非当前操作指引。

本扩展仅用于显式初始化的新运行，仍是 MM、TRELLIS、装配、全局四角色 v1。
不修改已冻结运行、旧代码与旧审核，不自动恢复暂停样本。

## 二维修正

入口保持 `execute_stage(stage="mm", operation="geometry_prior", parameters={"prior":"agent_geometry_v1"}, code=..., plan=...)`。
MM 自己写脚本，输出 `/work/proposal.json`。新 schema 为 `local_visible_geometry_v1`；旧 `visible_geometry_v1` 行为不变。
具体字段与限制由快照内 `local_geometry_contract` 提供，定义见 `mm_local_geometry_v1.capability_contract()`。

- `edit_polygon` 指定缺陷区域，实际只能修改其与原始遮挡掩码的交集。
- `primitives` 仍是多边形/椭圆；`color` 是涂色，`observed_colors` 是同一几何面的可见颜色组。不是全图 top8 白名单，也不需要重画其他阴影面。
- 图元按声明顺序叠放，后面的有证据孔/面遮住前面图元。先验证未贴回观测的组合中各面的可见占据，再检查每个图元自身边/弧；材料色不能与背景/孔色归为一组掩盖孔洞。仅用于说明组合的已知图元也必须有独立可见支撑。
- 从**最初 MM 图**开始局部覆盖，只涂图元覆盖到的像素；未涂区域保留原 MM，所有已知 RGB 保持原观测。不是在失败修正上连续叠加。
- 验证使用**未贴回原观测的原始预测图元**，检查自动确定的完整图元包围盒及外扩 4 像素；agent 不能选择一个微小证据窗口规避冲突。
- 可见材料组 IoU 不低于 .95，无内部材料/颜色冲突；涂色至少有 20 个真实可见支撑像素。
- 多边形需要至少两条有真实支撑的边及非平凡几何关系；单椭圆允许作为解析曲线先验，不再为凑关系强迫虚构第二个同心结构。弧线需至少 20 个支撑像素、20px 跨度、48 个角度格中至少 12 格有支撑。遮挡边界不算物体边界。
- 显式白色图元也必须满足可见支撑，不能无依据擦除材料或凭 B 有孔就凭空给 A 开孔。
- 几何脚本仍在原 CPU 无网络沙箱执行，检查在独立子进程重算，核验代码、输入、输出与可见锁定；MM 及全局原有**整图主体审核**不变。

本工具仍只支持正交、平色、图元组合。颜色归组的语义、隐藏形状、前后遮挡关系并不能靠数值拟合证明，仍由 agent 解释和审核。它不是任意形状修复器。
`GEOMETRY_PROPOSAL_OUTPUT` 明确缺少/不合规输出；`GEOMETRY_SCHEMA` 表示 schema 错误；`LOCAL_*` 区分颜色、支持、关系、能力或拟合问题。失败保留原图，不自动放行或无限重试。

## 装配证据

`propose_region.proposal` 使用两个不同字段：

```json
{
  "evidence_ids": ["diagnostic_CURRENT", "candidates_CURRENT"],
  "failure_refs": [
    {"id": "repair_PREVIOUS", "artifact_hash": "其实际产物哈希", "reason": "说明此前怎样失败，以及新策略怎样避免重复"}
  ]
}
```

- `evidence_ids` 必须仍含当前作用域的已完成诊断/接受的候选/当前预检；不能用失败产物代替。
- `failure_refs` 最多 5 条，仅支持本运行经检查并被拒绝的 repair/assembly；上游直到 candidates 的依赖必须一致，哈希与现存文件清单核验一致。
- 失败引用是**反例**而非当前几何事实，不授权改形、不通过验收、不改变 B、不跳过全局审批。它随方案参与区域身份及审批契约绑定。
- 引用错误返回 `REGION_EVIDENCE_BINDING`，逐项给出 ID、字段、原因（未知、过期作用域、错误类型、旧基线、哈希不一致等）及可用当前引用。
- 装配/全局快照提供当前引用和最多五个反例简表；MM/TRELLIS 不获得这些下游证据。这不是经验库案例依赖，仅用于当前运行的修复审批。

## 入口与范围

- 单例：`ops/launch_repair_tools_v1.py` / `run_repair_tools_v1.py`
- 可见确认：`ops/confirmed_repair_tools_v1.py`
- 串行两卡常驻：`ops/serial_repair_tools_v1.py`

继承 body-repair 的主体审核和全局 B 指导、执行可靠性、数值舍入处理、method-only 经验库、关键产物保存以及原预算。旧入口仍可复现旧策略，不静默升级。
工具回归通过不等于真实 00000/01829 已修好；真实验证需要新运行，由 agent 自己推断、执行和审核。
