# v1 agent 自编装配验收入口

此策略只绑定**新运行**，不升级旧 release，不改签 13674 的历史 complete。
新运行入口为 `ops/launch_authored_acceptance_v1.py`，确认预览后前台入口为
`ops/confirmed_authored_acceptance_v1.py`。初始化 `initialize_authored`，控制器 `Controller`。
仍是 MM、TRELLIS、装配、全局四角色。已有不确定细节、B 引导比例适配、无材料预算、
正常浮点舍入和效率策略保持不变。本次不启用任何模型调用或 GPU 生成。

## 一条完整的自主路径

1. 装配 agent 结合授权的 A/B，选择接口，识别目标连接必需的关系。
2. 查本角色经验；不足时自行编写解法，同时编写缺失的验收测量程序。
3. 接口候选通过、必要的修形完成后，调用原 `execute_stage` 的
   `operation="register_acceptance"`，提交 `parameters.definition`、当前快照的
   `parameters.evidence_token`、`code`。证据 token 避免新诊断下误用旧动作缓存。
   这是保存不可变合同与程序，不是多一轮全局审批，也不算新实验进展。
4. 执行原装配动作，原有平台检查照常。通过后，受控执行器自动运行新验收；
   验实际选中姿态、重载 GLB 和针对性反例，并在打乱次序/共同刚体变换下复测。
5. 新验收与旧验收取交集；任一失败都不能被自报通过覆盖。
   结果、失败原因进入当前 receipt，装配 agent 按原 `target_fit` 自审。
6. 全局在**原最后一次交接**中审核“是否覆盖真正的连接目标”，不是只确认清单全勾选。
   漏了关键关系就退回装配 agent 补写。面贴住但功能连接未验证不能称完整装配成功。
7. 执行过的验收程序、合同和成功/失败案例保存到既有装配经验库。
   后续通过 `read_method` 直达程序，重估参数、重新注册和执行，不能照搬旧通过结论。

## 合同和程序接口

定义为 `agent_acceptance_v1`：`name, goal, conditions, exclusions, requirements,
parameters, counterexamples`，连同 `schema` 共八个字段。完整字段规则在角色系统提示中；
`requirements` 含每项的 `id, description, unit, min, max`，最多 8 项。
单位支持 mm、degrees、mm2、mm3、dimensionless；区间必须预先写明正常导出容差。
修改已有方法时要说明 `change_reason`；旧定义和失败证据不覆盖，最终审核可看修订前条件。

程序（至多 16000 字节）从 `/input/request.json` 读取 `cases:[{id,A,B}]`，
对应的 `.npz` 含实际网格 `vertices, faces`，单位 mm，A/B 在共同坐标系。
另有 `parameters` 和 `requirements:[{id,unit}]`，不提供期待结果、阈值、正反例标签。
程序不得依赖世界绝对坐标，须从网格/面索引种子/几何尺寸推导关系。
每个样本输出到 `/work/measurements.json`：

```json
{"measurements":[{"case_id":"opaque_id","values":{"relation_id":{
  "value":0.002,"A_faces":[1,2],"B_faces":[3,4]
}}}]}
```

这仅是输出格式，不是本例的孔位、姿态或预写解法。
必须逐样本逐关系给出有限数值和实际 A/B 网格支撑面；宿主按冻结区间判定。
不能输出 `passed`、修改阈值、改模型或读取预期答案。缺项、重复 ID、非有限值、
非法支撑面、恒真结果、共同刚体变换后不稳定都失败。

每个反例包含 `id, reason, violates, rotation, translation_mm`，对已装配 A 应用
`vertices @ rotation.T + translation_mm`，B 不动。每条关系至少有一个应拒绝的反例。
选错孔、沿接触面错移、方向错配比单纯拉远更能检验连接语义。
程序可写任意受限数值几何测量逻辑；当前反例工具是**刚体错装**，不宣称覆盖形变、
装配路径、强度、完整动力学或所有物理问题。能力不足须明确反馈，而不是放宽成成功。

## 边界与版本

- 强制范围是 generic relation 装配；既有强类型装配继续原验收。本次未把这套入口扩展到 MM/TRELLIS。
- 沙箱输入仅为本次授权 A/B 网格和有界参数；不挂载完整工作区、GT、凭据或检查器。
- 现有 bubblewrap/seccomp 数值沙箱，输入只读、无网络、每次 90 秒，两次执行。
- 方法绑定当前实体、尺度、候选、B、诊断版本和冻结代码。换输入/方法必须重新注册；
  导出或报告改动使审核失效。未注册、未执行或未明确审核覆盖，generic 装配不能 complete。
- 最终 `approve_handoff` 增加 `acceptance_review`，包含 `method_id, report_sha256,
  covered_requirements, goal_coverage, reason, unresolved_critical`。
  只有已验证当前报告、覆盖所有必需关系且无关键未解决项，才能走原全局接受逻辑。
- 面支撑和反例只是检验手段，**agent 自写算法由执行器重跑，不等于算法本身获得独立证明**。
  全局仍须根据 A/B 证据判断有没有漏关键关系或把条件写得过宽。
- 经验仍在所属角色库中，`diagnostic` 类型、不可直接 `execute_known`。
  验证只属于已执行案例，不升级成普遍有效；失败也保留。
- 这项改进不自动重跑旧案例，也不把离线测试当真实四 agent 自主适配已成功。
