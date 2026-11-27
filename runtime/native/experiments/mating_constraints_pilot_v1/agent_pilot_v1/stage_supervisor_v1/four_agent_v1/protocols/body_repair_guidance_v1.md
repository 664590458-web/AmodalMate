# v1 主体辨识、B 辅助审核与几何修正

## 范围

只面向新运行。保留四角色、短 prompt、独立检查、方法库、关键产物交付和原总预算。不改旧运行、旧 release、旧审核结果，不自动恢复 01829 或重跑 00000。

新单例入口：`ops/launch_body_repair_guidance_v1.py`；确认并显示进度：`ops/confirmed_body_repair_guidance_v1.py`；串行两卡常驻：`ops/serial_body_repair_v1.py`。旧入口仍只用于对应冻结策略，不能用来宣称启用了本次改进。

## 局部细节与主体变化

在已有 MM、TRELLIS、cleanup、solid 审核中附带短 `body_assessment`，不增加一次审批：

```json
{
  "classification": "main_shape_defect",
  "evidence": "实际图中的主平面和轮廓出现大面积异常，而不是不影响主体的局部细节",
  "repair_action": "mm_geometry_prior"
}
```

- `consistent`：主体成立。
- `local_detail`：不改变主体的合理局部未知细节；说明为什么不影响主体。
- `main_shape_defect`：主体缺陷；不能接受，必须给出修正方向。
- `unresolved`：主体判断尚未解决；先定向诊断，不能当作已确认主体通过。

修正方向：`none`、`mm_geometry_prior`、`mesh_geometry`、`diagnose_geometry`、`targeted_regeneration`。选择重生成时需简述为何几何修正不合适。这里不以字符串关键词自动识别图像，也不保证 agent 永远不会误分类。

保留小螺钉、浅纹等局部未知细节的容错；大面积凹陷、主体轮廓断裂、错误主平面、大附加薄片不能仅以“隐藏处未知”放行。不恢复固定比例、材料变化百分比等硬门槛。

## 全局现在真的能参考 B

在已有全局快照中，控制器从本次 `input_B/B_full.ply` 生成六视图及基础边界信息，并与冻结输入哈希绑定。只缓存一份小图与摘要，不复制旧案例、不读取 A GT、不使用 GT 装配姿态。六视图在 B 自身坐标系，不是 A/B 配准结果。

全局在 MM/solid 原有交接审核中提交：

```json
{
  "partner_review": {
    "token": "当前global_partner_evidence.token",
    "observations": ["B上实际观察到的配合面/开口"],
    "constraints": ["对A主体或开口的有依据约束，或明确标为条件假设"],
    "uncertainties": ["不能仅凭B确定的A隐藏细节"]
  }
}
```

若 MM 主体需要修正，全局可直接在已有 `rollback(target="mm")` 上附带同结构的 `b_guidance`；或在已有咨询、恢复 MM 动作中附带。该反馈绑定当前 MM 版本与 B 哈希，换版后不能当作对新结果的复核结论。MM 自己拟定修正方案和程序，全局不替 MM 写几何。

这是用户新授权的 **B 辅助上游审核**：MM 不直接读取原始 B 文件/图片，但会收到全局基于 B 的事实与约束。因此后续上游结果应明确标为 B-informed，不能再称严格 A-only 对照。旧的任意 B 诊断转发、GT 访问仍被禁止；共享任务卡按 B-exposed 处理，仅显式反馈入口可给 MM。

B 有孔不必然证明 A 有孔，但生成 A 没孔也不能证明目标是封盖。若两个解释竞争，保持不确定并诊断，不得为了当前结果通过而改写目标。

## 拒绝当前产物不等于结束任务

```text
发现主体缺陷
  → 审核拒绝当前产物
  → MM：二维geometry_prior / TRELLIS：当前阶段CPU mesh修正
  → 独立检查与同一缺陷的修前修后复核
  → 主体成立才转交
```

MM 使用现有 `geometry_prior` / `agent_geometry_v1`。TRELLIS 使用现有 `execute_stage(operation="novel")` 生成 `/work/repaired.npz`，或适用的 `execute_known`；保留代码沙箱、当前证据、经验查阅、原检查和角色权限。连在主体上的缺陷不等于不可修，但不能无证据盲删。

本次修正次数统计的机制错误：原预算按阶段累计，TRELLIS CPU `novel/known/reinspect` 也可能被“两次生成”拦住。新策略只把该阶段 `default` 新生成计入生成次数，实际 `import` 与 CPU 修正不占 GPU 生成额度；总时间、模型请求、token 和无进展保护仍照旧。不能通过修正入口再次调用生成器。

全局要因几何原因暂停未解决的主体时，在原暂停动作说明 `repair_disposition={attempted,reason}`：已执行的修正结果，或目前不能进行有意义安全尝试的具体证据。不能只说“两次生成用完了”。接口/墙钟等硬执行失败仍可安全暂停，不强制执行无依据的修形。

## 验证边界

离线测试验证权限、版本绑定、审核分支、工作包、生成/CPU额度分离和原流程兼容；并不证明圆盘或球体已经修好。真实效果需要另开新运行验证，不静默补签历史失败。
