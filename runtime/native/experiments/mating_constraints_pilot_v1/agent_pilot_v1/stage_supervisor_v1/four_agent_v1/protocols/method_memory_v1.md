# v1 方法级经验库：取消长期案例层

本策略仍为四角色 v1。新运行入口为 `ops/launch_method_memory_v1.py`；带预览确认和可见进度的入口为 `ops/confirmed_method_memory_v1.py`。继承此前的 TRELLIS 主体审核、B 引导装配、自编验收及关键产物交付，不改变几何验收或角色权限。

## 唯一活跃方法主库

新入口使用 `four_agent_v1/method_memory_v1/structured_v1`。旧 `memory/` 是冻结的兼容来源，新入口不再向它写入。旧运行和旧 release 不升级，也不续跑。

新库只有 `records`、`programs`、`indexes`、`manifests`、缓存、版本入口与写锁；没有 `cases`、`originals`，没有案例映射、案例 ID、逐次证据列表或旧工作区路径依赖。四角色 `catalog.json` 只作为初始化兼容快照，规范正文仍是唯一更新真源。

方法保留 ID、版本、所有权、问题标签、条件、步骤、代码、相关方法引用。`validation_summary` 只有验证等级、出现过的结果种类、验证范围、已知失败教训和限制，不保留每次尝试，也不统计成功率。

## 更新与认证

- 新方法执行后记录方法与代码；已有方法执行只更新方法级结果摘要。
- 相同方法的重复反馈是集合归并，不增长历史事件列表；失败不会抹去已有成功，成功也不会清掉失败提示。
- 新方法版本仍按定义/代码哈希区分；修改条件或实现需新候选，同 ID 冲突不覆盖。
- `MethodLibrary.certify` 必须由当前运行验证器确认实际执行关联、独立通过回执和 accepted 审核。运行未完成不能提升为 completed_run_validated；手工记忆和 MM 二维先验不能据此自动认证形状恢复。
- 当前运行仍保留 attempts、diagnostics、experiences.evidence_ids 等实际执行记录。这些是本次验收所需，不复制进经验库，最终归档仍遵循已有精简交付规则。
- 对冻结调用接口，适配层返回空的兼容字段，状态 commit 前移除旧 case_ids 字段；不创建替代案例表、事件 ID 表或逐次证据仓库。
- 历史自动认证名称 validated_on_completed_case 迁移为 completed_run_validated；自定义历史验证标签作为限定说明保留，不自行升级。

## 检索、指针和发布

继续复用 owner/stage/issue/tag/token 倒排索引、owner+id+method_version 引用、有限跨角色路由和当前证据签名缓存。详情只返回方法及可提供的库内程序，不再有 case_offset 分页。

发布到新的方法主库，锁内合并方法级摘要，不降低验证程度，不保存运行身份或回执列表。同定义冲突会阻止归档，保留当前运行文件供解决。发布后便携导出同步更新；导出只是快照，不是第二个写入真源。

## 迁移

```bash
python -B ops/migrate_method_memory_v1.py
python -B ops/migrate_method_memory_v1.py --apply
python -B ops/migrate_method_memory_v1.py --audit
```

先预览，应用时核对来源版本。新库在临时目录生成，核验全部方法和代码后原子发布；历史来源库和所有旧运行保持不变。不会删除用户的最终模型、MM 图或 TRELLIS 产物。后续初始化直接复制新主库，不重新导入旧案例。

报告位于 `reports/method_memory_v1/`。离线验证不调用模型，不生成或修改几何。
