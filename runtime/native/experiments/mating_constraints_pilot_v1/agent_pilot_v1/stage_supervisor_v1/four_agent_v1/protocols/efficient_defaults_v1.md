# v1 新运行默认效率优化

用户于2026-10-25明确要求保留已验证的两项优化。新运行默认使用 `ops/launch_efficient_v1.py`；CPU依赖已准备时使用 `run_efficient_v1.py`。参数沿用原入口，仍是四角色 v1，不增加 agent。

## 默认启用

1. 原 `workflow_efficiency_v1.EfficiencyMixin`：同消息内完全相同的大段JSON值只保留一份，每轮校验可无损还原；图片及原指令不变。
2. 同扩展的状态派生动作约束提示：审批是否仍有效、当前可复核token、经验是否已查阅、不同动作的证据ID类型和文本长度要求。提示不替agent做几何/审批决策，不改写动作参数，不绕过检查。
3. `geometry_preparation_v1`：仅修整独立检查子进程内，复用完全相同网格的实体/空间查询准备，并延迟创建未使用的查询结构。不复用执行器结果、不缓存通过结论、不跳检查；图像和数值测量保持原样。详见 `protocols/geometry_preparation_v1.md`。

沿用已验证范围：上下文去重和动作提示应用于全局/装配角色；MM和TRELLIS的专职快照保持原样。四角色继续使用 `geometry_consistency_v1` 的正常舍入语义。

模型、生成参数、图片、结构/碰撞/接触/导出门槛、角色隔离、B/GT限制及资源预算不改变。新入口不继承本例专用的上游禁止执行限制，因此正常新样例仍可由MM/TRELLIS执行原生成流程。

## 初始化与历史保护

- 只为全新的空白运行冻结 `geometry_consistency_v1`、`workflow_efficiency_v1`、`geometry_preparation_v1` 和 `efficient_entry_v1` 绑定及相关源码；重复初始化或升级已有策略/尝试/事务的运行会被拒绝。
- 既有通用入口运行如果没有 `geometry_preparation_v1` 绑定，保持原检查后端，不自动补写策略；已绑定但版本不匹配时拒绝继续。
- `efficient_entry_v1` 将新通用控制器与旧实验专用控制器区分，避免误用通用入口丢掉专用运行的保护。旧运行可只读查询状态，实际运行仍使用其冻结入口，不静默迁移或恢复暂停。
- 原 `run_current.py`、`ops/launch_current.py`、几何措辞策略、效率试跑入口及所有历史release不修改。它们仍是历史兼容入口，当前新运行默认以本说明和根README为准。
- `status` 和未传 `--send` 的运行请求不会发送模型请求；`init`/`init-new`只初始化，不生成。真实执行仍需要明确 `--send`。

## 使用

```bash
python ops/launch_efficient_v1.py init-new --preview /absolute/path/to/approved_preview --gpu 3 --run-name example_v1
python ops/launch_efficient_v1.py run --run-name example_v1 --send
python ops/launch_efficient_v1.py status --run-name example_v1
```

路径/GPU/运行名须替换成实际已批准输入及分配；示例命令不是启动授权。定制新运行可使用 `initialize_efficient(initializer, ...)` 和 `efficient_defaults_v1.Controller`，但不能借此替换旧运行的专用控制器。

原试跑只验证固定上游的单例下游流程：25→14请求、785.13→575.21秒、914612→454087已报告token；不等于重新生成质量或所有新类型成功率已验证。保留原试跑，不默认重跑。本次默认接入只做离线测试及日志/只读检查分析。

几何准备复用另用同一修整输入完成ABBA四轮CPU对照：完整检查均值77.90→73.84秒（减少约5.2%），峰值RSS均值7.83→5.59GiB；数值回执除展示路径外完全相同，4张检查图片的解码像素完全相同。不是全流程或多样例提速证明，也没有重新生成。原审批、区域预检、装配及导出重载检查不变，未启用渲染缓存。
