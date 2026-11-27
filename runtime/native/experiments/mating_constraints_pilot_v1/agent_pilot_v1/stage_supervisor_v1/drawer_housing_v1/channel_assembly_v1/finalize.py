import csv
from pathlib import Path

from prepare import HERE, HOUSE, RUN, TRIAL, digest, read, save


def main():
    destination = HERE / 'selection_v2'
    summary = read(destination / 'summary.json')
    review = read(HERE / 'agent_run/review_decision.json')
    scoring = read(HERE / 'independent_scoring_v1/metrics.json')
    freeze = read(destination / 'prediction_frozen.json')
    for name, checksum in freeze['files'].items():
        if digest(destination / name) != checksum:
            raise ValueError('Frozen prediction changed')
    protected = read(TRIAL / 'activation/protected_attempts.json')
    protected.update(read(HOUSE / 'three_d_continuation_v1/protected_before.json'))
    changed = [filename for filename, checksum in protected.items()
        if not Path(filename).exists() or digest(filename) != checksum]
    save(HERE / 'integrity.json', dict(protected_files=len(protected), changed_files=changed, passed=not changed))
    for manifest in [HERE / 'search_v1/release.json', TRIAL / 'evidence_review_v4/release.json']:
        if any(digest(path) != checksum for path, checksum in read(manifest).items()):
            raise ValueError('Frozen implementation changed')
    upstream = read(RUN / 'agent_run/api_ledger.json')
    baseline = read(HERE / 'review_resume_authorization/api_ledger.json')
    downstream = read(HERE / 'agent_run/api_ledger.json')
    new_calls = upstream[len(baseline):] + downstream
    usage = dict(new_external_requests=len(new_calls),
        new_reported_tokens=sum(row.get('usage', {}).get('total_tokens', 0) for row in new_calls),
        new_unknown_usage_calls=sum('usage' not in row for row in new_calls),
        historical_upstream_requests=len(upstream), downstream_requests=len(downstream),
        historical_failures_preserved=True, main_session_tokens='not_available_from_this_ledger',
        new_MM_calls=0, new_TRELLIS_calls=0)
    save(HERE / 'resource_usage.json', usage)
    selected = summary['selection']
    result = dict(status='completed_static_containment_with_limits',
        static_assembly_pass=summary['static_pass'] and review['static_containment_accepted'],
        external_review=review, numeric_checks=summary['export_validation'],
        GT_scoring=scoring, resource_usage=usage, integrity_pass=not changed,
        unique_GT_recovery=False, full_RGB_depth_protection=False, insertion_path_checked=False,
        preferred_solutions=4, other_looser_static_solutions=4,
        model=str(destination / 'assembly_metres.glb'), image=str(destination / 'key_assembly_views.jpg'),
        report=str(HERE / 'README.md'), no_zero_intervention_autonomy_claim=True)
    save(HERE / 'RESULT.json', result)
    rows = [
        ('static_assembly', result['static_assembly_pass'], '', 'complete B + engagement + exported reload'),
        ('full_B_overlap', selected['full_B_overlap_mm3'], 'mm3', 'threshold 1e-6 mm3'),
        ('engagement', selected['engagement_mm'], 'mm', 'required 75 mm'),
        ('nominal_lateral_clearance_each_side', selected['transverse_clearances_mm'][0][0], 'mm', 'envelope, not exact contact distance'),
        ('nominal_vertical_clearance_each_side', selected['transverse_clearances_mm'][0][1], 'mm', 'envelope, not exact contact distance'),
        ('preferred_pose_count', 4, '', 'symmetric alternatives; no uniqueness claim'),
        ('GT_volume_IoU', scoring['volume_iou'], '', 'fixed B frame, no GT registration/refinement'),
        ('GT_volume_relative_error', scoring['volume_relative_error'], 'ratio', 'prediction minus GT, divided by GT'),
        ('GT_bbox_center_offset', scoring['bbox_center_offset_norm_mm'], 'mm', 'not intrinsic interface-center error'),
        ('GT_sampled_surface_mean', scoring['sampled_symmetric_surface_mean_mm'], 'mm', '100000 samples each; sampling error included')]
    with (HERE / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['metric', 'value', 'unit', 'meaning'])
        writer.writerows(rows)
    method = dict(id='rectangular_through_channel_static_fit_v1',
        maturity='validated_on_one_development_case_and_synthetic_tests',
        stages=['candidate', 'assembly_search', 'selection', 'export_review'],
        applicable_when='A-only evidence establishes four supported walls, two open ends, and a validated closed material mesh; complete rigid B has known units.',
        retrieve_before_novel_work=['complete_B_static_rigid_search', 'A-only structural freeze', 'GLB reload verification'],
        procedure=['Freeze A structure, scale, nominal cavity and measured irregularities before reading B.',
            'Use channel constraints rather than a five-wall blind-pocket locator.',
            'Keep B fixed; search only A proper rigid poses. Test full B, nontrivial engagement and actual material in channel.',
            'Once engagement is satisfied, prefer closer transverse fit rather than unnecessary extra axial overlap.',
            'Retain symmetric solutions and other physically feasible but looser solutions separately.',
            'Export the selected pose, reload it, recheck full-B collision and immutable input geometry.',
            'Freeze predictions before independent GT scoring; never retune from GT.'],
        exclusions=['No blind-pocket inference from this sleeve result.', 'No automatic circular-hole repair or keep-largest-component rule.',
            'No B-driven global scale change.', 'No contact/locking/path/unique-GT claim from containment.',
            'No automatic acceptance of the nominal cavity box: current larger box still intersects rough inner walls.'],
        negative_evidence=dict(initial_depth_only_ranking_lateral_clearance_mm=31.722489798088247,
            selected_lateral_clearance_mm=1.7224897980882474, old_pose_and_export_preserved=True),
        authorship='Main session implemented adapter and identified ranking deficiency; external agent authorized search, selected existing candidates and reviewed final evidence.',
        registration='Saved as new versioned method; historical frozen memory catalog unchanged.')
    save(HERE / 'method.json', method)
    text = f'''# 矩形通道—抽屉：装配续做结果

## 结论

本例已经完成 **实体复核 → 完整B姿态搜索 → 候选选择 → 装配GLB导出及重载验收 → 外部agent审核 → 独立GT评分**。
通过的是**有间隙的静态几何容纳装配**，不是紧配合、锁紧、唯一GT姿态或完整真实形状恢复。

橙色A是补全生成的外壳（原始零件B）；蓝色B是完整已知抽屉（原始零件A）。本轮没有重新调用MM/TRELLIS，没有修改A网格、A整体尺度或B几何。

![关键零件与装配图](selection_v2/key_assembly_views.jpg)

## 数值结果

| 指标 | 结果 |
|---|---:|
| 完整B交叠体积 | 0 mm³，门槛仍为1e-6 mm³ |
| 有效插合长度 | 150 mm，最低要求75 mm |
| 通道内B材料体积 | 296000 mm³ |
| 名义左右单侧间隙 | 1.72249 mm |
| 名义上下单侧间隙 | 0.74521 mm |
| 优先保留的对称姿态 | 4 |
| 其他更松的静态可行姿态 | 4，完整保留 |
| GLB重载A/B顶点误差 | 0 / 0 mm，面索引完全一致 |
| 搜索 | 600个去重粗候选，8个完整实体碰撞检查；不是穷举证明 |
| 搜索及首版导出耗时 | {read(HERE / 'search_v1/summary.json')['elapsed_seconds']:.2f}秒，不含API、后续渲染和评分 |

间隙是冻结矩形包络与B包络的差，不是对粗糙内壁每一点的精确接触距离。未检查装入路径或物理参数。

## 与GT对比（预测冻结后独立计算）

| 指标 | 预测 / 对比结果 |
|---|---:|
| A实体体积IoU，固定B坐标系 | {scoring['volume_iou']:.6f} |
| 预测A体积 | {scoring['predicted_volume_mm3']:.3f} mm³ |
| GT A体积 | {scoring['GT_volume_mm3']:.3f} mm³ |
| A体积相对误差 | +{100 * scoring['volume_relative_error']:.3f}% |
| 包围盒中心偏差 | {scoring['bbox_center_offset_norm_mm']:.4f} mm |
| 双向采样表面平均距离 | {scoring['sampled_symmetric_surface_mean_mm']:.4f} mm |
| 双向采样表面距离P95 | {scoring['sampled_bidirectional_surface_p95_mm']:.4f} mm |
| 预测A外尺寸，B坐标轴顺序 | {scoring['predicted_extents_Bframe_mm']} mm |
| GT A外尺寸，同坐标轴顺序 | {scoring['GT_extents_Bframe_mm']} mm |

评分不做GT配准优化，不用GT选择候选。表面距离为每侧10万个固定种子表面采样的最近邻近似，包含采样误差；包围盒中心误差不是接口中心误差。生成A与CAD原坐标系不同，不报告未经可靠配准的旋转误差。**能装配不等于已经精确恢复GT**；体积、外形和位置仍有误差。

## 本轮实际处理

1. 接续原有agent账本，只重新审核已完成实体的现有诊断，没有重生成或重删薄片。
2. 外部agent接受当前四壁、双开口通道；五个上游阶段均accepted。原控制器仅覆盖上游，因此新建独立下游续做，不将其终止状态当作装配完成。
3. 主会话实现四壁通道适配器，先冻结A候选，再读取完整B；复用闭合实体布尔碰撞与刚体搜索。
4. 外部agent授权搜索。首版以插入长度排序，误将单侧31.72 mm间隙的横放方案排在前面；这只是静态容纳可行，不能直接视为优选装配。
5. 保留首版全部数据，外部agent在同一批已验收候选中优选横截面更匹配的0–3号，0号作为展示代表；没有修改阈值、重新修网格或重新搜索。
6. 新选中姿态单独导出并重载检查，外部agent接受静态容纳结果；随后独立评分，不从GT回调预测。

## 已保存的方法与边界

`method.json`保存了适用条件、已知方法检索顺序、反例和验收：识别四壁通道；完整B检查；满足插合后优先横截面配合；保留对称多解；导出后重复验证。
这只是一个开发案例验证的方法，不能无条件用于所有装配体。旧冻结方法库不改，原MM/PAct/JoinABLe项目不改。

外部agent完成了复核、搜索授权、候选选择及最终审核；主会话补了工具、纠正导入路径和指出首版排序缺陷。**不宣称外部agent零人工介入全自动成功**。
全RGB/深度可见区保护仍未证明；原有轮廓一致性证据不能代替它。

## 交付文件

- `selection_v2/assembly_metres.glb`：最终装配，场景单位米，B位置和几何不变。
- `selection_v2/key_assembly_views.jpg`：真实网格的关键装配视图，不是报告截图。
- `metrics.csv`、`RESULT.json`：静态装配和GT指标。
- `independent_scoring_v1/metrics.json`：独立评分定义、来源哈希和完整数值。
- `search_v1/candidates.csv`：完整粗筛/精检记录；`selection_v2/preserved_solutions.json`保留多解。
- `agent_run/`：外部agent决策、API账本和用量；`resource_usage.json`不包含主会话token。
- `integrity.json`：{len(protected)}项旧冻结文件检查，变更{len(changed)}项。

本轮新增外部模型请求{usage['new_external_requests']}次，已报告token {usage['new_reported_tokens']}；未知用量调用{usage['new_unknown_usage_calls']}次。历史失败账目未清空。本轮9项合成/入口测试通过，另有真实导出重载验收。
'''
    (HERE / 'README.md').write_text(text)
    save(HERE / 'release.json', {str(path): digest(path) for path in HERE.glob('*.py')})
    if changed or not result['static_assembly_pass']:
        raise ValueError('Final result or historical integrity failed')
    print(dict(status=result['status'], protected=len(protected), changed=len(changed), new_external_requests=usage['new_external_requests']))


if __name__ == '__main__':
    main()
