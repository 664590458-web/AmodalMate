import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RUN = HERE / 'runs/upstream_v3'


def read(path):
    return json.loads(path.read_text())


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    state = read(RUN / 'state.json')
    if state['status'] == 'active' or any(row['status'] == 'running' for row in state['attempts']):
        raise ValueError('Freeze the actual stopped phase before reporting')
    destination = HERE / 'reports/round1'
    destination.mkdir(parents=True, exist_ok=False)
    attempts = [row for row in state['attempts'] if row['stage'] == 'mm']
    images = []
    rows = []
    mask = np.asarray(Image.open(RUN / 'input_A/occluder_mask.png')) >= 128
    observation = np.asarray(Image.open(RUN / 'input_A/A_visible_white.png').convert('RGB'))
    for attempt in attempts:
        output = RUN / attempt['id'] / 'workspace/cases/housing_001/outputs/mm'
        image = Image.open(output / 'A_completed.png').convert('RGB')
        images.append(image)
        review = next(row for row in reversed(state['reviews']) if row['attempt'] == attempt['id'])
        status = read(output / 'status.json')
        row = dict(attempt=attempt['id'], status=attempt['status'], seed=status['seed'], steps=status['steps'],
            seconds=status['seconds'], outside_mask_changed_pixels=int(np.any(np.asarray(image) != observation, axis=2)[~mask].sum()),
            body_consistency=review['verdicts']['body_consistency'], target_intent=review['verdicts']['target_intent'],
            A_completed_sha256=checksum(output / 'A_completed.png'), reason=review['reason'])
        rows.append(row)
        shutil.copyfile(output / 'prompt.txt', destination / (Path(attempt['id']).name + '_prompt.txt'))
    with (destination / 'MM_metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    panels = [('Approved occluded housing', Image.open(RUN / 'input_A/A_occluded.png')),
              ('First MM - rejected', images[0]), ('Latest MM - rejected, NOT final A', images[-1])]
    canvas = Image.new('RGB', (1920, 682), 'white')
    drawing = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 17)
    for index, (title, image) in enumerate(panels):
        canvas.paste(image, (index * 640, 42))
        drawing.text((index * 640 + 8, 10), title, fill='black', font=font)
    canvas.save(destination / 'key_stages.png')
    usage = read(RUN / 'agent_run/resource_usage.json')
    protected = read(HERE / 'protected_preview.json')
    audit = dict(previous_previews_unchanged=all(checksum(Path(path)) == value for path, value in protected.items()),
        B_input_unchanged=checksum(RUN / 'input_B/B_full.ply') == read(RUN / 'inputs.json')['B']['B_full.ply'],
        outside_mask_RGB_unchanged=all(row['outside_mask_changed_pixels'] == 0 for row in rows),
        upstream_v1_unchanged=all(checksum(HERE / 'runs/upstream_v1' / path) == value for path, value in read(HERE / 'runs/upstream_v2/continuation.json')['source_manifest'].items()),
        upstream_v2_unchanged=all(checksum(HERE / 'runs/upstream_v2' / path) == value for path, value in read(RUN / 'continuation_v3.json')['source_manifest'].items()))
    if not all(audit.values()):
        raise ValueError('Protected-file audit failed')
    summary = dict(case='housing_001', status=state['status'], failure_stage='mm', MM_calls=len(attempts),
        TRELLIS_calls=0, geometry_repair_executed=False, assembly_executed=False, complete_task_success=False,
        external_agent_all_MM_reviews=True, main_session_geometry_acceptance_override=False,
        main_session_infrastructure_interventions=2, external_agent_usage_including_inherited=usage,
        attempts=rows, preservation_audit=audit, stop_reason=state['stop_reason'],
        GT_3D_metrics=None, GT_3D_metrics_reason='No accepted generated 3D or assembly; unavailable, not zero error',
        containment_tool_synthetic_tests=5, containment_tool_used_on_case=False)
    (destination / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    lesson = dict(id='housing_001_prompt_only_entrance_completion_stall', maturity='negative_experience_not_validated_repair',
        stages=['mm'], tags=['entrance_partially_capped', 'added_unrequested_details'], operation=None,
        conditions='Orange housing entrance/corner completion under this fixed mask, seed42 and current FLUX ControlNet settings.',
        evidence='Three actual outputs, two targeted prompt revisions, all reviewed rejected with unchanged observed RGB.',
        limitation='One development example; does not prove all housing masks or MM models fail.',
        reuse='Do not repeat the same prompt-only route on unchanged evidence or send known bad MM into TRELLIS.',
        next_unvalidated_direction='Diagnose controllable geometric/edge guidance or A-only planar edge continuation; validate before reuse.',
        source_report=str(destination / 'summary.json'))
    (destination / 'negative_experience.json').write_text(json.dumps(lesson, indent=2, ensure_ascii=False))
    report = f'''# housing_001 首轮结果：MM审核未通过，后续未运行

已按用户确认遮挡原B外壳，原A抽屉完整保留。流程内重新称外壳为A、抽屉为B；完整抽屉是配合参考，不是装配GT。

## 实际结果

| 项目 | 结果 |
|---|---|
| MM生成 | 3次：首次＋2次针对性提示返工；seed42、28步 |
| 外部agent审核 | 3次均拒绝；可见主体保持，但入口右端闭塞、圆形细节及凸起持续存在 |
| 遮挡区外RGB | 3次均0像素变化 |
| TRELLIS／清理修复／装配 | 均未执行，不是装配成功或装配搜索失败 |
| 与GT的三维形状、体积、装配误差 | 不可用：尚无可评分三维预测，不记作0 |
| 外部API调用／总token | {usage['model_requests']}次／{usage['known_tokens']:,}，包含所有继承用量 |
| 停止原因 | agent判断两次提示返工无改善，缺少可信新修法；不是资源软提醒触发 |

`key_stages.png`只展示遮挡输入、首轮MM、最近一次被拒绝的MM；最后一张**不是最终成功A**。实际提示分别保存在`mm_000_prompt.txt`、`mm_001_prompt.txt`、`mm_002_prompt.txt`；逐次指标见`MM_metrics.csv`。

## agent与主会话职责

MM执行、发现错误、提示返工方案、逐次拒绝及最终暂停均由外部agent完成。主会话没有代审核通过，也没有手工修图冒充MM成功。但主会话修正了两处控制器接口／执行衔接问题，因此不能称完全无人干预：

1. 失败快照原来没有暴露冻结验收项名称，agent提交的返工参数被拒绝。独立v2续跑补上准确名称与证据路径。
2. agent重复规划已批准方案而不执行。独立v3续跑明确待执行方案，并把今后有效default/known返工计划和执行串成一次事务；执行后仍必须重新审核。

两次续跑保留旧版本、全部图片、失败与检索历史、API用量和原验收阈值；没有重跑已经完成的相同生成。最后暂停保留，不由主会话接管绕过。

## 经验与后续边界

本轮问题首先出现在MM，尚不能归因TRELLIS或后续挖孔。已保存`negative_experience.json`，作为失败经验，不能当作已验证修法。下一步应研究有明确几何控制的二维补全／边缘延拓，而不是无限改文字或把错误带入三维。本轮没有执行这一新方向。

已准备独立矩形容纳几何工具，5项合成测试通过（空腔、封闭假腔、分离、完整B碰撞、姿态搜索）；**尚未用于本例，也没有接成外部agent实际装配成功**。4项输入保护测试及5项控制器事务测试通过。旧预览、前两版冻结运行与B输入哈希核验均通过。
'''
    (destination / 'README.md').write_text(report)
    print(json.dumps(dict(report=str(destination / 'README.md'), image=str(destination / 'key_stages.png'),
        MM_calls=len(attempts), usage=usage, audit=audit), indent=2))


if __name__ == '__main__':
    main()
