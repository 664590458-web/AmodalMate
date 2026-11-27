from pathlib import Path
import re
import time

from .storage import digest, read, save, verify_files


def prepare(config_path, batch, source, selection_path, splits_path):
    import fresh_evidence_runtime_v1 as fresh
    import workflow_runtime_v1 as workflow
    import workflow_policy_v1 as policy
    import unattended_policy_v1 as unattended
    from resource_budget import validate
    from workflow_queue_v1 import publish

    source, batch = Path(source).resolve(), Path(batch).absolute()
    if batch != batch.resolve() or batch.parent != source / 'batches' or batch.exists():
        raise ValueError('Evaluation requires an unused canonical batch directory')
    config = read(config_path)
    selection = read(selection_path)
    selected = selection['cases']
    from . import simple_ten
    grouped = simple_ten.validate(config, selection)
    official = read(splits_path)
    cases = config['cases']
    if (not config.get('user_statement') or len(cases) != 10
            or len({row['run_name'] for row in cases}) != 10
            or len({row['source_joint'] for row in cases}) != 10
            or [row['source_joint'] for row in cases] != [row['source_joint'] for row in selected]
            or (not grouped and sorted(row['split'] for row in selected) != ['mix_test'] * 5 + ['test'] * 5)):
        raise ValueError('Evaluation requires the exact selected ten, five per split')
    rows = []
    for item, selection in zip(cases, selected):
        row, preview = dict(item), Path(item['preview']).absolute()
        if (not re.fullmatch(r'[a-z][a-z0-9_]{0,63}_v[1-9][0-9]*', row['run_name'])
                or preview != preview.resolve() or preview.parent != source / 'selection'
                or (source / 'runs' / row['run_name']).exists() or (preview / 'user_approval.json').exists()):
            raise ValueError('Evaluation requires fresh runs and unused local previews')
        if row['source_joint'] not in official[selection['split']] or row['type'] != selection['type']:
            raise ValueError('Selected evaluation identity/type/split mismatch')
        verify_files(selection['source_hashes'])
        proposal = read(preview / 'proposal.json')
        if (proposal['source_joint'] != row['source_joint'] or proposal['attachment_type'] != row['type']
                or proposal.get('source_precision_audit_required') or proposal.get('analytic_source_gate_pass') is not True
                or proposal.get('occluder_shape') != 'single_irregular_foreground_silhouette'):
            raise ValueError('Evaluation input admission failed')
        verify_files(proposal['source_hashes'])
        for side in ('A', 'B'):
            verify_files({str(preview / ('input_' + side) / name): checksum
                for name, checksum in proposal['prediction_input_hashes'][side].items()})
        row.update(preview=str(preview), source_split=selection['split'], proposal_sha256=digest(preview / 'proposal.json'))
        rows.append(row)
    execution = unattended.settings(config.get('execution'))
    if execution['minimum_free_disk_gib'] != 10:
        raise ValueError('Evaluation retains the 10 GiB disk reserve')
    settings = policy.settings(config.get('workflow_scheduling'))
    scripts = {str(path): digest(path) for folder in (source, source / 'ops') for path in folder.glob('*.py')
        if not path.name.startswith('test_')}
    plan = dict(version=unattended.POLICY, workflow='four_agent_v1', cases=rows,
        user_statement=config['user_statement'], resource_limits=validate(config['resource_limits']),
        execution=execution, policy=workflow.batch_binding(execution), scripts=scripts,
        sequential=True, keep_resident_after_batch=True, same_quality_parameters=True, created_at=time.time())
    plan[policy.POLICY] = policy.binding(settings)
    plan[fresh.POLICY] = fresh.binding()
    if grouped:
        plan[simple_ten.POLICY] = simple_ten.binding()
    batch.mkdir(parents=True)
    save(batch / 'plan.json', plan)
    save(batch / 'queue.json', dict(status='prepared', current=None, plan_sha256=digest(batch / 'plan.json'),
        cases=[dict(run_name=row['run_name'], status='pending', launches=0, resumes=0) for row in rows]))
    publish(batch)
    return plan
