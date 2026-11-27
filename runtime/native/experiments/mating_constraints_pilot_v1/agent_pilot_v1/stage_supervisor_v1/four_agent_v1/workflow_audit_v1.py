import argparse
import collections
import json
from pathlib import Path
import statistics
import time

from common import HERE, read, save


def cpu_comparison():
    import test_workflow_runtime_v1 as fixtures
    import workflow_runtime_v1 as current
    import workflow_actions_v1 as actions
    from runtime import tool
    started = time.monotonic()
    fixture = fixtures.RuntimeTests(methodName='runTest')
    rows = []
    try:
        fixture.setUp()
        for role in ('mm', 'assembly'):
            if role == 'assembly':
                fixture.fixture.seed()
                fixture.controller.execute(role, 'work_bundle', dict(template='inspect_pair'))
            with fixture.controller.services.execution():
                previous = super(current.WorkflowMixin, fixture.controller).snapshot(role)
            delivered = fixture.controller.snapshot(role)

            def size(messages, tools):
                return len(messages[0]['content']) + sum(len(row.get('text', ''))
                    for row in messages[1]['content']) + len(json.dumps(tools, ensure_ascii=False))

            old_size, new_size = size(previous, [tool(role)]), size(delivered, actions.tools(fixture.state, role))
            old_images = [row for row in previous[1]['content'] if row['type'] == 'input_image']
            new_images = [row for row in delivered[1]['content'] if row['type'] == 'input_image']
            if old_images != new_images:
                raise AssertionError('CPU context comparison changed images')
            rows.append(dict(role=role, previous_text_and_tools_characters=old_size,
                current_text_and_tools_characters=new_size, character_reduction_fraction=1 - new_size / old_size,
                images_unchanged=True, image_count=len(new_images), old_tools=1,
                current_structured_tools=len(actions.tools(fixture.state, role))))
    finally:
        fixture.doCleanups()
    return dict(schema='workflow_cpu_comparison_v1', synthetic_only=True, elapsed_seconds=time.monotonic() - started,
        rows=rows, model_requests_sent=0, generation_calls=0, main_memory_modified=False,
        mechanical_combinations=[dict(bundle='inspect_pair', former_round_trips=2, current_round_trips=1),
            dict(bundle='register_and_execute', former_round_trips=2, current_round_trips=1)],
        limitation='Character counts including tool schemas, not actual provider tokens or prospective end-to-end speedup.')


def audit_case(directory, row):
    state = read(directory / 'state.json')
    calls = [dict(call, role=path.parent.name) for path in (directory / 'agents').glob('*/api_ledger.json')
        for call in read(path)]
    durations = [max(0., call.get('finished_at', call['started_at']) - call['started_at']) for call in calls]
    generation = {}
    for attempt in state['attempts']:
        if attempt['stage'] not in ('mm', 'trellis'):
            continue
        evidence = attempt.get('receipt', {}).get('evidence', {})
        output = evidence.get('executor_result') or evidence.get('worker_result', {})
        if 'resident' in output:
            generation[attempt['id']] = output['resident']['seconds']
    transactions = state['transactions']
    input_tokens = [(call.get('usage') or {}).get('input_tokens', 0) for call in calls]
    rejects = [dict(transaction=transaction['id'], action=transaction.get('action'),
        reason=(transaction.get('result') or {}).get('reason')) for transaction in transactions
        if (transaction.get('result') or {}).get('status') in ('rejected_by_controller', 'work_package_stopped')]
    return dict(case=directory.name, original_status=row['status'], current_status=state['status'],
        original_process_seconds=row['result'].get('seconds'),
        request_count=len(calls), request_seconds=sum(durations),
        request_roles=dict(collections.Counter(call['role'] for call in calls)),
        input_tokens_median=statistics.median(input_tokens) if input_tokens else None,
        input_tokens_max=max(input_tokens, default=0), resident_generation_seconds=generation,
        controller_rejections=rejects,
        acceptance_registrations=sum(transaction.get('arguments', {}).get('operation') == 'register_acceptance'
            for transaction in transactions),
        includes_later_continuations=state['status'] != 'complete' or row['status'] != 'complete')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Read-only historical workflow cost audit; no model requests')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu', action='store_true', help='Also compare synthetic CPU snapshots; no provider/generation calls')
    args = parser.parse_args(argv)
    batch = HERE / 'batches/unattended_seven_20261030_v1'
    queue = read(batch / 'queue.json')
    rows = [audit_case(HERE / 'runs' / row['run_name'], row) for row in queue['cases']]
    result = dict(schema='workflow_audit_v1', model_requests_sent=0, GPU_used=False,
        source_batch=str(batch), original_complete=sum(row['status'] == 'complete' for row in queue['cases']),
        current_complete=sum(row['current_status'] == 'complete' for row in rows), cases=rows,
        limitations=['Historical samples are not a prospective validation of the new default.',
            'Original duration and cumulative continuation requests must not be compared as if from one uninterrupted run.',
            'Request waits and resident inference are only parts of total time; nested spans must not be double counted.',
            'No real token savings or new end-to-end speedup is established by this offline report.'])
    if args.cpu:
        result['cpu_comparison'] = cpu_comparison()
    save(args.output, result)
    print(json.dumps(dict(cases=len(rows), output=str(args.output), model_requests_sent=0), ensure_ascii=False))
    return result


if __name__ == '__main__':
    main()
