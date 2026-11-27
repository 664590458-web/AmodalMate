import argparse
import fcntl
import json
from pathlib import Path
import shutil

from continue_upstream_v2 import ExplicitContractController, failure_interface
from run_upstream import HERE, HousingMemory
from gate import RepairSupervisor
from paths import digest, manifest, read, save, verify
from runtime import GateBackend, install_tools

SOURCE = HERE / 'runs/upstream_v2'
DESTINATION = HERE / 'runs/upstream_v3'


def pending_plan(engine):
    for plan in reversed(engine.state['rework_plans']):
        issue = next(row for row in engine.state['issues'] if row['id'] == plan['issue_id'])
        attempt = engine.latest(issue['stage'])
        if attempt['id'] == issue['attempt'] and attempt['status'] == 'rejected':
            return issue['stage'], plan
    return None


class TransactionController(ExplicitContractController):
    def snapshot(self):
        messages = super().snapshot()
        block = messages[1]['content'][0]
        snapshot = json.loads(block['text'])
        pending = pending_plan(self.engine)
        if pending:
            stage, plan = pending
            snapshot['pending_validated_rework'] = dict(stage=stage, plan=plan,
                next_action='execute_stage' if plan['operation'] == 'default' else 'try_known_method',
                instruction='This plan has already passed validation. Execute it, do not plan or retrieve the same issue again.')
        messages[0]['content'] += ('\nEXECUTION TRANSACTION: A new valid default/known plan_rework will now immediately execute '
            'its exact parameters with the normal frozen backend and independent inspection, within the same tool transaction. '
            'This avoids spending model calls repeatedly planning the same accepted remedy. It does NOT accept the resulting artifact. '
            'You must review it afterward. Novel-code plans still require explicit explore_new_method. '
            'If pending_validated_rework is supplied, execute its exact plan once rather than resubmitting it.')
        block['text'] = json.dumps(snapshot, ensure_ascii=False)
        return messages

    def execute(self, name, arguments):
        result = super().execute(name, arguments)
        if name == 'plan_rework' and arguments['operation'] in ('default', 'known'):
            issue = next(row for row in self.engine.state['issues'] if row['id'] == arguments['issue_id'])
            execution = self.backend.execute(issue['stage'], json.loads(arguments['parameters_json']),
                arguments['issue_id'], arguments['method_id'] or None)
            return dict(validated_plan=result, execution=execution, next_action='review_stage',
                artifact_accepted=False, exact_agent_selected_plan_executed=True)
        return result


def initialize():
    previous = RepairSupervisor(SOURCE, HousingMemory(HERE / 'memory/upstream_v2', 'rectangular_containment'))
    journal = read(SOURCE / 'agent_run/journal.json')
    if previous.state['status'] != 'paused_repeated_action' or not pending_plan(previous):
        raise ValueError('Requires documented repeated planning with an unexecuted valid plan')
    if journal['pending_response'] is not None or any(row['status'] != 'completed' for row in journal['tools']):
        raise ValueError('Uncertain actions must not be replayed')
    protected = manifest(SOURCE)
    shutil.copytree(SOURCE, DESTINATION)
    shutil.copytree(HERE / 'memory/upstream_v2', HERE / 'memory/upstream_v3')
    engine = RepairSupervisor(DESTINATION, HousingMemory(HERE / 'memory/upstream_v3', 'rectangular_containment'))
    engine.state['events'].append(dict(kind='reviewed_execution_transaction_correction',
        source=str(SOURCE), change='Expose unexecuted plan and atomically execute future agent-approved default/known plans',
        no_review_override=True, no_threshold_changes=True, budgets_and_history_preserved=True))
    engine.state['status'] = 'active'
    engine.state.pop('stop_reason', None)
    engine.commit()
    journal.update(status='ready', pending_response=None)
    save(DESTINATION / 'agent_run/journal.json', journal, replace=True)
    release = read(DESTINATION / 'release.json')
    release['files'][str(Path(__file__).resolve())] = digest(__file__)
    save(DESTINATION / 'release.json', release, replace=True)
    save(DESTINATION / 'continuation_v3.json', dict(source=str(SOURCE), source_manifest=protected,
        inherited_usage=read(SOURCE / 'agent_run/resource_usage.json'), contract_unchanged=True,
        no_geometry_acceptance_override=True))
    verify(SOURCE, protected)
    return engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['init', 'status', 'run'])
    parser.add_argument('--gpu', default='3')
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    if arguments.operation == 'init':
        print(initialize().directory)
        return
    engine = RepairSupervisor(DESTINATION, HousingMemory(HERE / 'memory/upstream_v3', 'rectangular_containment'))
    release = read(DESTINATION / 'release.json')
    if any(digest(path) != checksum for path, checksum in release['files'].items()):
        raise ValueError('Frozen implementation changed')
    inputs = read(DESTINATION / 'inputs.json')
    for side in ('A', 'B'):
        verify(DESTINATION / ('input_' + side), inputs[side])
    install_tools()
    controller = TransactionController(engine, GateBackend(engine, arguments.gpu, arguments.send))
    if arguments.operation == 'status' or not arguments.send:
        print(controller.snapshot()[1]['content'][0]['text'])
        return
    with (DESTINATION / 'runner.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(controller.live(arguments.resume)))


if __name__ == '__main__':
    main()
