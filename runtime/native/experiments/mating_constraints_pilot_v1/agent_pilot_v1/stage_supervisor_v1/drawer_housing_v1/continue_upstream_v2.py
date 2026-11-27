import argparse
import fcntl
import json
from pathlib import Path
import shutil

from run_upstream import HERE, HousingController, HousingMemory
from gate import RepairSupervisor
from paths import digest, manifest, object_hash, read, save, verify
from runtime import GateBackend, install_tools

SOURCE = HERE / 'runs/upstream_v1'
DESTINATION = HERE / 'runs/upstream_v2'


def failure_interface(engine, stage):
    attempt = engine.latest(stage)
    rubrics = next(row['rubrics'] for row in engine.contract['stages'] if row['id'] == stage)
    review = next((row for row in reversed(engine.state['reviews']) if row['attempt'] == attempt['id']), None)
    verdicts = {} if review is None else review['verdicts']
    checks = attempt['receipt'].get('checks', {})
    references = list(attempt['receipt'])
    for group in ('checks', 'evidence'):
        references.extend(group + '.' + key for key in attempt['receipt'].get(group, {}))
    issue = next((row for row in reversed(engine.state['issues']) if row['attempt'] == attempt['id']), None)
    return dict(frozen_rubrics=rubrics, previous_verdicts=verdicts,
        expected_check_allowed_exact_names=sorted(set(rubrics) | set(checks)),
        expected_check_failed_exact_names=sorted({key for key, value in dict(checks, **verdicts).items() if value is False}),
        evidence_refs_relative_to_receipt=references,
        current_issue_already_retrieved=bool(issue and any(row['issue_id'] == issue['id'] for row in engine.state['retrievals'])))


class ExplicitContractController(HousingController):
    def snapshot(self):
        messages = super().snapshot()
        block = messages[1]['content'][0]
        snapshot = json.loads(block['text'])
        if 'current_failure' in snapshot:
            snapshot['rework_interface'] = failure_interface(self.engine, snapshot['current_failure']['stage'])
        snapshot['frozen_stage_rubrics'] = {row['id']: row['rubrics'] for row in self.engine.contract['stages']}
        messages[0]['content'] += ('\nTOOL CONTRACT CLARIFICATION: plan_rework.expected_check must be an EXACT name from '
            'rework_interface.expected_check_failed_exact_names, e.g. target_intent, not a paraphrase. '
            'evidence_refs are relative to receipt: use media or checks.visible_RGB_unchanged or evidence.actual_prompt; '
            'never prefix current_failure.receipt. The last failed run lacked these exact names in rejected-stage context; '
            'that interface is now corrected, with all outputs, reviews, usage and duplicate history preserved. '
            'If current_issue_already_retrieved is true, use the supplied last_memory_retrieval instead of retrieving it again. '
            'Submit a corrected targeted plan, then execute the SAME parameters from that plan. Do not claim a geometry repair '
            'has happened just because this tool interface was fixed.')
        block['text'] = json.dumps(snapshot, ensure_ascii=False)
        return messages


def initialize():
    source_memory = HousingMemory(HERE / 'memory/upstream_v1', 'rectangular_containment')
    previous = RepairSupervisor(SOURCE, source_memory)
    if previous.state['status'] != 'paused_repeated_action':
        raise ValueError('Expected verified tool-interface pause, not arbitrary budget migration')
    journal = read(SOURCE / 'agent_run/journal.json')
    if journal['pending_response'] is not None or any(row['status'] != 'completed' for row in journal['tools']):
        raise ValueError('Uncertain tool/API state cannot be continued')
    protected = manifest(SOURCE)
    shutil.copytree(SOURCE, DESTINATION)
    shutil.copytree(HERE / 'memory/upstream_v1', HERE / 'memory/upstream_v2')
    memory = HousingMemory(HERE / 'memory/upstream_v2', 'rectangular_containment')
    engine = RepairSupervisor(DESTINATION, memory)
    engine.state['events'].append(dict(kind='reviewed_interface_correction',
        source=str(SOURCE), source_state_sha256=digest(SOURCE / 'state.json'),
        cause='Rejected-stage snapshot omitted frozen rubric names and receipt-relative evidence syntax',
        change='Expose frozen exact rubric names and receipt paths; no changed acceptance, generated artifacts or geometry decisions',
        budgets_history_and_retrievals_preserved=True, automatic_main_geometry_takeover=False))
    engine.state['status'] = 'active'
    engine.state.pop('stop_reason', None)
    engine.commit()
    journal.update(status='ready', pending_response=None)
    save(DESTINATION / 'agent_run/journal.json', journal, replace=True)
    release = read(DESTINATION / 'release.json')
    release['files'][str(Path(__file__).resolve())] = digest(__file__)
    save(DESTINATION / 'release.json', release, replace=True)
    save(DESTINATION / 'continuation.json', dict(source=str(SOURCE), source_manifest=protected,
        contract_sha256=digest(SOURCE / 'contract.json'), inherited_usage=read(SOURCE / 'agent_run/resource_usage.json'),
        no_generated_stage_replayed=True, no_acceptance_changed=True))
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
    engine = RepairSupervisor(DESTINATION, HousingMemory(HERE / 'memory/upstream_v2', 'rectangular_containment'))
    release = read(DESTINATION / 'release.json')
    if any(digest(path) != checksum for path, checksum in release['files'].items()):
        raise ValueError('Frozen implementation changed')
    inputs = read(DESTINATION / 'inputs.json')
    for side in ('A', 'B'):
        verify(DESTINATION / ('input_' + side), inputs[side])
    install_tools()
    controller = ExplicitContractController(engine, GateBackend(engine, arguments.gpu, arguments.send))
    if arguments.operation == 'status' or not arguments.send:
        print(controller.snapshot()[1]['content'][0]['text'])
        return
    with (DESTINATION / 'runner.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(controller.live(arguments.resume)))


if __name__ == '__main__':
    main()
