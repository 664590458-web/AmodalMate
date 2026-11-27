from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from common import HERE, PROJECT, ROLES, digest, manifest, object_hash, read, save
import test_compact_memory_runtime_v1 as fixture
import workflow_runtime_v1 as runtime
import workflow_actions_v1 as actions
import workflow_bundles_v1 as bundles
import workflow_context_v1 as context
import workflow_policy_v1 as policy
import workflow_queue_v1 as queue
import workflow_recovery_v1 as recovery


def decision(role, action, arguments):
    return dict(output=[dict(type='function_call', name='act_' + role + '__' + action, arguments=json.dumps(arguments))])


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.base = fixture.RuntimeTests(methodName='runTest')
        self.addCleanup(self.base.doCleanups)
        self.base.setUp()
        self.directory = self.base.directory
        spec, state = read(self.directory / 'spec.json'), read(self.directory / 'state.json')
        spec['resource_limits'] = dict(model_requests=120, reported_tokens=4000000,
            elapsed_seconds=10800, mm_attempts=2, trellis_attempts=2)
        state['spec_hash'] = object_hash(spec)
        save(self.directory / 'spec.json', spec)
        save(self.directory / 'state.json', state)
        policy.attach(self.directory, getattr(self, 'workflow_settings',
            dict(first_slice_seconds=10800, recovery_slice_seconds=10800)))
        self.controller = runtime.Controller(self.directory)
        self.state = self.controller.state
        self.fixture = self.base.fixture
        self.fixture.controller, self.fixture.state, self.fixture.backend = self.controller, self.state, self.controller.backend
        original_seed = self.fixture.seed

        def seed():
            execute = self.controller.execute

            def action(role, name, arguments):
                if name == 'review_stage' and arguments.get('stage') == 'candidates':
                    arguments = dict(arguments, connection_plan=dict(relations=[dict(id='contact_with_correspondence',
                        description='Two planar supports meet with their intended feature centers aligned.',
                        measurements=['center_distance'])], evidence_ids=[self.state.latest('candidates')['id']]))
                return execute(role, name, arguments)

            with patch.object(self.controller, 'execute', side_effect=action):
                original_seed()

        self.fixture.seed = seed
        self.clock = runtime.fresh.clock.session(self.directory)
        self.clock.__enter__()
        self.addCleanup(self.close_clock)

    def close_clock(self):
        if self.clock is not None:
            self.clock.__exit__(None, None, None)
            self.clock = None

    def seed_delivery_inputs(self):
        import numpy as np
        from PIL import Image
        for stage in ('mm', 'trellis', 'solid'):
            attempt = self.state.latest(stage)
            root = self.controller.backend.root(attempt)
            preview = root / 'inspection/synthetic_cpu.jpg'
            preview.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (16, 16), 'blue').save(preview)
            if stage == 'mm':
                output = root / 'outputs/mm/A_completed.png'
                output.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (16, 16), 'blue').save(output)
            elif stage == 'trellis':
                output = root / 'outputs/G4/raw.npz'
                output.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(output, vertices=self.fixture.moving.vertices, faces=self.fixture.moving.faces)
            attempt['files'] = manifest(root)
        self.state.commit()

    def test_binding_registry_and_fresh_entry_scopes_are_isolated(self):
        original_limits = copy.deepcopy(self.state.spec['resource_limits'])
        self.assertEqual(policy.verify(self.directory), policy.binding(self.controller.workflow_binding['settings']))
        self.assertEqual(self.state.spec['resource_limits'], original_limits)
        with self.assertRaisesRegex(ValueError, 'fresh-initialization'):
            policy.attach(self.directory)
        original = runtime.fresh.scheduler.initialize
        with runtime.runtime_scope():
            self.assertIs(runtime.fresh.scheduler.initialize, runtime.initialize)
        self.assertIs(runtime.fresh.scheduler.initialize, original)
        record = read(self.directory / 'release.json')
        original_release = copy.deepcopy(record)
        self.addCleanup(save, self.directory / 'release.json', original_release)
        record['files'][str(HERE / 'workflow_runtime_v1.py')] = 'tampered'
        save(self.directory / 'release.json', record)
        with self.assertRaisesRegex(ValueError, 'frozen release'):
            policy.verify(self.directory)

    def test_actual_snapshot_is_complete_keeps_images_and_current_errors(self):
        with self.controller.services.execution():
            original = super(runtime.WorkflowMixin, self.controller).snapshot('mm')
        projected = self.controller.snapshot('mm')
        original_size = len(json.dumps(original))
        projected_size = len(json.dumps(projected))
        self.assertGreater(projected_size, original_size)
        self.assertEqual([row for row in original[1]['content'] if row['type'] == 'input_image'],
            [row for row in projected[1]['content'] if row['type'] == 'input_image'])
        self.assertTrue(projected[0]['content'].startswith(original[0]['content']))
        self.assertIn('CURRENT WORKFLOW OVERRIDES:', projected[0]['content'])
        self.assertNotIn('"format":"workflow_efficiency_v1"', json.dumps(projected))
        details = self.controller.context_details['mm']['details']
        identity = next(iter(details))
        result = self.controller.execute('mm', 'read_context', dict(id=identity, content_hash=details[identity]['content_hash']))
        self.assertEqual(result['content'], details[identity]['value'])
        self.assertFalse(result['new_evidence'])
        with self.assertRaises(PermissionError):
            self.controller.execute('trellis', 'read_context', dict(id=identity, content_hash=details[identity]['content_hash']))

    def test_projected_snapshot_keeps_roundoff_policy_for_every_role(self):
        from geometry_consistency_v1 import INSTRUCTIONS as geometry_consistency
        before = {name: digest(self.directory / name) for name in ('state.json', 'spec.json', 'release.json')}
        for role in ROLES:
            with self.subTest(role=role):
                with self.controller.services.execution():
                    original = super(runtime.WorkflowMixin, self.controller).snapshot(role)
                projected = self.controller.snapshot(role)
                instruction = projected[0]['content']
                self.assertEqual(instruction.count(geometry_consistency), 1)
                self.assertIn('Do not reject solely because array_equal/vertices_equal is false', instruction)
                self.assertIn('protected and outside-region mesh coordinates', instruction)
                self.assertIn('explicit unit-aware numerical allowances', instruction)
                self.assertIn('Preserve raw mismatch measurements', instruction)
                self.assertIn('does not convert missing or failed independent checks into passes', instruction)
                self.assertIn('SHA256 hashes', instruction)
                self.assertIn('protected image pixels', instruction)
                self.assertEqual([row for row in original[1]['content'] if row['type'] == 'input_image'],
                    [row for row in projected[1]['content'] if row['type'] == 'input_image'])
        self.assertEqual(before, {name: digest(self.directory / name) for name in before})

    def test_projected_roundoff_policy_survives_pair_acceptance_contract(self):
        from geometry_consistency_v1 import INSTRUCTIONS as geometry_consistency
        self.fixture.seed()
        for role in ('assembly', 'global'):
            with self.subTest(role=role):
                instruction = self.controller.snapshot(role)[0]['content']
                self.assertIn('FULL CURRENT ACCEPTANCE REGISTRATION AND EXECUTION CONTRACT', instruction)
                self.assertIn(geometry_consistency, instruction)
                self.assertIn('including legacy validation wording requiring exact native identity', instruction)
                self.assertIn('collision, contact, source-binding, export or final assembly checks', instruction)

    def test_workflow_freezes_roundoff_policy_source(self):
        source = 'geometry_consistency_v1.py'
        self.assertEqual(self.state.spec[policy.POLICY]['sources'][source], digest(HERE / source))
        self.assertEqual(read(self.directory / 'release.json')['files'][str(HERE / source)], digest(HERE / source))
        original_digest = policy.digest
        with patch.object(policy, 'digest', side_effect=lambda path:
                'changed' if Path(path) == HERE / source else original_digest(path)):
            with self.assertRaisesRegex(ValueError, 'frozen workflow binding'):
                policy.verify(self.directory)

    def test_full_snapshot_does_not_call_reference_packer(self):
        with patch('workflow_efficiency_v1.pack', side_effect=AssertionError('Reference packing must be disabled')):
            for role in ('assembly', 'global'):
                self.controller.snapshot(role)

    def test_current_code_long_lists_and_errors_remain_inline_in_projection(self):
        payload = dict(role='mm', scheduler_contract=dict(next_action='required review'),
            code='print("current code")\n' * 100, files={'input': 'sha256'},
            history=[dict(error='late required error', values=list(range(40))) for unused in range(20)])
        messages = [dict(role='system', content='Full inherited policy sentinel'),
            dict(role='user', content=[dict(type='input_text', text=json.dumps(payload))])]
        delivered, unused = context.project(messages, self.state, 'mm')
        self.assertEqual(json.loads(delivered[1]['content'][0]['text']), payload)
        self.assertTrue(delivered[0]['content'].startswith(messages[0]['content']))

    def test_current_approved_repair_execution_code_is_inline(self):
        self.fixture.seed()
        self.state.data['regions'] = []
        import collaboration
        plan = dict(basis=collaboration.basis(self.state), validation=['preserve geometry'],
            execution=dict(code='required repair code\n' * 50))
        plan['plan_id'] = object_hash(plan)
        region = dict(region_id='full_region', status='approved', repair_plan=plan,
            coordinate_frame='A_native_mm', model_hash='same-model', volumes=[], evidence_ids=[])
        region['approved_contract_hash'] = collaboration.contract_hash(region)
        self.state.data['regions'].append(region)
        body = json.loads(self.controller.snapshot('assembly')[1]['content'][0]['text'])
        self.assertEqual(body['regions'][0]['repair_plan']['execution']['code'], region['repair_plan']['execution']['code'])

    def test_real_pair_inspection_is_reusable_after_cleanup_and_review_scope_change(self):
        self.fixture.seed()
        result = self.controller.execute('assembly', 'work_bundle', dict(template='inspect_pair'))
        self.assertEqual(result['status'], 'work_bundle_completed', result)
        diagnostic = next(row for row in self.state.data['diagnostics'] if row.get('independently_verified'))
        import resumable_storage_v1 as storage
        storage.compact_copies(self.state)
        self.assertFalse((Path(diagnostic['root']) / 'inputs/B_full.ply').exists())
        first_hash = digest(self.directory / 'input_B/B_full.ply')
        self.state.data['repair_requested'] = True
        self.state.commit()
        result = self.controller.execute('assembly', 'inspect_B', {})
        self.assertTrue(result['cached'])
        self.assertEqual(first_hash, digest(self.directory / 'input_B/B_full.ply'))
        snapshot = self.controller.snapshot('assembly')
        self.assertNotIn('workspace_binding_changed', json.dumps(snapshot))

    def test_actual_cpu_assembly_keeps_negative_controls_and_global_review(self):
        self.fixture.seed()
        self.fixture.register()
        result = self.fixture.assembly()
        self.assertTrue(result['hard_pass'], result)
        self.assertNotEqual(self.state.data['status'], 'complete')
        attempt = self.state.latest('assembly')
        root = self.controller.backend.root(attempt)
        from authored_acceptance_v1 import REPORT
        report = read(root / REPORT)
        self.assertTrue(report['current_and_exported_pass'])
        self.assertTrue(all(report['targeted_controls'].values()))
        self.assertTrue(report['deterministic_and_frame_invariant'])
        executions = list((root / 'authored_acceptance').rglob('execution.json'))
        self.assertTrue(any(read(path).get('execution_count') == 1 for path in executions))
        self.assertEqual(self.fixture.review_assembly()['status'], 'accepted')
        self.controller.execute('global', 'approve_handoff', dict(accepted=True,
            reason='Current geometry, correspondence and counterexamples verified.', version_choice='prefer_current',
            acceptance_review=self.fixture.acceptance_review(), task_card=dict(obstacle='')))
        self.assertEqual(self.state.data['status'], 'complete')
        publication = self.controller.publish_experience()
        self.assertTrue(publication['published'])
        self.assertFalse((self.base.master / 'cache').exists())

    def test_invalid_card_cannot_block_primary_but_invalid_approval_still_fails(self):
        self.state.data['pending'] = dict(kind='escalation', source_role='mm', from_stage='mm', reason='Current supported question')
        self.state.commit()
        result = self.controller.execute('global', 'resume_specialist', dict(
            directive='Read the current visible boundary before choosing a repair.', task_card=dict(obstacle='')))
        self.assertEqual(result['status'], 'specialist_resumed')
        self.assertEqual(result['task_card_update']['status'], 'advisory_update_rejected')
        with self.assertRaises(PermissionError):
            self.controller.execute('global', 'approve_handoff', dict(accepted=True, reason='No such inspected artifact.'))

    def test_nullable_obstacle_and_stale_references_are_advisory_only(self):
        self.fixture.seed()
        self.state.data['pending'] = dict(kind='escalation', source_role='assembly', from_stage='assembly', reason='Current supported question')
        self.state.commit()
        candidate = self.state.latest('candidates')['id']
        proposal = dict(expected_revision=0, confirmed=[], uncertain=[], obstacle=None,
            next_step=dict(owner='assembly', action='Inspect actual candidate correspondence.', expected_check='Confirm measurable pair correspondence.'),
            evidence_ids=[candidate])
        result = self.controller.execute('global', 'update_task_card', proposal)
        self.assertNotEqual(result.get('status'), 'advisory_update_rejected', result)
        self.assertIsNone(self.state.data['task_cards'][-1]['content']['obstacle'])
        proposal.update(expected_revision=1, evidence_ids=['nonexistent'])
        self.assertEqual(self.controller.execute('global', 'update_task_card', proposal)['status'], 'advisory_update_rejected')
        self.assertEqual(len(self.state.data['task_cards']), 1)

    def test_missing_required_connection_measurement_is_caught_before_search(self):
        self.fixture.seed()
        self.state.data.setdefault('workflow', {})['connection_plan'] = dict(
            candidate_hash=self.state.latest('candidates')['artifact_hash'],
            relations=[dict(id='mounting_holes', description='Paired holes must correspond.', measurements=['paired_holes'])])
        with self.assertRaisesRegex(ValueError, 'omits required connection'):
            self.fixture.register()
        self.assertIsNone(self.state.latest('assembly'))

    def test_measured_mismatch_can_route_to_approved_repair_without_failed_assembly(self):
        self.fixture.seed()
        evidence_id = self.state.latest('candidates')['id']
        self.controller.execute('assembly', 'escalate', dict(reason='Measured wall spacing cannot accommodate the fixed B insert.',
            target_stage='repair', suggested_action='Review a B-supported section adjustment.', evidence_ids=[evidence_id]))
        self.controller.execute('global', 'rollback', dict(target='repair', reason='Candidate evidence supports dimensional adaptation.',
            directive='Propose the current region and a supported wall adjustment before editing.'))
        self.assertEqual(self.state.next_stage(), 'repair')
        self.assertIsNone(self.state.latest('assembly'))
        with self.assertRaisesRegex(ValueError, 'Approve a combined'):
            self.controller.execute('assembly', 'execute_stage', dict(stage='repair', operation='approved'))

    def test_bundle_cannot_include_unseen_review_and_preserves_partial_success(self):
        self.fixture.seed()
        with self.assertRaises((ValueError, PermissionError)):
            self.controller.execute('assembly', 'work_bundle', dict(template='register_and_execute',
                registration=dict(stage='assembly', operation='register_acceptance'),
                execution=dict(stage='assembly', operation='review_stage')))
        executed = []

        def execute(role, action, args):
            executed.append(action)
            if action == 'diagnose':
                raise ValueError('diagnostic program needs correction')
            return dict(status='completed', new_evidence=False)

        with patch.object(self.controller, 'execute', side_effect=execute):
            result = bundles.execute(self.controller, 'assembly', dict(template='inspect_pair'))
        self.assertEqual(result['status'], 'work_bundle_stopped')
        self.assertEqual(executed, ['inspect_B', 'diagnose'])
        self.assertEqual(result['steps'][0]['status'], 'completed')

    def test_delivery_retry_never_replays_geometry_or_requests(self):
        self.state.data['status'] = 'complete'
        self.state.commit()
        publication = Mock(side_effect=[OSError('temporary publication fault'), dict(published=True)])
        with patch.object(self.controller, 'certify_experience') as certify, \
                patch.object(self.controller, 'publish_experience', publication), \
                patch.object(self.controller, 'usage'), patch.object(self.controller, 'archive') as archive, \
                patch.object(self.controller, 'execute') as execute:
            self.assertEqual(self.controller.finalize(), 'delivery_pending')
            self.assertEqual(self.controller.finalize(), 'complete')
        self.assertEqual(certify.call_count, 1)
        self.assertEqual(publication.call_count, 2)
        archive.assert_called_once()
        execute.assert_not_called()
        self.assertEqual(self.state.data['status'], 'complete')

    def test_non_object_card_does_not_block_valid_primary_action(self):
        self.state.data['pending'] = dict(kind='escalation', source_role='mm', from_stage='mm', reason='Need a clearer view')
        self.state.commit()
        result = self.controller.execute('global', 'resume_specialist', dict(
            directive='Inspect the visible contour before choosing a supported next step.', task_card='not an object'))
        self.assertEqual(result['status'], 'specialist_resumed')
        self.assertEqual(result['task_card_update']['status'], 'advisory_update_rejected')

    def test_detail_invalidated_by_evidence_and_no_B_plan_for_mm(self):
        self.state.data.setdefault('workflow', {})['connection_plan'] = dict(B_dimensions='private_B_information')
        messages = self.controller.snapshot('mm')
        self.assertNotIn('private_B_information', json.dumps(messages))
        detail = next(iter(self.controller.context_details['mm']['details'].items()))
        self.state.data['diagnostics'].append(dict(id='new_evidence', result_hash='changed'))
        with self.assertRaises(PermissionError):
            self.controller.execute('mm', 'read_context', dict(id=detail[0], content_hash=detail[1]['content_hash']))

    def test_bundle_checkpoint_between_committed_steps_is_recovered_without_replay(self):
        transaction = dict(id=0, role='mm', status='started', started_at=time.time())
        self.state.data['transactions'].append(transaction)
        arguments = dict(template='prepare_stage', method_refs=[dict(owner='mm', id=self.base.mm['id'])])
        before = self.state.scope()
        self.controller.checkpoint('executing', transaction=0, action='work_bundle', arguments=arguments, before=before)
        self.state.commit()
        self.controller.execute('mm', 'work_bundle', arguments)
        self.state.data['workflow']['bundles'][-1]['status'] = 'running'
        self.state.commit()
        with patch.object(self.controller, 'execute') as execute:
            self.assertIsNone(self.controller.recover())
        execute.assert_not_called()
        self.assertEqual(transaction['status'], 'completed')
        self.assertTrue(transaction['result']['recovered_without_replay'])
        self.assertEqual(transaction['result']['status'], 'work_bundle_stopped')

    def test_uncertain_bundle_never_replays_started_step(self):
        self.state.data['transactions'].append(dict(id=0, role='mm', status='started', started_at=time.time()))
        arguments = dict(template='prepare_stage')
        self.controller.checkpoint('executing', transaction=0, action='work_bundle', arguments=arguments, before=self.state.scope())
        self.state.data['workflow'] = dict(bundles=[dict(request_hash=object_hash(arguments), status='running',
            steps=[dict(action='execute_stage', status='started')])])
        self.state.commit()
        with patch.object(self.controller, 'execute') as execute, self.assertRaisesRegex(RuntimeError, 'no automatic replay'):
            self.controller.recover()
        execute.assert_not_called()

    def test_default_entry_cpu_loop_slices_resumes_and_delivers_without_replaying(self):
        import importlib.util
        import artifact_retention_v1 as retention
        import authored_acceptance_contract_v1 as contract
        import test_authored_acceptance_v1 as authored
        import resident_pool_v1 as resident_pool
        import resident_pool_queue_v1 as resident_queue
        from test_stage_workflow_v1 import pose
        self.fixture.seed()
        self.seed_delivery_inputs()
        self.close_clock()
        entry_spec = importlib.util.spec_from_file_location('workflow_root_cpu_entry', PROJECT / 'run_v1.py')
        entry = importlib.util.module_from_spec(entry_spec)
        entry_spec.loader.exec_module(entry)
        requests = []

        def request(messages, tools):
            role = self.state.role()
            self.assertTrue(all(tool['name'].startswith('act_' + role + '__') for tool in tools))
            position = len(requests)
            if position == 0:
                action, arguments = 'retrieve_methods', dict(symptoms=['surface_contact'], offset=0)
            elif position == 1:
                code = "import json\nfrom pathlib import Path\nPath('/work/poses.json').write_text(json.dumps(" + repr([pose(None)]) + '))\n'
                action, arguments = 'work_bundle', dict(template='register_and_execute', registration=dict(
                    stage='assembly', operation='register_acceptance', code=authored.BOX_CODE,
                    parameters=dict(definition=authored.definition(), evidence_token=object_hash(contract.basis(self.state)))),
                    execution=dict(stage='assembly', operation='novel', code=code))
            elif position == 2:
                attempt = self.state.latest('assembly')
                self.assertTrue(attempt['receipt']['hard_pass'])
                action, arguments = 'review_stage', dict(stage='assembly', token=attempt['artifact_hash'],
                    verdicts=dict(target_fit=True), reason='Actual CPU contact, correspondence and export checks passed.', symptoms=[],
                    comparison=dict(baseline_version=self.state.data.get('preferred_version'), structure='preserved', fit='unknown',
                        recommendation='prefer_current', reason='Current measured rigid fit and visible synthetic pair.', evidence_ids=[attempt['id']]))
            elif position == 3:
                action, arguments = 'approve_handoff', dict(accepted=True, version_choice='prefer_current',
                    reason='Current CPU correspondence and counterexample reports agree.', acceptance_review=self.fixture.acceptance_review())
            else:
                self.fail('Unexpected repeated request after an already committed action')
            ledger = self.directory / 'agents' / role / 'api_ledger.json'
            rows = read(ledger) if ledger.exists() else []
            rows.append(dict(started_at=time.time(), finished_at=time.time(), status='completed', usage=dict(total_tokens=10)))
            save(ledger, rows)
            requests.append(action)
            return decision(role, action, arguments)

        transport = SimpleNamespace(request=request)
        temporary = tempfile.TemporaryDirectory(prefix='cpu_pool_entry_', dir=HERE / 'batches')
        self.addCleanup(temporary.cleanup)
        batch = Path(temporary.name)
        plan = {policy.POLICY: policy.binding(), 'user_statement': 'Synthetic CPU entry test only',
            'cases': [dict(run_name=self.directory.name)]}
        save(batch / 'plan.json', plan)
        save(batch / 'queue.json', dict(status='prepared'))
        with patch.object(self.controller, 'transports', return_value={role: transport for role in ROLES}), \
                patch.object(runtime, 'verify_batch', return_value=plan), \
                patch.object(runtime.fresh.scheduler, 'case', side_effect=lambda batch, name: self.controller.live()), \
                patch.object(retention, 'checked_run', return_value=self.directory), \
                patch.object(resident_pool, 'POOL', batch / 'cpu_pool'), \
                patch.object(resident_queue.os, 'getppid', return_value=os.getpid()), resident_queue.turn(batch):
            arguments = ['case', '--batch', str(batch), '--run-name', self.directory.name, '--send']
            with patch.object(self.controller.services, 'elapsed', side_effect=[0., 0.,
                    self.controller.workflow_binding['settings']['first_slice_seconds'] + 1.]):
                entry.main(arguments)
            self.assertEqual(self.state.data['status'], 'paused_workflow_slice')
            self.assertEqual(len(requests), 1)
            first_clock = read(runtime.fresh.clock.path(self.directory))
            entry.main(arguments)
        self.assertEqual(self.state.data['status'], 'complete')
        self.assertEqual(requests, ['retrieve_methods', 'work_bundle', 'review_stage', 'approve_handoff'])
        self.assertEqual(sum(row['stage'] == 'assembly' for row in self.state.data['attempts']), 1)
        self.assertEqual(len(self.state.data['transactions']), 4)
        self.assertTrue(all(row['status'] == 'completed' for row in self.state.data['transactions']))
        self.assertEqual(read(self.directory / 'workflow/delivery.json')['status'], 'complete')
        last_clock = read(runtime.fresh.clock.path(self.directory))
        self.assertEqual(len(last_clock['sessions']), len(first_clock['sessions']) + 1)
        self.assertGreater(last_clock['elapsed_seconds'], first_clock['elapsed_seconds'])
        delivery = read(self.directory / 'delivery/manifest.json')
        self.assertGreater(retention.verify_delivery(self.directory, delivery), 0)
        for category in ('mm/', 'trellis/', 'solid/', 'assembly/', 'experience/'):
            self.assertTrue(any(row['path'].startswith(category) for row in delivery['files']))
        self.assertFalse((self.directory / 'memory').exists())
        self.assertFalse((self.directory / 'attempts').exists())
        calls = [row for role in ROLES if (self.directory / 'agents' / role / 'api_ledger.json').exists()
            for row in read(self.directory / 'agents' / role / 'api_ledger.json')]
        self.assertEqual(sum(row['usage']['total_tokens'] for row in calls), 40)
        self.assertEqual(queue.outcome(self.directory)['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
