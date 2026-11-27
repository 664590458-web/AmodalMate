from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from common import HERE, digest, manifest, object_hash, read, save
import workflow_acceptance_v1 as acceptance
import workflow_actions_v1 as actions
import workflow_context_v1 as context
import workflow_evidence_v1 as evidence
import workflow_measurements_v1 as measurements
import workflow_recovery_v1 as recovery
import workflow_queue_v1 as queue


class Workspace(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE / 'reports')
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)


class ActionTests(unittest.TestCase):
    def state(self, role='mm'):
        return SimpleNamespace(role=lambda: role, next_stage=lambda: 'mm', data=dict(consultation=None))

    def test_real_objects_not_json_strings_and_legacy_opt_in(self):
        state = self.state()
        response = dict(output=[dict(type='function_call', name='act_mm__execute_stage',
            arguments=json.dumps(dict(stage='mm', operation='default', parameters=dict(prompt='Complete the visible body.'))))])
        action, value = actions.parse(response, state, 'mm')
        self.assertEqual(action, 'execute_stage')
        self.assertIsInstance(value['parameters'], dict)
        response['output'][0]['name'] = 'act_mm'
        response['output'][0]['arguments'] = json.dumps(dict(action=action, arguments_json=json.dumps(value)))
        with self.assertRaises(PermissionError):
            actions.parse(response, state, 'mm')
        self.assertEqual(actions.parse(response, state, 'mm', legacy=True)[1], value)

    def test_tool_schema_validation_and_role_permissions_share_registry(self):
        state = self.state()
        advertised = actions.tools(state, 'mm')
        self.assertEqual({row['name'].split('__')[1] for row in advertised}, set(actions.available(state, 'mm')))
        with self.assertRaises(PermissionError):
            actions.validate(state, 'mm', 'inspect_B', {})
        with self.assertRaises(ValueError):
            actions.validate(state, 'mm', 'execute_stage', dict(stage='mm', code=42))
        with self.assertRaises(ValueError):
            actions.validate(state, 'mm', 'execute_stage', dict(stage='mm', fabricated_pass=True))
        with self.assertRaises(PermissionError):
            actions.validate(state, 'mm', 'execute_stage', dict(stage='assembly'))

    def test_ambiguous_read_and_mixed_diagnostic_rejected_before_execution(self):
        state = self.state()
        with self.assertRaises(ValueError):
            actions.validate(state, 'mm', 'read_method', dict(id='example', ref=dict(owner='mm', id='example')))
        with self.assertRaises(ValueError):
            actions.validate(state, 'mm', 'diagnose', dict(code='pass', bundle='assembly_health_v1'))
        state.data['consultation'] = dict(role='mm')
        self.assertNotIn('work_bundle', actions.available(state, 'mm'))
        self.assertNotIn('execute_stage', actions.available(state, 'mm'))


class MeasurementTests(unittest.TestCase):
    def test_rigid_frame_invariant_support_and_numeric_primitives(self):
        vertices = np.array([[0., 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        reference = measurements.planar_support(vertices, faces, 0, 1e-7, .01)
        for seed in range(12):
            random = np.random.default_rng(seed)
            rotation, unused = np.linalg.qr(random.normal(size=(3, 3)))
            rotation[:, 0] *= np.linalg.det(rotation)
            translation = random.normal(size=3) * 100
            transformed = vertices @ rotation.T + translation
            result = measurements.planar_support(transformed, faces, 0, 1e-7, .01)
            self.assertEqual(reference['face_ids'], result['face_ids'])
            np.testing.assert_allclose(result['center'], reference['center'] @ rotation.T + translation, atol=1e-10)
            first, second = np.array([0., 0., 0.]), np.array([2., 0., 3.])
            relation = measurements.axis_relation(first @ rotation.T + translation, rotation[:, 2],
                second @ rotation.T + translation, rotation[:, 2])
            self.assertAlmostEqual(relation['line_distance'], 2)
            self.assertAlmostEqual(relation['axial_offset'], 3)
            self.assertAlmostEqual(measurements.plane_separation(first @ rotation.T + translation,
                second @ rotation.T + translation, rotation[:, 2]), 3)

    def test_hole_correspondence_is_not_replaced_by_face_contact(self):
        first = np.array([[0., 0., 0.], [2., 0., 0.]])
        wrong = first + [0., 1., 0.]
        offsets = measurements.paired_hole_offsets(first, wrong, [0, 0, 1])
        np.testing.assert_allclose(offsets['radial'], [1, 1])
        self.assertEqual(measurements.plane_separation(first[0], wrong[0], [0, 0, 1]), 0)
        self.assertNotIn('passed', offsets)
        with self.assertRaises(ValueError):
            measurements.paired_hole_offsets(first, wrong[:1], [0, 0, 1])

    def test_section_clearance_and_invalid_feature_inputs(self):
        values = measurements.section_clearance([[0, 0, 0]], [[10, 0, 0]], [[1, 0, 0], [9, 0, 0]], [1, 0, 0])
        self.assertEqual(values, dict(available_width=10, inserted_width=8, first_gap=1, second_gap=1))
        with self.assertRaises(ValueError):
            measurements.section_clearance([[10, 0, 0]], [[0, 0, 0]], [[1, 0, 0]], [1, 0, 0])
        with self.assertRaises(ValueError):
            measurements.vector_angle_degrees([0, 0, 0], [1, 0, 0])


class AcceptanceTests(Workspace):
    def runner(self, execute):
        runner = acceptance.Runner(self.directory, {}, lambda: self.directory, execute=execute)
        runner.basis = lambda code: object_hash(code)
        return runner

    def test_slow_success_executes_once_not_ninety_then_restart(self):
        inputs = self.directory / 'input'
        inputs.mkdir()
        save(inputs / 'request.json', dict(cases=[]))
        calls = []

        def execute(code, source, directory, seconds, budget_limited):
            calls.append(seconds)
            save(directory / 'work/measurements.json', dict(measurements=[]))
            return dict(status='executed', seconds=103., code_sha256=hashlib.sha256(code.encode()).hexdigest())

        with patch.object(acceptance.clock, 'remaining', return_value=600):
            self.assertEqual(self.runner(execute)('pass', inputs, self.directory / 'sandbox'), dict(measurements=[]))
        self.assertEqual(calls, [180])
        report = read(self.directory / 'sandbox/execution.json')
        self.assertEqual(report['execution_count'], 1)
        self.assertFalse(report['geometry_acceptance'])

    def test_total_budget_limits_single_run_and_no_timeout_replay(self):
        inputs = self.directory / 'input'
        inputs.mkdir()
        execute = Mock(return_value=dict(status='resource_limit', limit_kind='run_budget', seconds=20,
            code_sha256=hashlib.sha256(b'pass').hexdigest()))
        with patch.object(acceptance.clock, 'remaining', return_value=20):
            with self.assertRaises(acceptance.original.AcceptanceBudgetExceeded):
                self.runner(execute)('pass', inputs, self.directory / 'sandbox')
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(execute.call_args.args[-2:], (20, True))
        with patch.object(acceptance.clock, 'remaining', return_value=0):
            with self.assertRaises(acceptance.original.AcceptanceBudgetExceeded):
                self.runner(execute)('pass', inputs, self.directory / 'never_started')
        self.assertEqual(execute.call_count, 1)

    def test_multiple_poses_receive_numeric_preflight_without_a_geometry_verdict(self):
        import preflight_evidence_repair_v1 as evidence_preflight
        proposals = [dict(pose='first'), dict(pose='second')]

        def preflight(root, values, definition, code, directory, **kwargs):
            self.assertEqual(values, proposals[:1])
            save(directory / 'report.json', dict(passed=True, geometry_acceptance=False, execution_count=2))

        with patch.object(evidence_preflight, 'preflight', side_effect=preflight):
            acceptance.preflight(self.directory, proposals, {}, 'pass', self.directory / 'acceptance_preflight')
        report = read(self.directory / 'acceptance_preflight/report.json')
        self.assertEqual(report['proposal_count'], 2)
        self.assertEqual(report['execution_count'], 2)
        self.assertTrue(report['all_selected_and_exported_checks_still_required'])
        self.assertFalse(report['geometry_acceptance'])


class EvidenceTests(Workspace):
    def setUp(self):
        super().setUp()
        self.input = self.directory / 'input_B'
        self.input.mkdir()
        (self.input / 'B_full.ply').write_text('preserved immutable B')
        save(self.directory / 'inputs.json', dict(B=manifest(self.input)))
        save(self.directory / 'release.json', dict(files={}))
        self.scope = 'before'
        self.state = SimpleNamespace(directory=self.directory, spec=dict(case_id='fixture', attachment_type='surface'),
            data=dict(pending=None, diagnostics=[], transactions=[]), role=lambda: 'assembly',
            next_stage=lambda: 'assembly', scope=lambda: self.scope, commit=lambda: None)
        self.root = self.directory / 'diagnostics/diagnostic_000/workspace/cases/fixture'
        save(self.root / 'B_diagnosis.json', dict(media=['B_inspection/view.png']))
        (self.root / 'B_inspection').mkdir()
        Image.new('RGB', (8, 8), 'blue').save(self.root / 'B_inspection/view.png')
        record = dict(id='diagnostic_000', owner='assembly', status='completed', independently_verified=True,
            scope=self.scope, root=str(self.root), findings=read(self.root / 'B_diagnosis.json'), B_available=True,
            dependency_basis=evidence.b_basis(self.state), dependency_artifacts=manifest(self.root))
        record['result_hash'] = object_hash(record['findings'])
        self.state.data['diagnostics'].append(record)
        self.backend = SimpleNamespace(state=self.state)

    def test_reuse_after_workspace_input_cleanup_and_rebound_image(self):
        original = Mock()
        self.scope = 'after'
        with patch.object(evidence, 'b_available', return_value=True):
            result = evidence.inspect_b(self.backend, 'assembly', original)
        self.assertFalse((self.root / 'inputs').exists())
        original.assert_not_called()
        self.assertEqual(result['dependency_reuse_of'], 'diagnostic_000')
        self.assertFalse(result['new_evidence'])
        self.assertEqual(evidence.resolve_image(self.state, result, 'B_inspection/view.png'), self.root / 'B_inspection/view.png')

    def test_mutated_b_is_not_rebound_and_corrupt_result_is_rediagnosed(self):
        original = Mock(return_value=dict(status='failed'))
        (self.root / 'B_diagnosis.json').write_text('{}')
        with patch.object(evidence, 'b_available', return_value=True):
            self.assertEqual(evidence.inspect_b(self.backend, 'assembly', original)['status'], 'failed')
        original.assert_called_once()
        self.assertEqual(self.state.data['diagnostics'][0]['status'], 'invalidated')
        (self.input / 'B_full.ply').write_text('tampered')
        with patch.object(evidence, 'b_available', return_value=True), self.assertRaises(ValueError):
            evidence.inspect_b(self.backend, 'assembly', original)

    def test_no_role_permission_or_active_work_cleanup_bypass(self):
        with self.assertRaises(PermissionError):
            evidence.inspect_b(self.backend, 'mm', Mock())
        self.state.data['transactions'] = [dict(status='started')]
        original = Mock()
        self.assertEqual(evidence.compact_safe(self.state, original)['removed_files'], 0)
        original.assert_not_called()


class SchedulingTests(unittest.TestCase):
    def plan(self):
        from workflow_policy_v1 import POLICY
        return {POLICY: dict(settings=dict(delivery_retries=2)),
            'execution': dict(request_resumes=1, cooldown_seconds=30)}

    def test_first_pass_then_round_robin_and_no_budget_reset(self):
        rows = [dict(run_name='slow', status='pending', launches=1, resumes=0),
            dict(run_name='fresh', status='pending', launches=0, resumes=0)]
        result = dict(status='deferred', category='cooperative_slice', scope='case', retryable=True, seconds=1801)
        queue.settle(rows[0], result, self.plan(), 8000, 0)
        self.assertEqual(queue.choose(rows, 0)['run_name'], 'fresh')
        rows[1].update(status='deferred', ready_at=0, launches=1)
        rows[0]['launches'] = 2
        self.assertEqual(queue.choose(rows, 0)['run_name'], 'fresh')
        queue.settle(rows[0], result, self.plan(), 0, 100)
        self.assertEqual(rows[0]['status'], 'unresolved')
        self.assertEqual(sum(item['seconds'] for item in rows[0]['attempt_results']), 3602)

    def test_delivery_retry_separate_from_geometry_and_global_fault_pauses(self):
        row = dict(status='running', resumes=0)
        result = dict(status='delivery_pending', category='delivery_incomplete', scope='case', retryable=True)
        for index in range(3):
            queue.settle(row, result, self.plan(), 0, index * 60)
        self.assertEqual(row['delivery_retries'], 2)
        self.assertEqual(row['status'], 'execution_failed')
        self.assertEqual(queue.settle(row, dict(scope='batch', category='shared_storage'), self.plan(), 500, 0), 'pause')

    def test_defer_and_resume_are_committed_and_keep_counters(self):
        data = dict(status='active', current={'mm': 'mm_000'}, transactions=[dict(status='completed')], usage=123)
        state = SimpleNamespace(data=data, scope=lambda: 'same', commit=Mock())
        recovery.defer(state, 'slice')
        self.assertTrue(recovery.resume(state))
        self.assertEqual(state.data['usage'], 123)
        state.data['transactions'][0]['status'] = 'started'
        with self.assertRaises(ValueError):
            recovery.defer(state, 'unsafe')

    def test_program_guard_does_not_count_collision_as_program_failure(self):
        wrapped = dict(status='work_bundle_stopped', steps=[dict(status='failed', error_type='ValueError',
            reason='Acceptance execution failed without replay: resource_limit')])
        self.assertEqual(recovery.program_failure(SimpleNamespace(data={}), wrapped)[0], 'ValueError')
        state = SimpleNamespace(data=dict(status='active', current={'solid': 'solid_000'}, attempts=[
            dict(id='solid_000', stage='solid', status='accepted', artifact_hash='solid')]),
            next_stage=lambda: 'assembly', commit=lambda: None)
        for index in range(3):
            recovery.record_failure(state, 'assembly', 'execute_stage', dict(stage='assembly'),
                dict(status='rejected_by_controller', error_type='NameError', reason='name missing'), 2)
        self.assertTrue(state.data['workflow']['route_guard']['exhausted'])
        self.assertIsNone(recovery.program_failure(state, dict(hard_pass=False, status='rejected')))


if __name__ == '__main__':
    unittest.main()
