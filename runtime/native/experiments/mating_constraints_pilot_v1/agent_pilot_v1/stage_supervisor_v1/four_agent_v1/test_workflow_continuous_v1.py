from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from common import HERE, digest, manifest, object_hash, read, save
import workflow_diagnostics_v1 as diagnostics
import workflow_evidence_v1 as evidence
import workflow_actions_v1 as actions
import workflow_policy_v1 as policy
import workflow_queue_v1 as queue
import workflow_recovery_v1 as recovery
import workflow_runtime_v1 as runtime
import test_workflow_runtime_v1 as fixture


class DiagnosticTests(unittest.TestCase):
    def test_nested_detail_pointers_and_images_survive_summary(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            root = Path(temporary)
            work = root / 'work'
            work.mkdir()
            value = dict(patches=[dict(faces=list(range(100))) for index in range(60)],
                images=['/work/view_%d.png' % index for index in range(25)], failure='Pairing remains unknown')
            save(work / 'diagnosis.json', value)
            result = diagnostics.collect(root, work)
            self.assertEqual(result['images'], value['images'])
            self.assertEqual(result['patches']['preview'][0]['faces']['detail_pointer'], '/patches/0/faces')
            backend = SimpleNamespace(diagnostic_trial=lambda *args: ({}, root, manifest(root)))
            page = diagnostics.read_detail(backend, 'assembly', 'diagnostic_001', '/patches', 30, 25)
            self.assertEqual(len(page['content']), 25)
            self.assertEqual(page['content'][0]['faces']['detail_pointer'], '/patches/30/faces')

    def test_worker_exit_without_json_still_produces_a_technical_receipt(self):
        class Base:
            def run_worker(self, root, settings, name='worker'):
                return 17

        class Backend(runtime.TimedBackend, Base):
            pass

        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            directory = Path(temporary)
            root = directory / 'diagnostics/diagnostic_000/workspace/cases/fixture'
            root.mkdir(parents=True)
            (root.parents[2] / 'diagnostic.log').write_text('ImportError: missing runtime dependency')
            backend = Backend()
            backend.state = SimpleNamespace(directory=directory)
            result = backend.run_worker(root, dict(stage='assembly', operation='diagnose'), 'diagnostic')
            self.assertEqual(result, 17)
            failure = read(root / 'failure.json')
            self.assertEqual(failure['geometry_verdict'], 'not_established')
            self.assertIn('missing runtime dependency', failure['reason'])
            self.assertFalse(failure['automatic_tool_replay'])

    def test_reinspection_requires_completed_output_bound_inspector_and_unchanged_inputs(self):
        class Base:
            def reinspection_option(self, stage):
                return dict(available=False)

        class Backend(runtime.TimedBackend, Base):
            def root(self, attempt):
                return root

        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            directory = Path(temporary)
            root = directory / 'attempts/trellis_000/workspace/cases/fixture'
            root.mkdir(parents=True)
            save(root / 'worker_result.json', dict(completed=True))
            job = root.parents[2] / 'inspection_job.json'
            save(job, dict(root=str(root), phase='inspect', stage='trellis'))
            record_path = directory / 'unattended/workers/inspection.json'
            record = dict(phase='inspect', state='failed', root=str(root), job=str(job), job_sha256=digest(job))
            save(record_path, record)
            attempt = dict(id='trellis_000', status='rejected', dependencies={'mm': 'mm_000'}, files=manifest(root),
                receipt=dict(evidence=dict(category='worker_timeout', worker_record=str(record_path))))
            backend = Backend()
            backend.state = SimpleNamespace(directory=directory, spec=dict(case_id='fixture'),
                latest=lambda stage: attempt, data=dict(current={'mm': 'mm_000'}))
            self.assertTrue(backend.reinspection_option('trellis')['available'])
            attempt['status'] = 'awaiting_review'
            self.assertTrue(backend.reinspection_option('trellis')['available'])
            attempt['status'] = 'accepted'
            self.assertFalse(backend.reinspection_option('trellis')['available'])
            attempt['status'] = 'rejected'
            save(record_path, dict(record, phase='execute'))
            self.assertFalse(backend.reinspection_option('trellis')['available'])
            save(record_path, record)
            backend.state.data['current']['mm'] = 'mm_001'
            self.assertFalse(backend.reinspection_option('trellis')['available'])
            backend.state.data['current']['mm'] = 'mm_000'
            save(root / 'worker_result.json', dict(completed=True, changed=True))
            with self.assertRaises(ValueError):
                backend.reinspection_option('trellis')

    def test_large_valid_measurements_retained_and_inline_arrays_summarized(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            root = Path(temporary)
            work = root / 'work'
            work.mkdir()
            value = dict(A_faces=list(range(10000)), failure='hole correspondence not established',
                media=['/work/view.png'], normal=[1, 0, 0])
            save(work / 'diagnosis.json', value)
            original = digest(work / 'diagnosis.json')
            result = diagnostics.collect(root, work)
            self.assertLess(len(json.dumps(result)), 4000)
            self.assertEqual(result['A_faces']['count'], 10000)
            self.assertEqual(result['failure'], value['failure'])
            self.assertEqual(result['media'], value['media'])
            self.assertEqual(digest(work / 'diagnosis.json'), original)
            backend = SimpleNamespace(diagnostic_trial=lambda *args: ({}, root, manifest(root)))
            page = diagnostics.read_detail(backend, 'assembly', 'diagnostic_001', '/A_faces', 98, 3)
            self.assertEqual(page['content'], [98, 99, 100])
            self.assertEqual(page['next_offset'], 101)
            with self.assertRaisesRegex(ValueError, 'pointer'):
                diagnostics.read_detail(backend, 'assembly', 'diagnostic_001', '/missing')

    def test_nonfinite_invalid_type_and_oversize_still_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            root = Path(temporary)
            work = root / 'work'
            work.mkdir()
            for value in ('{"metric":NaN}', '[]', 'x' * (diagnostics.MAX_BYTES + 1)):
                (work / 'diagnosis.json').write_text(value)
                with self.assertRaises(ValueError):
                    diagnostics.collect(root, work)

    def test_program_preflight_not_geometry_failure(self):
        self.assertEqual(diagnostics.preflight('import nonexistent_geometry_package')['error_type'], 'ModuleNotFoundError')
        self.assertEqual(diagnostics.preflight('print(')['category'], 'program_error')
        self.assertIsNone(diagnostics.preflight('from shapely.geometry import Polygon\nimport json, numpy'))

    def test_continuous_queue_waits_for_current_case_not_start_next(self):
        rows = [dict(status='deferred', ready_at=50, launches=2), dict(status='pending')]
        self.assertIsNone(queue.choose(rows, 49, continuous=True))
        self.assertIs(queue.choose(rows, 50, continuous=True), rows[0])
        self.assertIs(queue.choose(rows, 49, continuous=False), rows[1])
        self.assertTrue(policy.continuous(policy.settings()))
        with self.assertRaises(ValueError):
            policy.settings(dict(first_slice_seconds=-1))

    def test_different_contract_fields_do_not_exhaust_one_allowance(self):
        from test_workflow_contracts_v1 import state_for
        state = state_for()
        for name in ('token', 'reason', 'verdicts', 'body_assessment'):
            error = actions.contracts.ContractError('review_stage.' + name, 'missing', {})
            recovery.record_contract_failure(state, 'mm', recovery.contract_rejection(state, 'mm', error), 2)
        self.assertEqual(state.data['status'], 'active')
        self.assertIsNone(state.data['pending'])


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.base = fixture.RuntimeTests(methodName='runTest')
        self.base.workflow_settings = {}
        self.addCleanup(self.base.doCleanups)
        self.base.setUp()
        self.controller, self.state, self.directory = self.base.controller, self.base.state, self.base.directory

    def test_legacy_workcopy_signature_cannot_short_circuit_new_durable_diagnosis(self):
        self.base.fixture.seed()
        result = self.controller.execute('assembly', 'diagnose', dict(bundle='assembly_health_v1'))
        self.assertEqual(result['status'], 'completed')
        previous = self.state.data['diagnostics'][-1]
        parameters = previous['assembly_bundle_basis']['parameters']
        previous['signature'] = object_hash(['assembly', self.state.scope(), 'assembly_bundle', None, None, parameters])
        previous['assembly_bundle_basis'].pop('reference_policy')
        self.state.commit()
        import resumable_storage_v1 as storage
        storage.compact_copies(self.state)
        self.assertFalse((Path(previous['root']) / 'inputs/A_occluded.png').exists())
        current = self.controller.execute('assembly', 'diagnose', dict(bundle='assembly_health_v1'))
        self.assertEqual(current['status'], 'completed', current)
        self.assertNotEqual(current['id'], previous['id'])
        self.assertFalse(current.get('cached', False))
        self.assertEqual(previous['status'], 'completed')

    def test_diagnostic_paging_dispatch_without_pointer_preserves_program_and_role_checks(self):
        self.base.fixture.seed()
        code = ('import json\nfrom pathlib import Path\n'
            'Path("/work/diagnosis.json").write_text(json.dumps('
            '{"values":list(range(30)),"purpose":"current numeric evidence"}))\n')
        diagnostic = self.controller.execute('assembly', 'diagnose', dict(code=code))
        current = copy.deepcopy(self.state.data['current'])
        identity = diagnostic['id']
        first = self.controller.execute('assembly', 'read_diagnostic',
            dict(identity=identity, include_code=True, limit=1))
        self.assertEqual(first['pointer'], '')
        self.assertEqual(first['content']['values']['detail_pointer'], '/values')
        self.assertEqual(first['content']['values']['count'], 30)
        self.assertEqual(first['program'], code)
        self.assertEqual(first['next_offset'], 1)
        self.assertFalse(first['new_evidence'])
        second = self.controller.execute('assembly', 'read_diagnostic',
            dict(identity=identity, offset=1, include_code=False))
        self.assertEqual(second['content'], dict(purpose='current numeric evidence'))
        self.assertIsNone(second['program'])
        selected = self.controller.execute('assembly', 'read_diagnostic',
            dict(identity=identity, pointer='/values', offset=5, limit=2))
        self.assertEqual(selected['content'], [5, 6])
        legacy = self.controller.execute('assembly', 'read_diagnostic', dict(identity=identity))
        self.assertEqual(legacy['findings']['values'], list(range(30)))
        self.assertNotIn('pointer', legacy)
        with self.assertRaises(PermissionError):
            self.controller.backend.read_diagnostic('mm', identity, limit=12)
        self.assertEqual(self.state.data['current'], current)
        self.assertEqual(self.state.data['status'], 'active')

    def test_pair_cleanup_large_diagnosis_and_program_repair_continue_to_real_assembly(self):
        self.base.fixture.seed()
        result = self.controller.execute('assembly', 'work_bundle', dict(template='inspect_pair'))
        self.assertEqual(result['status'], 'work_bundle_completed', result)
        self.assertEqual(self.state.data['diagnostics_since_review'], 0)
        health = self.state.data['diagnostics'][-1]
        import resumable_storage_v1 as storage
        storage.compact_copies(self.state)
        self.assertFalse((Path(health['root']) / 'inputs/A_occluded.png').exists())
        reused = self.controller.execute('assembly', 'diagnose', dict(bundle='assembly_health_v1'))
        self.assertTrue(reused['cached'])
        bad = self.controller.execute('assembly', 'diagnose', dict(code='import nonexistent_geometry_package'))
        self.assertEqual(bad['category'], 'program_error')
        self.assertEqual(self.state.data['diagnostics_since_review'], 0)
        attempts = len(self.state.data['attempts'])
        for index in range(6):
            code = ('import json\nfrom pathlib import Path\nfrom shapely.geometry import Polygon\n'
                'Path("/work/diagnosis.json").write_text(json.dumps({"face_ids":list(range(12000)),'
                '"area":Polygon([(0,0),(2,0),(2,1),(0,1)]).area,"measurement":%d}))\n' % index)
            result = self.controller.execute('assembly', 'diagnose', dict(code=code))
            self.assertEqual(result['status'], 'completed', result)
            self.assertEqual(result['findings']['area'], 2.)
            self.assertEqual(result['findings']['face_ids']['count'], 12000)
            self.assertIsNone(self.state.data['pending'])
        self.assertEqual(len(self.state.data['attempts']), attempts)
        self.assertEqual(self.state.data['diagnostics_since_review'], 6)
        detail = self.controller.execute('assembly', 'read_diagnostic',
            dict(identity=result['id'], pointer='/face_ids', offset=100, limit=3))
        self.assertEqual(detail['content'], [100, 101, 102])
        with self.assertRaises(PermissionError):
            diagnostics.read_detail(self.controller.backend, 'mm', result['id'], '/face_ids')
        self.base.fixture.register()
        assembly = self.base.fixture.assembly()
        self.assertTrue(assembly['hard_pass'], assembly)
        self.assertEqual(self.state.latest('assembly')['status'], 'awaiting_review')
        self.assertNotEqual(self.state.data['status'], 'complete')

    def test_forward_current_artifact_and_diagnostic_without_permission_expansion(self):
        self.base.fixture.seed()
        result = self.controller.execute('assembly', 'inspect_B', {})
        solid = self.state.latest('solid')['id']
        self.controller.forward_evidence('assembly', [solid, result['id']])
        self.assertEqual(self.state.data['forwarded_evidence']['assembly'], [result['id']])
        self.assertEqual(self.state.data['forwarded_artifacts']['assembly'][0]['id'], solid)
        for role in ('mm', 'trellis'):
            with self.assertRaises(ValueError):
                self.controller.forward_evidence(role, [result['id']])
        with self.assertRaises(ValueError):
            self.controller.forward_evidence('assembly', ['diagnostic_missing'])
        allowed = actions.schema(self.state, 'assembly', 'inspect_provenance')['properties']['stages']['items']['enum']
        self.assertEqual(set(allowed), {'candidates', 'repair', 'assembly'})
        self.state.latest('solid')['status'] = 'invalidated'
        self.assertFalse(evidence.artifact_guidance(self.state, 'assembly')[0]['current'])

    def test_uncertain_feedback_escalates_even_if_severity_was_normal(self):
        self.base.fixture.seed()
        self.controller.execute('assembly', 'inspect_B', {})
        self.state.data['current']['candidates'] = None
        self.state.commit()
        diagnostic = self.controller.execute('assembly', 'inspect_B', {})
        feedback = dict(usability='uncertain', severity='normal', hypothesis='Interface pairing needs further measurements.',
            repair_direction='Global should coordinate the next diagnostic, not approve assembly.',
            preservation_risks='No geometric changes are proposed.', evidence_ids=[diagnostic['id']])
        result = self.controller.execute('assembly', 'escalate', dict(reason='Need interface evidence.',
            target_stage='candidates', suggested_action='Measure interface correspondence before execution.',
            symptoms=['interface_uncertain'], downstream_feedback=feedback))
        self.assertEqual(result['status'], 'awaiting_global_diagnosis')
        self.assertEqual(self.state.data['downstream_feedback'][-1]['severity'], 'major')

    def test_reinspection_and_cpu_repair_do_not_consume_generation_allowance(self):
        import resource_budget
        self.state.data['attempts'] = [dict(stage='trellis', operation=operation)
            for operation in ['default'] * 2 + ['reinspect', 'novel'] * 4]
        self.assertIsNone(resource_budget.check(self.state, stage='trellis', operation='reinspect'))
        self.assertIsNone(resource_budget.check(self.state, stage='trellis', operation='novel'))
        failure = resource_budget.check(self.state, stage='trellis', operation='default')
        self.assertEqual(failure['observed'], 2)

    def test_same_case_alternate_route_resumes_at_committed_boundary(self):
        self.base.fixture.seed()
        self.state.data['pending'] = dict(kind='escalation', source_role='assembly', from_stage='assembly', reason='Try a measured alternative.')
        self.state.commit()
        args = dict(reason='Need a supported alternate measurement route.', resume_plan=dict(route='measured_planar_route',
            question='Measure the current paired planar supports before selecting a pose.',
            evidence_ids=[self.state.latest('solid')['id']]))
        transaction = dict(id=0, role='global', status='reserved', started_at=1)
        self.state.data['transactions'].append(transaction)
        with patch.object(self.controller, 'execute', wraps=self.controller.execute), patch.object(
                self.controller, 'finish', wraps=self.controller.finish):
            self.controller.dispatch(transaction, dict(action='pause_task', arguments=args, before=self.state.scope()))
        self.assertEqual(self.state.data['status'], 'active')
        self.assertEqual(self.state.role(), 'global')
        self.assertEqual(transaction['status'], 'completed')
        self.assertEqual(self.state.data['workflow']['route'], 'measured_planar_route')

    def test_repeated_request_recovery_keeps_usage_and_uses_new_allowance(self):
        self.state.data.update(status='paused_external_service')
        self.state.data[runtime.fresh.policy.POLICY] = dict(request_resumes=3)
        with patch.object(runtime.fresh.policy, 'classify', return_value=dict(retryable=True)), patch.object(
                runtime.fresh.policy, 'latest_request', return_value={}), patch.object(self.controller.services, 'check', return_value=None):
            self.assertTrue(self.controller.prepare_resume())
        self.assertEqual(self.state.data[runtime.fresh.policy.POLICY]['request_resumes'], 4)
        self.assertEqual(self.state.data['attempts'], [])

    def test_terminal_pause_preserves_checkpoint_and_pending_case_is_not_compacted(self):
        self.base.fixture.seed()
        self.base.seed_delivery_inputs()
        self.base.close_clock()
        row = dict(status='deferred')
        queue.compact_terminal(self.directory, row)
        self.assertTrue((self.directory / 'attempts').exists())
        self.state.data.update(status='paused_needs_evidence', stop_reason='Synthetic unsupported relation after all routes.')
        self.state.commit()
        row['status'] = 'unresolved'
        before = (self.directory / 'state.json').read_bytes()
        queue.compact_terminal(self.directory, row)
        self.assertEqual(row['terminal_storage']['status'], 'checkpoint_retained', row)
        self.assertTrue((self.directory / 'attempts').exists())
        self.assertTrue(row['terminal_storage']['resumable'])
        self.assertFalse((self.directory / 'storage_archive.json').exists())
        self.assertEqual(before, (self.directory / 'state.json').read_bytes())


if __name__ == '__main__':
    unittest.main()
