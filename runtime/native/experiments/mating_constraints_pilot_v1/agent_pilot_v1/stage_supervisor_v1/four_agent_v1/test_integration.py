from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

from common import HERE, ROLES, digest, load, manifest, read, save
from memory_store import migrate
from state import State
from runtime import Backend, Controller
from adapters import channel_candidates, channel_assemble
from mating import evaluate, spherical_cutter
from regions import mesh_from, solid, validate_proposal, render_region


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_reinspect_preserves_output_and_requires_new_review(self):
        state = self.fixture()
        backend = Backend(state)
        backend.execute('mm', 'mm')
        previous = state.latest('mm')
        state.review('mm', 'mm', previous['artifact_hash'], {'body_consistency': False, 'target_intent': False}, 'Fixture post-execution failure', [])
        root = backend.root(previous)
        save(root / 'failure.json', dict(error_type='ModuleNotFoundError', reason="No module named 'numba'"))
        previous['files'] = manifest(root)
        state.commit()
        checksum = digest(root / 'outputs/mm/A_completed.png')
        self.assertTrue(backend.reinspection_option('mm')['available'])
        result = backend.execute('mm', 'mm', operation='reinspect', plan=dict(cause='Recorded inspector dependency failure',
            change='Reinspect preserved output in separate process', expected_check='Independent RGB check and fresh review', evidence_ids=[previous['id']]))
        self.assertTrue(result['hard_pass'])
        self.assertEqual(result['status'], 'awaiting_review')
        self.assertEqual(digest(backend.root(state.latest('mm')) / 'outputs/mm/A_completed.png'), checksum)
        self.assertEqual(previous['status'], 'rejected')

    def test_reinspection_cannot_override_geometry_rejection(self):
        state = self.fixture()
        backend = Backend(state)
        backend.execute('mm', 'mm')
        previous = state.latest('mm')
        state.review('mm', 'mm', previous['artifact_hash'], {'body_consistency': False, 'target_intent': False}, 'Wrong shape', [])
        self.assertFalse(backend.reinspection_option('mm')['available'])
        with self.assertRaises(ValueError):
            backend.execute('mm', 'mm', operation='reinspect')

    def test_executor_and_inspector_have_distinct_processes(self):
        import subprocess
        state = self.fixture()
        backend = Backend(state)
        attempt = state.begin('mm', 'mm', 'default')
        root = backend.prepare(attempt)
        with patch('subprocess.run', return_value=subprocess.CompletedProcess([], 0)) as runner:
            backend.run_worker(root, dict(stage='scale', operation='default', parameters={}))
        self.assertEqual(runner.call_count, 2)
        directory = root.parent.parent.parent
        self.assertEqual(read(directory / 'worker_job.json')['phase'], 'execute')
        self.assertEqual(read(directory / 'inspection_job.json')['phase'], 'inspect')

    def fixture(self, generation_authorized=False):
        source = self.root / 'source'
        (source / 'outputs/mm').mkdir(parents=True)
        image = Image.new('RGB', (32, 32), (100, 140, 180))
        image.save(source / 'outputs/mm/A_completed.png')
        directory = self.root / 'run'
        (directory / 'input_A').mkdir(parents=True)
        (directory / 'input_B').mkdir()
        image.save(directory / 'input_A/A_visible_white.png')
        image.save(directory / 'input_A/A_occluded.png')
        Image.new('L', (32, 32), 0).save(directory / 'input_A/occluder_mask.png')
        (directory / 'input_A/prompt.txt').write_text('Complete the body')
        spec = dict(case_id='synthetic', intent='Complete the body', attachment_type='spherical_socket_ball',
            generation_authorized=generation_authorized, imports=dict(mm=dict(root=str(source), files=manifest(source))))
        state = State.create(directory, spec)
        save(directory / 'inputs.json', dict(A=manifest(directory / 'input_A'), B=manifest(directory / 'input_B')))
        for role in ROLES:
            save(directory / 'memory' / role / 'catalog.json', dict(methods=[]))
        save(directory / 'memory/global/cross_role_index.json', [])
        return state

    def test_real_worker_import_and_sandbox_isolation(self):
        state = self.fixture()
        snapshot = Controller(state.directory).snapshot('mm')
        body = json.loads(snapshot[1]['content'][0]['text'])
        self.assertFalse(body['generation_authorized'])
        self.assertTrue(body['reusable_stage_artifact']['available'])
        self.assertEqual(body['reusable_stage_artifact']['action']['arguments']['operation'], 'default')
        backend = Backend(state)
        result = backend.execute('mm', 'mm')
        self.assertTrue(result['hard_pass'])
        attempt = state.latest('mm')
        state.review('mm', 'mm', attempt['artifact_hash'], dict(body_consistency=True, target_intent=True), 'Synthetic test', [])
        state.approve_handoff('global', True, 'Test handoff')
        private = self.root / '.env'
        private.touch()
        diagnostic = backend.diagnostic('trellis', "import pathlib,json\njson.dump({'host_visible':pathlib.Path(PRIVATE_MARKER).exists(),'B_visible':pathlib.Path('/input/inputs/B_full.ply').exists(),'input_exists':pathlib.Path('/input/inputs/A_occluded.png').exists()},open('/work/diagnosis.json','w'))".replace('PRIVATE_MARKER', repr(str(private))))
        self.assertEqual(diagnostic['status'], 'completed')
        self.assertFalse(diagnostic['findings']['host_visible'])
        self.assertFalse(diagnostic['findings']['B_visible'])
        self.assertTrue(diagnostic['findings']['input_exists'])
        with self.assertRaises(PermissionError):
            backend.diagnostic('trellis', kind='inspect_b')

    def test_consultation_cannot_mutate_or_access_other_memory(self):
        state = self.fixture()
        state.data['pending'] = dict(kind='escalation', reason='stage uncertainty')
        state.commit()
        controller = Controller(state.directory)
        controller.execute('global', 'consult_role', dict(role='mm', symptoms=['missing_target']))
        self.assertEqual(controller.state.role(), 'mm')
        with self.assertRaises(PermissionError):
            controller.execute('mm', 'execute_stage', dict(stage='mm'))
        controller.execute('mm', 'return_advice', dict(advice='Inspect the current MM target, not downstream material.', evidence_ids=[]))
        self.assertEqual(controller.state.role(), 'global')
        self.assertEqual(controller.state.data['attempts'], [])

    def test_forwarded_evidence_is_scoped_and_withheld_from_mm(self):
        state = self.fixture()
        state.data['pending'] = dict(kind='escalation', reason='Cross-stage evidence')
        for index in range(2):
            state.data['diagnostics'].append(dict(id='diagnostic_%03d' % index, owner='assembly', stage='repair',
                status='completed', scope='historical', B_available=True, result_hash='hash_%d' % index,
                findings=dict(measured_deficit=index + 1)))
        state.commit()
        controller = Controller(state.directory)
        with self.assertRaises(PermissionError):
            controller.execute('global', 'consult_role', dict(role='mm', symptoms=['thin_backing'], evidence_ids=['diagnostic_000']))
        self.assertIsNone(controller.state.data.get('consultation'))
        controller.execute('global', 'consult_role', dict(role='trellis', symptoms=['thin_backing'], evidence_ids=['diagnostic_000']))
        body = json.loads(controller.snapshot('trellis')[1]['content'][0]['text'])
        self.assertEqual([row['id'] for row in body['forwarded_evidence']], ['diagnostic_000'])
        self.assertTrue(body['forwarded_evidence'][0]['historical_scope'])
        with self.assertRaises(PermissionError):
            controller.execute('trellis', 'execute_stage', dict(stage='trellis'))

    def test_unsupported_parameters_do_not_start_attempt(self):
        state = self.fixture()
        with self.assertRaises(ValueError):
            Backend(state).execute('mm', 'mm', parameters=dict(collision_volume_mm3=10))
        self.assertEqual(state.data['attempts'], [])

    def test_rework_has_fresh_generator_output_and_failures_are_reviewable(self):
        state = self.fixture(generation_authorized=True)
        backend = Backend(state)
        backend.execute('mm', 'mm')
        first = state.latest('mm')
        state.review('mm', 'mm', first['artifact_hash'], dict(body_consistency=False, target_intent=False), 'Target missing', ['missing_target'])
        original = manifest(backend.root(first))
        def fail_after_output_check(root, settings, name='worker'):
            self.assertFalse((root / 'outputs/mm').exists())
            raise RuntimeError('Simulated unavailable generator environment')
        with patch.object(backend, 'run_worker', side_effect=fail_after_output_check):
            result = backend.execute('mm', 'mm', parameters=dict(prompt='Complete the occluded body.'),
                plan=dict(cause='Target missing', change='Use a targeted completion prompt',
                expected_check='Continuous intended target', evidence_ids=[first['id']]))
        self.assertFalse(result['hard_pass'])
        self.assertEqual(state.latest('mm')['status'], 'awaiting_review')
        self.assertEqual(manifest(backend.root(first)), original)

    def test_scheduler_contract_has_no_repair_handoff(self):
        state = self.fixture()
        body = json.loads(Controller(state.directory).snapshot('mm')[1]['content'][0]['text'])
        self.assertIn('repair', body['scheduler_contract']['no_handoff_after_stages'])
        self.assertNotIn('repair', body['scheduler_contract']['handoff_after_stages'])
        self.assertIn('execute_stage assembly', body['scheduler_contract']['accepted_repair_next'])

    def test_invalidated_import_is_explicit_and_requires_review(self):
        state = self.fixture()
        backend = Backend(state)
        backend.execute('mm', 'mm')
        previous = state.latest('mm')
        state.review('mm', 'mm', previous['artifact_hash'], dict(body_consistency=True, target_intent=True), 'Synthetic', [])
        state.approve_handoff('global', True, 'Synthetic')
        state.data['pending'] = dict(kind='escalation', reason='Owning-stage assessment')
        state.rollback('global', 'mm', 'Owning-stage assessment', 'Inspect without regeneration')
        snapshot = json.loads(Controller(state.directory).snapshot('mm')[1]['content'][0]['text'])
        self.assertEqual(snapshot['reusable_stage_artifact']['action']['arguments']['operation'], 'import')
        with self.assertRaisesRegex(ValueError, 'Rework needs evidence'):
            backend.execute('mm', 'mm', operation='import')
        plan = dict(cause='Read-only assessment rollback', change='Restore frozen baseline for fresh review',
            expected_check='Original pixels and independent checks unchanged', evidence_ids=[previous['id']])
        result = backend.execute('mm', 'mm', operation='import', plan=plan)
        self.assertTrue(result['hard_pass'])
        self.assertEqual(state.latest('mm')['status'], 'awaiting_review')
        self.assertEqual(state.latest('mm')['operation'], 'import')
        self.assertEqual(state.latest('mm')['files']['outputs/mm/A_completed.png'], previous['files']['outputs/mm/A_completed.png'])

    def test_changed_upstream_blocks_stale_import(self):
        state = self.fixture()
        backend = Backend(state)
        backend.execute('mm', 'mm')
        attempt = state.latest('mm')
        state.review('mm', 'mm', attempt['artifact_hash'], dict(body_consistency=True, target_intent=True), 'Synthetic', [])
        state.approve_handoff('global', True, 'Synthetic')
        state.spec['imports']['trellis'] = dict(root='unused', files={})
        self.assertTrue(backend.import_option('trellis')['available'])
        attempt['files']['outputs/mm/A_completed.png'] = 'changed_upstream_hash'
        self.assertFalse(backend.import_option('trellis')['available'])
        with self.assertRaisesRegex(ValueError, 'Upstream differs'):
            backend.execute('trellis', 'trellis', operation='import')

    def test_provenance_is_owned_read_only_and_tamper_checked(self):
        state = self.fixture()
        backend = Backend(state)
        backend.execute('mm', 'mm')
        before = manifest(backend.root(state.latest('mm')))
        result = backend.provenance('mm', ['mm'])
        self.assertTrue(result['stages'][0]['frozen_source_verified'])
        self.assertTrue(all(row['frozen_source_matches'] for row in result['stages'][0]['records']))
        self.assertEqual(manifest(backend.root(state.latest('mm'))), before)
        controller = Controller(state.directory)
        self.assertTrue(controller.execute('mm', 'inspect_provenance', dict(stages=['mm']))['new_information'])
        self.assertFalse(controller.execute('mm', 'inspect_provenance', dict(stages=['mm']))['new_information'])
        with self.assertRaises(PermissionError):
            backend.provenance('trellis', ['mm'])
        (backend.root(state.latest('mm')) / 'outputs/mm/A_completed.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Frozen artifact changed'):
            backend.provenance('mm', ['mm'])

    def test_changed_dependency_prepares_from_new_upstream(self):
        state = self.fixture()
        backend = Backend(state)
        old = dict(id='trellis_000', stage='trellis', dependencies={'mm': 'mm_000'})
        upstream = dict(id='mm_001', stage='mm', dependencies={})
        for attempt, marker in ((old, 'stale'), (upstream, 'current')):
            output = backend.root(attempt) / 'outputs/mm'
            output.mkdir(parents=True)
            (output / 'marker.txt').write_text(marker)
        state.data['attempts'].extend([old, upstream])
        current = dict(id='trellis_001', stage='trellis', dependencies={'mm': 'mm_001'})
        state.data['attempts'].append(current)
        root = backend.prepare(current)
        self.assertEqual((root / 'outputs/mm/marker.txt').read_text(), 'current')

    def test_diagnostic_cache_and_soft_coordination_checkpoint(self):
        state = self.fixture()
        backend = Backend(state)
        backend.execute('mm', 'mm')
        first = state.latest('mm')
        state.review('mm', 'mm', first['artifact_hash'], dict(body_consistency=True, target_intent=True), 'Synthetic', [])
        state.approve_handoff('global', True, 'Synthetic')
        def diagnose(root, settings, name='diagnostic'):
            save(root / 'diagnosis.json', dict(measure=settings['code']))
            return 0
        with patch.object(backend, 'run_worker', side_effect=diagnose):
            backend.diagnostic('trellis', 'measurement_0')
            before = sorted((state.directory / 'diagnostics').iterdir())
            self.assertTrue(backend.diagnostic('trellis', 'measurement_0')['cached'])
            self.assertEqual(sorted((state.directory / 'diagnostics').iterdir()), before)
            for index in range(1, 8):
                backend.diagnostic('trellis', 'measurement_' + str(index))
        self.assertEqual(state.data['status'], 'active')
        self.assertEqual(state.data['pending']['kind'], 'diagnostic_progress_review')
        self.assertEqual(state.role(), 'global')
        controller = Controller(state.directory)
        before_scope = controller.state.scope()
        before_attempts = json.loads(json.dumps(controller.state.data['attempts']))
        controller.execute('global', 'resume_specialist', dict(directive='Continue the measured next diagnostic without rollback or invalidation'))
        self.assertIsNone(controller.state.data['pending'])
        self.assertEqual(controller.state.scope(), before_scope)
        self.assertEqual(controller.state.data['attempts'], before_attempts)

    def test_resume_cannot_bypass_real_handoff_or_region(self):
        state = self.fixture()
        controller = Controller(state.directory)
        for kind in ('handoff', 'region'):
            controller.state.data['pending'] = dict(kind=kind)
            with self.assertRaisesRegex(ValueError, 'Cannot bypass'):
                controller.execute('global', 'resume_specialist', dict(directive='This must not override a required numerical or region review'))

    def test_invalidated_diagnostics_use_accepted_upstream(self):
        state = self.fixture()
        backend = Backend(state)
        first = dict(id='mm_000', stage='mm', status='accepted')
        stale = dict(id='trellis_000', stage='trellis', status='invalidated')
        state.data['attempts'].extend([first, stale])
        state.data['current'].update(mm=first['id'], trellis=stale['id'])
        self.assertEqual(backend.latest_root('trellis'), backend.root(first))
        stale['status'] = 'rejected'
        self.assertEqual(backend.latest_root('trellis'), backend.root(stale))

    def trial(self, backend):
        return backend.diagnostic('mm', "import numpy as np,json\nnp.savez('/work/trial.npz',value=np.array([7.]))\njson.dump({'trial':True},open('/work/diagnosis.json','w'))")

    def test_preserved_trial_is_owned_and_read_only_in_sandbox(self):
        state = self.fixture()
        backend = Backend(state)
        first = self.trial(backend)
        detail = backend.read_diagnostic('mm', first['id'])
        self.assertIn('np.savez', detail['program'])
        self.assertIn('work/trial.npz', [row['path'] for row in detail['artifacts']])
        private = self.root / '.env'
        private.touch()
        code = "import numpy as np,json,pathlib\npath=pathlib.Path('/input/trials/diagnostic_000/work/trial.npz')\nvalue=float(np.load(path)['value'][0])\ntry:\n path.write_bytes(b'changed')\n writable=True\nexcept OSError:\n writable=False\njson.dump({'value':value,'writable':writable,'host_visible':pathlib.Path(PRIVATE_MARKER).exists()},open('/work/diagnosis.json','w'))".replace('PRIVATE_MARKER', repr(str(private)))
        result = backend.diagnostic('mm', code, reuse_diagnostics=[first['id']])
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['findings'], dict(value=7., writable=False, host_visible=False))
        with self.assertRaises(PermissionError):
            backend.read_diagnostic('trellis', first['id'])

    def test_stale_trial_requires_adaptation_and_tampering_rejected(self):
        state = self.fixture()
        backend = Backend(state)
        first = self.trial(backend)
        state.data['attempts'].append(dict(id='mm_changed', stage='mm', status='accepted', artifact_hash='changed'))
        state.data['current']['mm'] = 'mm_changed'
        with self.assertRaisesRegex(ValueError, 'unchanged current evidence scope'):
            backend.trial_sources('mm', [first['id']])
        self.assertTrue(backend.read_diagnostic('mm', first['id'])['historical_scope'])
        (state.directory / 'diagnostics' / first['id'] / 'sandbox/work/trial.npz').write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'Frozen artifact changed'):
            backend.read_diagnostic('mm', first['id'])

    def test_trial_reuse_does_not_skip_independent_stage_review(self):
        state = self.fixture()
        backend = Backend(state)
        first = self.trial(backend)
        state.data['retrievals'].append(dict(role='mm', scope=state.scope()))
        state.commit()
        code = "from PIL import Image\nimport numpy as np\nassert float(np.load('/input/trials/diagnostic_000/work/trial.npz')['value'][0])==7.\nImage.open('/input/inputs/A_visible_white.png').save('/work/A_completed.png')"
        result = backend.execute('mm', 'mm', operation='novel', code=code, reuse_diagnostics=[first['id']])
        self.assertTrue(result['hard_pass'])
        self.assertEqual(state.latest('mm')['status'], 'awaiting_review')
        self.assertEqual(state.latest('mm')['reused_diagnostics'], [first['id']])

    def test_b_informed_trial_is_not_available_before_assembly_stage(self):
        state = self.fixture()
        backend = Backend(state)
        first = self.trial(backend)
        state.data['diagnostics'][0].update(owner='assembly', B_available=True)
        with self.assertRaisesRegex(PermissionError, 'accepted solid handoff'):
            backend.read_diagnostic('assembly', first['id'])

    def test_method_read_only_counts_new_details_once(self):
        state = self.fixture()
        save(state.directory / 'memory/mm/catalog.json', dict(methods=[dict(id='symmetry', owner='mm', stages=['mm'], tags=['symmetry'])]))
        controller = Controller(state.directory)
        first = controller.execute('mm', 'read_method', dict(id='symmetry'))
        second = controller.execute('mm', 'read_method', dict(id='symmetry'))
        self.assertTrue(first['new_information'])
        self.assertFalse(second['new_information'])

    def test_channel_A_only_detection_and_export(self):
        root = self.root / 'geometry'
        housing = trimesh.creation.box(extents=[12, 20, 10])
        cutter = trimesh.creation.box(extents=[8, 24, 6])
        housing = mesh_from(solid(housing) - solid(cutter))
        for directory in ('outputs/solid_repair_final', 'outputs/stage_repair', 'inputs'):
            (root / directory).mkdir(parents=True)
        for name in ('solid_repair_final/raw.npz', 'stage_repair/repaired.npz'):
            np.savez(root / 'outputs' / name, vertices=housing.vertices, faces=housing.faces)
        save(root / 'outputs/scale_then_axis_v1/observation/scale_only.json', dict(scale_mm_per_model_unit=1.))
        detected = channel_candidates(root)
        self.assertTrue(detected['candidates'])
        self.assertFalse(detected['B_used'])
        mating = trimesh.creation.box(extents=[7, 30, 5])
        mating.export(root / 'inputs/B_full.ply')
        result = channel_assemble(root)
        self.assertTrue(result['passed'])
        self.assertLessEqual(result['export_validation']['full_B_overlap_mm3'], 1e-6)
        self.assertTrue(result['export_validation']['B_faces_unchanged'])
        self.assertTrue((root / 'outputs/stage_assembly/assembly.glb').exists())
        preview = self.root / 'region.jpg'
        region = validate_proposal(dict(coordinate_frame='A_native_mm', model_hash='mesh',
            volumes=[dict(type='box', bounds_mm=[[-6,-5,-5],[6,5,5]])],
            reason='Synthetic region near the channel opening', evidence_ids=['candidate']), 'mesh', {'candidate'})
        render_region(housing, region, preview)
        self.assertTrue(preview.is_file())

    def test_sphere_fit_collision_and_separation_checks_unchanged(self):
        radius = 3.7
        outer = trimesh.creation.cylinder(radius=5., height=4.8, sections=96)
        outer.apply_translation([0., 0., -1.9])
        housing = mesh_from(solid(outer) - spherical_cutter(radius, [0., 0., 0.]))
        ball = trimesh.creation.icosphere(subdivisions=3, radius=radius)
        rod = trimesh.creation.cylinder(radius=1.2, height=9., sections=48)
        rod.apply_translation([0., 0., 5.])
        mating = mesh_from(solid(ball) + solid(rod))
        feature = dict(center_mm=[0., 0., 0.], radius_mm=radius, opening_axis=[0., 0., 1.])
        self.assertTrue(evaluate(housing, mating, feature, feature, np.eye(3), np.zeros(3))['static_pass'])
        separated = evaluate(housing, mating, feature, feature, np.eye(3), [15., 0., 0.])
        self.assertTrue(separated['full_B_collision_pass'])
        self.assertFalse(separated['static_pass'])
        obstruction = trimesh.creation.box(extents=[4., 4., 2.])
        obstruction.apply_translation([4., 0., -2.])
        headed = mesh_from(solid(mating) + solid(obstruction))
        self.assertFalse(evaluate(housing, headed, feature, feature, np.eye(3), np.zeros(3))['static_pass'])


if __name__ == '__main__':
    unittest.main()
