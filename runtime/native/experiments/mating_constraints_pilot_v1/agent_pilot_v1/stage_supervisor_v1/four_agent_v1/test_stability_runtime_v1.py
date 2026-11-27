from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

from common import CPU, HERE, STAGES, digest, manifest, object_hash, read, save
import stability_reliability_v1 as previous
import stability_runtime_v1 as runtime
import stability_runtime_worker_v1 as worker
from stability_runtime_bootstrap_v1 import cold_probe
from stability_preserved_solid_v1 import finish_preserved, validate_geometry
import test_mm_geometry_reasoning as mm_fixture
import test_authored_acceptance_v1 as acceptance_fixture
from test_stage_workflow_v1 import WorkflowFixture


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temporary.cleanup)
        self.run = Path(temporary.name) / 'run'
        self.spec = dict(case_id='case', **{previous.POLICY: previous.policy_binding(), runtime.POLICY: runtime.policy_binding()})
        save(self.run / 'spec.json', self.spec)
        save(self.run / 'state.json', dict(attempts=[], diagnostics=[]))

    def job(self, stage='mm', folder='diagnostics', operation='diagnose', name=None):
        directory = self.run / folder / (stage + '_000')
        root = directory / 'workspace/cases/case'
        root.mkdir(parents=True, exist_ok=True)
        inputs = root / 'inputs'
        inputs.mkdir(exist_ok=True)
        Image.new('RGB', (16, 16), (80, 140, 200)).save(inputs / 'A_occluded.png')
        (root / 'outputs').mkdir(exist_ok=True)
        code = ('import json\nfrom pathlib import Path\nfrom PIL import Image\n'
            'image=Image.open("/input/inputs/A_occluded.png")\n'
            'Path("/work/diagnosis.json").write_text(json.dumps({"size":list(image.size),"B_present":Path("/input/inputs/B_full.ply").exists()}))\n')
        job = directory / (name or ('diagnostic_job.json' if folder == 'diagnostics' else 'worker_job.json'))
        settings = dict(root=str(root), run_directory=str(self.run), run_spec_sha256=digest(self.run / 'spec.json'),
            stage=stage, operation=operation, sandbox=str(directory / 'sandbox'), code=code,
            stability_original_worker='stage_worker.py', attachment_type='synthetic_shape',
            **{previous.POLICY: previous.policy_binding(), runtime.POLICY: runtime.policy_binding()})
        if folder == 'attempts':
            settings['phase'] = 'execute'
        save(job, settings)
        settings['job'] = str(job)
        return settings

    def execute(self, settings):
        environment = dict(os.environ, PYTHONPATH=str(HERE / 'vendor/controller_http'), OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
        return subprocess.run([CPU, '-B', str(HERE / 'stability_runtime_worker_v1.py'), '--job', settings['job']],
            cwd=HERE, env=environment, text=True, capture_output=True, timeout=120)

    def test_cold_process_boolean_probe(self):
        result = cold_probe()
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(result['difference_volume'], .992, places=7)

    def test_new_worker_imports_geometry_with_minimal_pythonpath(self):
        environment = dict(os.environ, PYTHONPATH=str(HERE / 'vendor/controller_http'))
        code = 'import stability_runtime_worker_v1; from stability_runtime_bootstrap_v1 import probe; print(probe()["passed"])'
        result = subprocess.run([CPU, '-B', '-c', code], cwd=HERE, env=environment, text=True, capture_output=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), 'True')

    def test_actual_diagnostic_subprocesses_mm_solid_assembly(self):
        for stage in ('mm', 'solid', 'assembly'):
            with self.subTest(stage=stage):
                settings = self.job(stage)
                result = self.execute(settings)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(read(Path(settings['root']) / 'diagnosis.json'), dict(size=[16, 16], B_present=False))
                self.assertFalse((Path(settings['root']) / 'worker_result.json').exists())

    def test_diagnostic_variants_and_b_permissions(self):
        for operation in ('diagnose', 'known_diagnostic', 'inspect_b'):
            self.assertEqual(worker.validate(self.job('assembly', operation=operation))[0], self.run)
        with self.assertRaises(PermissionError):
            worker.validate(self.job('mm', operation='inspect_b'))

    def test_reject_wrong_run_case_version_symlink_delegate_and_operation(self):
        original = self.job()
        for change in ('run', 'case', 'version', 'delegate', 'operation', 'phase', 'payload'):
            with self.subTest(change=change):
                settings = copy.deepcopy(original)
                if change == 'run':
                    settings['root'] = str(self.run.parent / 'other/diagnostics/mm_000/workspace/cases/case')
                elif change == 'case':
                    settings['root'] += '_other'
                elif change == 'version':
                    settings['run_spec_sha256'] = 'stale'
                elif change == 'delegate':
                    settings['stability_original_worker'] = 'unknown.py'
                elif change == 'operation':
                    settings['operation'] = 'default'
                elif change == 'phase':
                    settings['phase'] = 'execute'
                else:
                    settings['code'] = 'modified after submission'
                with self.assertRaises((ValueError, PermissionError)):
                    worker.run(settings)
                self.assertFalse((Path(original['root']) / 'failure.json').exists())
        alias = self.run.parent / 'alias'
        alias.symlink_to(self.run, target_is_directory=True)
        settings = dict(original, root=str(alias / Path(original['root']).relative_to(self.run)))
        with self.assertRaises(PermissionError):
            worker.validate(settings)

    def test_sandbox_still_denies_host_reads(self):
        settings = self.job()
        settings['code'] = 'from pathlib import Path\nPath("/work/diagnosis.json").write_text(Path("/etc/hostname").read_text())\n'
        save(Path(settings['job']), {key: value for key, value in settings.items() if key != 'job'})
        result = self.execute(settings)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((Path(settings['root']) / 'diagnosis.json').exists())

    def test_explicit_recovery_preserves_old_controls_and_rejects_stale_spec(self):
        settings = self.job()
        old_spec = dict(self.spec)
        old_spec.pop(runtime.POLICY)
        save(self.run / 'spec.json', old_spec)
        save(self.run / 'state.json', dict(status='paused_needs_evidence', transactions=[], attempts=[]))
        save(self.run / 'release.json', dict(files={}))
        save(self.run / 'inputs.json', dict(A={}, B={}))
        save(Path(settings['root']) / 'failure.json', dict(error_type='ValueError', reason='Bound new-run stability worker required'))
        before = {name: digest(self.run / name) for name in ('spec.json', 'state.json', 'release.json')}
        with patch.object(runtime, 'overlay_path', return_value=self.run.parent / 'recovery/authorization.json'), \
                patch.object(runtime, 'cold_probe', return_value=dict(passed=True)):
            with self.assertRaises(ValueError):
                runtime.authorize_recovery(self.run, '')
            record = runtime.authorize_recovery(self.run, 'Fix the diagnosed execution failures')
            self.assertFalse(record['automatic_resume'])
            self.assertEqual(runtime.verify_binding(self.run), runtime.policy_binding())
            self.assertEqual({name: digest(self.run / name) for name in before}, before)
            save(self.run / 'spec.json', dict(old_spec, changed=True))
            with self.assertRaises(ValueError):
                runtime.verify_binding(self.run)

    def test_actual_solid_execution_and_independent_inspection(self):
        settings = self.job('solid', 'attempts', 'default')
        root = Path(settings['root'])
        (root / 'models').mkdir()
        (root / 'reports').mkdir()
        mesh = trimesh.creation.box(extents=[.3, .2, .1])
        source = root / 'outputs/official_geometry_standard/G4/raw.npz'
        source.parent.mkdir(parents=True)
        np.savez_compressed(source, vertices=mesh.vertices, faces=mesh.faces)
        save(root / 'outputs/scale_then_axis_v1/observation/scale_only.json', dict(scale_mm_per_model_unit=20.))
        result = self.execute(settings)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        settings.update(phase='inspect', job=str(Path(settings['job']).with_name('inspection_job.json')))
        save(Path(settings['job']), {key: value for key, value in settings.items() if key != 'job'})
        result = self.execute(settings)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(read(root / 'inspection/receipt.json')['hard_pass'])

    def test_preserved_validation_keeps_geometry_and_does_not_accept_stage(self):
        source = self.run / 'attempts/solid_000/workspace/cases/case'
        mesh = trimesh.creation.box(extents=[.3, .2, .1])
        raw = source / 'outputs/solid_repair_final/raw.npz'
        raw.parent.mkdir(parents=True)
        np.savez_compressed(raw, vertices=mesh.vertices, faces=mesh.faces)
        model = source / 'models/A_solid_repaired_final.glb'
        model.parent.mkdir()
        mesh.export(model)
        save(source / 'failure.json', dict(error_type='ModuleNotFoundError', reason="No module named 'manifold3d'"))
        save(source / 'outputs/solid_repair_v2/repair.json', dict(method='test preserved method'))
        files = manifest(source)
        save(self.run / 'state.json', dict(attempts=[dict(id='solid_000', stage='solid', status='rejected', files=files)]))
        root = self.run / 'attempts/solid_001/workspace/cases/case'
        shutil.copytree(source / 'outputs', root / 'outputs')
        before = manifest(source)
        finish_preserved(dict(run_directory=str(self.run), root=str(root),
            preserved_solid_source=dict(attempt_id='solid_000', source_root=str(source), files=files)))
        self.assertEqual(manifest(source), before)
        self.assertEqual(digest(root / 'outputs/solid_repair_final/raw.npz'), digest(raw))
        self.assertEqual(digest(root / 'models/A_solid_repaired_final.glb'), digest(model))
        self.assertEqual(read(root / 'outputs/solid_repair_final/repair.json')['status'], 'final_candidate_pending_geometry_validation')
        self.assertFalse(read(root / 'runtime_preserved_validation.json')['geometry_changed'])
        settings = dict(run_directory=str(self.run), root=str(root), run_spec_sha256=digest(self.run / 'spec.json'),
            stage='solid', operation='reinspect', phase='inspect', stability_original_worker='stage_worker.py',
            attachment_type='synthetic_shape', job=str(root.parents[2] / 'worker_job.json'),
            preserved_solid_source=dict(attempt_id='solid_000', source_root=str(source), files=files),
            **{previous.POLICY: previous.policy_binding(), runtime.POLICY: runtime.policy_binding()})
        save(Path(settings['job']), {key: value for key, value in settings.items() if key != 'job'})
        result = self.execute(settings)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(read(root / 'inspection/receipt.json')['hard_pass'])
        self.assertEqual(read(self.run / 'state.json')['attempts'][0]['status'], 'rejected')
        model.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            finish_preserved(dict(run_directory=str(self.run), root=str(root),
                preserved_solid_source=dict(attempt_id='solid_000', source_root=str(source), files=files)))


class ControllerTests(unittest.TestCase):
    def fixture(self):
        fixture = mm_fixture.ReasoningTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        controller, source, unused = fixture.fixture()
        state = controller.state
        state.spec.update({previous.POLICY: previous.policy_binding(), runtime.POLICY: runtime.policy_binding()})
        save(state.directory / 'spec.json', state.spec)
        state.data['spec_hash'] = object_hash(state.spec)
        state.commit()
        controller.backend.__class__ = type('RuntimeFixtureBackend',
            (runtime.BackendMixin, previous.BackendMixin, controller.backend.__class__), {})
        return fixture, controller, source

    def test_actual_mm_geometry_execution_and_inspection(self):
        fixture, controller, source = self.fixture()
        proposal, unused = mm_fixture.rectangle()
        result = fixture.correct(controller, source, proposal)
        attempt = controller.state.latest('mm')
        self.assertTrue(result['hard_pass'], attempt['receipt'])
        self.assertEqual(attempt['status'], 'awaiting_review')
        root = controller.backend.root(attempt)
        for name in ('worker_job.json', 'inspection_job.json'):
            job = read(root.parents[2] / name)
            self.assertEqual(job[runtime.POLICY], runtime.policy_binding())

    def test_actual_controller_diagnose_not_just_worker_fixture(self):
        fixture, controller, source = self.fixture()
        result = controller.execute('mm', 'diagnose', dict(code='from pathlib import Path\nPath("/work/diagnosis.json").write_text("{\\"measured\\":true}")\n'))
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(result['findings'], dict(measured=True))

    def test_fresh_initialization_probes_before_creating_run(self):
        fixture, controller, unused = self.fixture()
        directory = controller.state.directory
        save(directory / 'release.json', dict(files={}))
        with patch.object(runtime, 'cold_probe', side_effect=RuntimeError('dependency unavailable')), \
                patch.object(previous, 'initialize_stability') as initialize:
            with self.assertRaisesRegex(RuntimeError, 'dependency unavailable'):
                runtime.initialize_runtime(None)
            initialize.assert_not_called()
        with patch.object(runtime, 'cold_probe', return_value=dict(passed=True)), \
                patch.object(previous, 'initialize_stability', return_value=directory):
            runtime.initialize_runtime(None)
        self.assertEqual(read(directory / 'spec.json')[runtime.POLICY], runtime.policy_binding())
        self.assertTrue(read(directory / 'runtime_dependency_probe.json')['passed'])
        self.assertTrue(all(str(HERE / name) in read(directory / 'release.json')['files'] for name in runtime.FILES))

    def test_entry_routes_keep_runtime_controller_and_child_entry(self):
        from ops import stability_runtime_entry_v1 as entry
        import sys
        sys.path.insert(0, str(HERE / 'ops'))
        import stability_batch_fixed_v1 as batch
        import serial_stability_reliability_v1 as serial
        import run_stability_reliability_v1 as single
        import confirmed_stability_reliability_v1 as confirmed
        for mode, module in [('batch', batch), ('serial', serial)]:
            def check():
                self.assertIs(module.Controller, runtime.ResidentController)
                self.assertIs(module.initialize_stability, runtime.initialize_runtime)
                self.assertTrue(set(runtime.FILES).issubset(module.FILES))
                self.assertEqual(module.__file__, entry.__file__)
                return 'bound'
            with patch.object(module, 'main', check):
                self.assertEqual(entry.main([mode, 'case']), 'bound')
        with patch.object(single, 'main', side_effect=lambda args: self.assertIs(single.initialize_stability, runtime.initialize_runtime)):
            entry.main(['single', 'initialize'])
        with patch.object(confirmed, 'main', side_effect=lambda: self.assertIs(confirmed.initialize_stability, runtime.initialize_runtime)):
            entry.main(['confirmed', '--help'])


class AssemblyTests(WorkflowFixture):
    def setUp(self):
        def initialize(initializer):
            from knowledge.store import initialize as initialize_legacy
            from method_memory_migration_v1 import migrate
            directory = initializer()
            initialize_legacy(directory / 'memory')
            migrate(directory / 'memory', directory / 'method_snapshot')
            shutil.rmtree(directory / 'memory')
            shutil.move(directory / 'method_snapshot', directory / 'memory')
            return runtime.initialize_runtime(lambda: directory)
        with patch.object(acceptance_fixture.policy, 'initialize_authored', initialize):
            acceptance_fixture.IntegrationTests.setUp(self)
        self.controller = runtime.Controller(self.directory)
        self.state, self.backend = self.controller.state, self.controller.backend

    register = acceptance_fixture.IntegrationTests.register
    acceptance_review = acceptance_fixture.IntegrationTests.acceptance_review

    def test_actual_assembly_worker_acceptance_and_global_review(self):
        self.seed()
        self.register()
        self.assertTrue(self.assembly()['hard_pass'])
        attempt = self.state.latest('assembly')
        job = read(self.directory / 'attempts' / attempt['id'] / 'worker_job.json')
        self.assertEqual(job[runtime.POLICY], runtime.policy_binding())
        self.assertEqual(job['stability_original_worker'], 'reliability_worker_v1.py')
        self.assertEqual(attempt['status'], 'awaiting_review')
        self.assertNotEqual(self.state.data['status'], 'complete')
        self.assertEqual(self.review_assembly()['status'], 'accepted')
        self.controller.execute('global', 'approve_handoff', dict(accepted=True, reason='Synthetic contact and alignment verified.',
            version_choice='prefer_current', acceptance_review=self.acceptance_review()))
        self.assertEqual(self.state.data['status'], 'complete')

    def test_actual_controller_reinspects_preserved_solid_without_regeneration(self):
        self.seed()
        self.state.data['current']['candidates'] = None
        source = self.state.latest('solid')
        source['status'] = 'rejected'
        source['dependencies'] = {stage: self.state.data['current'][stage] for stage in STAGES[:STAGES.index('solid')]}
        root = self.backend.root(source)
        model = root / 'models/A_solid_repaired_final.glb'
        model.parent.mkdir()
        self.moving.export(model)
        save(root / 'failure.json', dict(error_type='ModuleNotFoundError', reason="No module named 'manifold3d'"))
        save(root / 'worker_result.json', dict(completed=False, error_type='ModuleNotFoundError'))
        save(root / 'outputs/solid_repair_v2/repair.json', dict(method='preserved fixture', fixed_scale_mm_per_model_unit=1.))
        source.update(files=manifest(root), artifact_hash=object_hash(manifest(root)), receipt=dict(hard_pass=False, checks=dict(worker_completed=False)))
        self.state.data['pending'] = None
        self.state.commit()
        before = manifest(root)
        self.assertTrue(self.backend.reinspection_option('solid')['available'])
        result = self.controller.execute('trellis', 'execute_stage', dict(stage='solid', operation='reinspect', plan=dict(
            cause='Interrupted Boolean check after exported geometry was preserved.', change='Complete the missed checks without geometry edits.',
            expected_check='Fresh independent solid inspection and specialist review.', evidence_ids=[source['id']])))
        self.assertTrue(result['hard_pass'], self.state.latest('solid')['receipt'])
        self.assertEqual(self.state.latest('solid')['status'], 'awaiting_review')
        self.assertEqual(source['status'], 'rejected')
        self.assertEqual(manifest(root), before)
        self.assertNotEqual(self.state.data['status'], 'complete')

    def test_completed_solid_keeps_original_reinspection_path(self):
        self.seed()
        self.state.data['current']['candidates'] = None
        source = self.state.latest('solid')
        source['status'] = 'rejected'
        source['dependencies'] = {stage: self.state.data['current'][stage] for stage in STAGES[:STAGES.index('solid')]}
        root = self.backend.root(source)
        save(root / 'worker_result.json', dict(completed=True))
        save(root / 'failure.json', dict(error_type='ModuleNotFoundError', reason='Synthetic inspector dependency failure'))
        save(root / 'outputs/solid_repair_final/repair.json', dict(method='completed fixture'))
        source.update(files=manifest(root), artifact_hash=object_hash(manifest(root)), receipt=dict(hard_pass=False))
        self.state.data['pending'] = None
        self.state.commit()
        before = manifest(root)
        self.assertIsNone(runtime.preserved_solid(self.backend))
        self.assertTrue(self.backend.reinspection_option('solid')['available'])
        result = self.controller.execute('trellis', 'execute_stage', dict(stage='solid', operation='reinspect', plan=dict(
            cause='Completed output needs independent inspection after an infrastructure error.',
            change='Use the existing completed-output reinspection without editing geometry.',
            expected_check='Independent solid inspection and fresh specialist review.', evidence_ids=[source['id']])))
        self.assertTrue(result['hard_pass'], self.state.latest('solid')['receipt'])
        current = self.state.latest('solid')
        job = read(self.directory / 'attempts' / current['id'] / 'worker_job.json')
        self.assertNotIn('preserved_solid_source', job)
        self.assertEqual(current['status'], 'awaiting_review')
        self.assertEqual(source['status'], 'rejected')
        self.assertEqual(manifest(root), before)
        self.assertNotEqual(self.state.data['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
