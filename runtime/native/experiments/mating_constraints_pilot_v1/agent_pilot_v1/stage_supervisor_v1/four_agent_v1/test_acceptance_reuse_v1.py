from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from common import HERE, digest, object_hash, read, save
import acceptance_reuse_compute_v1 as reuse
with patch.object(sys, 'path', list(sys.path)):
    import acceptance_reuse_v1 as policy
    import test_assembly_compute_v1 as assembly_fixtures
    from test_autonomous import pose
    from test_authored_acceptance_v1 import BOX_CODE, definition
    import test_authored_acceptance_v1 as acceptance_fixtures
    import test_stage_workflow_v1 as workflow_fixtures


class CacheTests(unittest.TestCase):
    def setUp(self):
        assembly_fixtures.AssemblyTests.setUp(self)
        self.settings = dict(reuse_runtime={'release': 'fixture'}, reuse_attempt=str(self.root / 'attempt'),
            reuse_cache=str(self.root / 'cache'))

    def assemble(self, poses=None, original=None):
        with reuse.compute.assembly_scope({}):
            return reuse.assemble(self.root, poses or [pose()], self.settings,
                original=original or reuse.compute.assemble)

    def test_exact_hit_matches_results_without_numeric_recalculation(self):
        cold = self.assemble()
        checksum = digest(self.root / 'outputs/stage_assembly/assembly.glb')
        with patch.object(reuse.compute.autonomous.Evaluator, 'evaluate', side_effect=AssertionError('recomputed')):
            warm = self.assemble()
        self.assertEqual(cold, warm)
        self.assertEqual(checksum, digest(self.root / 'outputs/stage_assembly/assembly.glb'))
        report = read(self.root / 'attempt/assembly_reuse.json')
        self.assertTrue(report['cache_hit'])
        self.assertTrue(report['fresh_acceptance_required'])
        self.assertFalse(report['new_geometric_evidence'])

    def test_new_workspace_rebinds_only_display_path(self):
        expected = self.assemble()
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            target = Path(directory)
            shutil.copytree(self.root / 'inputs', target / 'inputs')
            shutil.copytree(self.root / 'outputs', target / 'outputs')
            with reuse.compute.assembly_scope({}):
                actual = reuse.assemble(target, [pose()], self.settings,
                    original=lambda *args: self.fail('cache missed'))
            expected['candidates'][0]['assembly'] = str(target / 'outputs/stage_assembly/assembly.glb')
            self.assertEqual(actual, expected)

    def test_changed_inputs_runtime_and_pose_miss(self):
        self.assemble()
        original = reuse.binding(self.root, [pose()], self.settings['reuse_runtime'])
        for name in original['inputs']['files']:
            with self.subTest(name=name):
                path = self.root / name
                contents = path.read_bytes()
                try:
                    path.write_bytes(contents + b' ')
                    if name.endswith('candidates.json'):
                        updated = read(path)
                        updated['cache_fixture'] = True
                        save(path, updated)
                    current = reuse.binding(self.root, [pose()], self.settings['reuse_runtime'])
                    self.assertNotEqual(object_hash(current), object_hash(original))
                finally:
                    path.write_bytes(contents)
        self.assertNotEqual(reuse.binding(self.root, [pose([1., 0., 0.])], self.settings['reuse_runtime']), original)
        self.assertNotEqual(reuse.binding(self.root, [pose()], {'release': 'new'}), original)
        with patch.object(reuse.compute, 'policy_binding', return_value={'new': True}):
            self.assertNotEqual(reuse.binding(self.root, [pose()], self.settings['reuse_runtime']), original)
        save(self.root / 'inputs/extra.json', {'changed': True})
        self.assertNotEqual(reuse.binding(self.root, [pose()], self.settings['reuse_runtime']), original)

    def test_pose_change_recomputes_and_numerical_failure_is_not_cached(self):
        self.assemble()
        with patch.object(reuse.compute, 'assemble', wraps=reuse.compute.assemble) as compute:
            result = self.assemble([pose([.2, 0., 0.])], original=compute)
        self.assertFalse(result['passed'])
        compute.assert_called_once()
        self.assertFalse(read(self.root / 'attempt/assembly_reuse.json')['cache_hit'])
        self.assertEqual(len(list((self.root / 'cache').iterdir())), 1)

    def test_corrupt_missing_or_symlinked_entry_never_passes_as_hit(self):
        for corruption in ('results', 'glb', 'missing', 'symlink'):
            with self.subTest(corruption=corruption):
                shutil.rmtree(self.root / 'cache', ignore_errors=True)
                self.assemble()
                entry = next((self.root / 'cache').iterdir())
                if corruption == 'results':
                    save(entry / 'results.json', {'passed': True})
                elif corruption == 'glb':
                    (entry / 'assembly.glb').write_bytes(b'corrupt')
                elif corruption == 'missing':
                    (entry / 'search_checkpoint.json').unlink()
                else:
                    path = entry / 'search_checkpoint.json'
                    path.unlink()
                    path.symlink_to(self.root / 'outputs/stage_assembly/search_checkpoint.json')
                with patch.object(reuse.compute, 'assemble', wraps=reuse.compute.assemble) as compute:
                    result = self.assemble(original=compute)
                self.assertTrue(result['passed'])
                compute.assert_called_once()
                self.assertFalse(read(self.root / 'attempt/assembly_reuse.json')['cache_hit'])

    def test_failed_or_interrupted_compute_is_not_published(self):
        with self.assertRaises(RuntimeError):
            self.assemble(original=lambda *args: (_ for _ in ()).throw(RuntimeError('interrupted')))
        self.assertFalse((self.root / 'cache').exists())

    def test_cache_write_failure_does_not_reject_valid_geometry(self):
        with patch.object(reuse, 'publish', side_effect=OSError('cache disk quota')):
            self.assertTrue(self.assemble()['passed'])
        report = read(self.root / 'attempt/assembly_reuse.json')
        self.assertFalse(report['cache_published'])
        self.assertIn('cache disk quota', report['cache_write_error'])

    def test_revised_acceptance_is_always_preflighted_even_on_cache_hit(self):
        self.assemble()
        for code in ('first code', 'new code'):
            self.settings['acceptance_preflight'] = dict(definition=definition(), code=code)
            with patch.object(reuse, 'preflight') as preflight:
                self.assemble(original=lambda *args: self.fail('recomputed'))
                self.assertEqual(preflight.call_args.args[3], code)
        with patch.object(reuse, 'preflight', side_effect=ValueError('bad path')):
            with self.assertRaisesRegex(ValueError, 'bad path'):
                self.assemble(original=lambda *args: self.fail('expensive compute before preflight'))

    def test_cache_has_no_authored_report_and_scratch_is_in_pruned_tree(self):
        self.assemble()
        entry = next((self.root / 'cache').iterdir())
        self.assertEqual(set(path.name for path in entry.iterdir()), set(reuse.ARTIFACTS) | {'entry.json'})
        from artifact_retention_v1 import PRUNE
        self.assertIn('attempts', PRUNE)
        self.assertTrue(policy.policy_binding()['storage'].startswith('attempts/'))


class PreflightTests(unittest.TestCase):
    def setUp(self):
        assembly_fixtures.AssemblyTests.setUp(self)

    def test_real_sandbox_checks_two_frames_without_requiring_fit(self):
        reuse.preflight(self.root, [pose([-20., 0., 0.])], definition(), BOX_CODE, self.root / 'preflight')
        report = read(self.root / 'preflight/report.json')
        self.assertTrue(report['passed'])
        self.assertFalse(report['geometry_acceptance'])
        self.assertFalse(report['measurements'][0]['preflight']['center_distance']['passed'])
        self.assertEqual([path.name for path in (self.root / 'preflight').iterdir()], ['report.json'])

    def test_relative_mesh_path_error_fails_before_geometry_compute(self):
        broken = BOX_CODE.replace("'/input/' + case[", 'case[')
        self.assertNotEqual(broken, BOX_CODE)
        with self.assertRaises(ValueError):
            reuse.preflight(self.root, [pose()], definition(), broken, self.root / 'preflight')
        self.assertFalse(read(self.root / 'preflight/report.json')['passed'])
        self.assertEqual([path.name for path in (self.root / 'preflight').iterdir()], ['report.json'])

    def test_frame_dependent_measurement_fails(self):
        def runner(code, inputs, directory):
            request = read(inputs / 'request.json')
            case = request['cases'][0]
            with np.load(inputs / case['A']) as arrays:
                value = float(arrays['vertices'][:, 0].mean())
            return dict(measurements=[dict(case_id=case['id'], values=dict(center_distance=dict(
                value=value, A_faces=[0], B_faces=[0])))])
        with self.assertRaisesRegex(ValueError, 'frame invariant'):
            reuse.preflight(self.root, [pose()], definition(), BOX_CODE, self.root / 'preflight', runner=runner)

    def test_multiple_candidates_do_not_get_vetoed_by_unselected_pose(self):
        with patch.object(reuse.executor, 'measure_batch', side_effect=AssertionError('unselected pose measured')):
            reuse.preflight(self.root, [pose([-20., 0., 0.]), pose()], definition(), BOX_CODE, self.root / 'preflight')
        report = read(self.root / 'preflight/report.json')
        self.assertEqual(report['execution_count'], 0)
        self.assertEqual(report['scope'], 'syntax_only_multiple_poses')


class EntryTests(unittest.TestCase):
    def test_freeze_new_run_only(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root = Path(directory)
            save(root / 'spec.json', {'existing': 'unchanged'})
            save(root / 'state.json', {'transactions': []})
            save(root / 'release.json', {'files': {}})
            with patch.object(policy, 'initialize_delivery', return_value=root):
                policy.initialize_reuse(None)
                with self.assertRaisesRegex(ValueError, 'New runs only'):
                    policy.initialize_reuse(None)
            spec = read(root / 'spec.json')
            self.assertEqual(spec[reuse.POLICY], policy.policy_binding())
            self.assertEqual(spec['existing'], 'unchanged')
            self.assertEqual(read(root / 'state.json')['spec_hash'], object_hash(spec))
            for filename, checksum in read(root / 'release.json')['files'].items():
                self.assertEqual(digest(filename), checksum)

    def test_active_run_is_not_upgraded(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root = Path(directory)
            save(root / 'spec.json', {})
            save(root / 'state.json', {'transactions': [{'id': 1}]})
            with patch.object(policy, 'initialize_delivery', return_value=root):
                with self.assertRaisesRegex(ValueError, 'New runs only'):
                    policy.initialize_reuse(None)

    def test_confirmed_entry_and_backend_keep_existing_acceptance_and_delivery(self):
        from ops.confirmed_acceptance_reuse_v1 import LiveController
        from key_delivery_v1 import Controller as Delivery
        from authored_acceptance_v1 import Backend as Authored
        self.assertTrue(issubclass(LiveController, policy.Controller))
        self.assertTrue(issubclass(LiveController, Delivery))
        self.assertTrue(issubclass(policy.Backend, Authored))
        self.assertIs(policy.Backend.execute, Authored.execute)

    def test_nonassembly_and_reinspection_use_existing_backend(self):
        backend = policy.Backend(SimpleNamespace(directory=HERE, spec={'attachment_type': 'fixture_generic'}))
        for stage, operation in [('mm', 'default'), ('assembly', 'reinspect'), ('assembly', 'retry_export')]:
            with patch.object(policy.AuthoredBackend, 'run_worker', return_value=17) as parent:
                self.assertEqual(backend.run_worker(HERE, dict(stage=stage, operation=operation)), 17)
                parent.assert_called_once()

    def test_confirmed_entry_temporarily_installs_new_initializer(self):
        from ops import confirmed_acceptance_reuse_v1 as entry
        previous = entry.original.LiveController, entry.original.initialize_delivery, entry.original.POLICY
        def main():
            self.assertIs(entry.original.initialize_delivery, policy.initialize_reuse)
            self.assertIs(entry.original.LiveController, entry.LiveController)
            self.assertEqual(entry.original.POLICY, reuse.POLICY)
            return 'fixture'
        with patch.object(entry.original, 'main', side_effect=main):
            self.assertEqual(entry.main(), 'fixture')
        self.assertEqual((entry.original.LiveController, entry.original.initialize_delivery, entry.original.POLICY), previous)


class WorkerTests(workflow_fixtures.WorkflowFixture):
    def setUp(self):
        with patch.object(acceptance_fixtures.policy, 'initialize_authored', policy.initialize_reuse):
            acceptance_fixtures.IntegrationTests.setUp(self)
        self.controller = policy.Controller(self.directory)
        self.state, self.backend = self.controller.state, self.controller.backend

    register = acceptance_fixtures.IntegrationTests.register
    acceptance_review = acceptance_fixtures.IntegrationTests.acceptance_review

    def test_complete_cpu_pipeline_requires_fresh_acceptance_and_global_review(self):
        acceptance_fixtures.IntegrationTests.test_full_cpu_pipeline_keeps_original_A_and_requires_global_coverage(self)
        attempt = self.state.latest('assembly')
        self.assertFalse(attempt['receipt']['base_geometry_reuse']['cache_hit'])
        self.assertTrue(read(self.directory / 'attempts' / attempt['id'] / 'acceptance_preflight/report.json')['passed'])

    def test_revised_program_reuses_base_checks_but_runs_full_acceptance(self):
        self.seed()
        self.register()
        self.assertTrue(self.assembly()['hard_pass'])
        first = self.state.latest('assembly')
        first_root = self.backend.root(first)
        checksum = digest(first_root / 'outputs/stage_assembly/assembly.glb')
        self.review_assembly(accepted=False)
        self.register(code=BOX_CODE + '\n', reason='Re-register unchanged measurements to verify exact geometry reuse.')
        self.assertTrue(self.assembly()['hard_pass'])
        second = self.state.latest('assembly')
        self.assertTrue(second['receipt']['base_geometry_reuse']['cache_hit'])
        self.assertNotEqual(second['acceptance_method_id'], first['acceptance_method_id'])
        second_root = self.backend.root(second)
        self.assertEqual(digest(second_root / 'outputs/stage_assembly/assembly.glb'), checksum)
        report = read(second_root / acceptance_fixtures.policy.REPORT)
        self.assertTrue(report['executed'])
        self.assertTrue(report['passed'])
        self.assertEqual(report['execution_count'], 2)
        self.assertTrue(all(report['targeted_controls'].values()))
        self.assertEqual(self.state.data['status'], 'active')

    def test_bad_path_rejected_without_base_geometry_cache_or_search(self):
        self.seed()
        self.register(code=BOX_CODE.replace("'/input/' + case[", 'case['))
        result = self.assembly()
        self.assertFalse(result['hard_pass'])
        attempt = self.state.latest('assembly')
        root = self.backend.root(attempt)
        self.assertFalse((root / 'outputs/stage_assembly/search_checkpoint.json').exists())
        self.assertFalse((self.directory / 'attempts/.assembly_base_cache').exists())
        report = read(self.directory / 'attempts' / attempt['id'] / 'acceptance_preflight/report.json')
        self.assertFalse(report['passed'])
        self.assertIn('FileNotFoundError', report['reason'])

    def test_unchanged_collision_failure_cannot_be_overridden(self):
        acceptance_fixtures.IntegrationTests.test_old_collision_failure_cannot_be_overridden(self)


if __name__ == '__main__':
    unittest.main()
