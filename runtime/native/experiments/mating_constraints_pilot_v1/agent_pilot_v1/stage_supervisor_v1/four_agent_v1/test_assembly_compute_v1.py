import copy
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from common import HERE, digest, manifest, object_hash, read, save
import assembly_compute_v1 as compute
with patch.object(sys, 'path', list(sys.path)):
    import assembly_efficiency_v1 as policy
from assembly_diagnostics_v1 import bundle
with patch.object(sys, 'path', list(sys.path)):
    from test_autonomous import relation, pose, source_mesh
with patch.object(sys, 'path', list(sys.path)):
    import test_stage_workflow_v1 as fixtures
from joint_interfaces import candidates


class QueryTests(unittest.TestCase):
    def test_batched_queries_match_points_distances_and_tie_faces(self):
        generator = np.random.default_rng(42)
        meshes = [trimesh.creation.box(), trimesh.creation.icosphere(subdivisions=2)]
        for mesh in meshes:
            points = np.vstack((generator.normal(size=(127, 3)), mesh.vertices, mesh.triangles.mean(axis=1)))
            original = compute.OriginalQuery(mesh).closest(points)
            with patch.object(compute, 'MAX_PAIRS', 100):
                actual = compute.BatchedQuery(mesh).closest(points)
            for expected, result in zip(original, actual):
                np.testing.assert_array_equal(expected, result)

    def test_scope_reuses_only_identical_preparation_and_restores_on_error(self):
        import autonomous
        import regions
        mesh = trimesh.creation.box()
        original = regions.solid
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            with compute.assembly_scope({'source': 'fixture'}) as cache:
                regions.solid(mesh)
                regions.solid(mesh.copy())
                autonomous.SurfaceQuery(mesh).closest([[0., 0., 0.]])
                autonomous.SurfaceQuery(mesh.copy()).closest([[0., 0., 0.]])
                self.assertEqual(cache.stats['solid_hits'], 1)
                self.assertEqual(cache.stats['query_hits'], 1)
                with self.assertRaisesRegex(RuntimeError, 'Nested'):
                    with compute.assembly_scope({}):
                        pass
                moved = mesh.copy()
                moved.vertices += .001
                regions.solid(moved)
                self.assertEqual(cache.stats['solid_builds'], 2)
                raise RuntimeError('fixture')
        self.assertIs(regions.solid, original)
        self.assertIs(autonomous.SurfaceQuery, compute.OriginalQuery)
        self.assertFalse(cache.active)
        self.assertFalse(cache.caches['solid'])

    def test_query_pruning_retains_results_across_scale_and_slender_triangles(self):
        generator = np.random.default_rng(7)
        original = trimesh.creation.icosphere(subdivisions=1)
        original.vertices[:, 0] *= 1000.
        for factor in (1e-8, 1., 1e8):
            mesh = original.copy()
            mesh.vertices = mesh.vertices * factor + [factor * 1e3, 0., 0.]
            points = np.vstack((mesh.vertices, mesh.triangles.mean(axis=1),
                generator.normal(size=(70, 3)) * factor))
            expected = compute.OriginalQuery(mesh).closest(points)
            actual = compute.BatchedQuery(mesh).closest(points)
            for before, after in zip(expected, actual):
                np.testing.assert_array_equal(before, after)


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'inputs').mkdir()
        self.moving = trimesh.creation.box(extents=[2., 2., 2.])
        self.fixed = self.moving.copy()
        self.fixed.apply_translation([2., 0., 0.])
        source_mesh(self.root, self.moving)
        self.fixed.export(self.root / 'inputs/B_full.ply')
        candidates(self.root, 'fixture_generic', relation(self.moving, self.fixed))

    def test_full_output_equivalent_for_success_overlap_and_separation(self):
        for poses in ([pose()], [pose([.2, 0., 0.])], [pose([-20., 0., 0.])],
                [pose([.2, 0., 0.]), pose(), pose([-20., 0., 0.])]):
            expected = compute.OriginalAssemble(self.root, poses)
            with compute.assembly_scope({}) as cache:
                actual = compute.assemble(self.root, poses)
            self.assertEqual(expected, actual)
            self.assertGreater(cache.stats['solid_hits'], 0)
            self.assertGreater(cache.stats['query_hits'], 0)

    def test_export_io_checkpoint_can_resume_with_fresh_final_checks(self):
        expected = compute.OriginalAssemble(self.root, [pose()])
        with compute.assembly_scope({}):
            with patch.object(trimesh.Scene, 'export', side_effect=OSError('temporary I/O failure')):
                with self.assertRaises(OSError):
                    compute.assemble(self.root, [pose()])
            failure = read(self.root / 'outputs/stage_assembly/export_failure.json')
            self.assertTrue(failure['retryable_io_failure'])
            with patch.object(compute.autonomous.Evaluator, 'evaluate', autospec=True,
                    side_effect=compute.autonomous.Evaluator.evaluate) as evaluated:
                actual = compute.assemble(self.root, [pose()], resume=True)
                self.assertEqual(evaluated.call_count, 4)
        self.assertEqual(expected, actual)

    def test_numerical_or_changed_input_is_not_export_retry(self):
        with compute.assembly_scope({}):
            compute.assemble(self.root, [pose([.2, 0., 0.])])
            with self.assertRaisesRegex(ValueError, 'Numerically'):
                compute.assemble(self.root, [pose([.2, 0., 0.])], resume=True)
            compute.assemble(self.root, [pose()])
            with self.assertRaisesRegex(ValueError, 'changed'):
                compute.assemble(self.root, [pose([-2., 0., 0.])], resume=True)
            source_mesh(self.root, self.moving.copy().apply_scale(1.01))
            with self.assertRaisesRegex(ValueError, 'changed'):
                compute.assemble(self.root, [pose()], resume=True)

    def test_float32_failure_is_not_retryable_io(self):
        with compute.assembly_scope({}):
            with patch.object(trimesh.Scene, 'export', side_effect=ValueError('degenerate mesh')):
                with self.assertRaises(ValueError):
                    compute.assemble(self.root, [pose()])
        self.assertFalse(read(self.root / 'outputs/stage_assembly/export_failure.json')['retryable_io_failure'])

    def test_bundle_is_read_only_and_does_not_call_fit_acceptance(self):
        before = manifest(self.root)
        with compute.assembly_scope({}):
            result = bundle(self.root, ['mesh_health', 'export_precision', 'interfaces'])
        self.assertEqual(manifest(self.root), before)
        self.assertFalse(result['acceptance'])
        self.assertEqual(result['mesh_health']['A']['zero_area_faces'], 0)
        self.assertEqual(result['export_precision']['float32_zero_area_faces'], 0)
        self.assertEqual(len(result['interfaces']['candidates']), 1)
        with self.assertRaises(ValueError):
            bundle(self.root, ['geometry_override'])

    def test_new_search_failure_cannot_inherit_an_old_export_checkpoint(self):
        with compute.assembly_scope({}):
            with patch.object(trimesh.Scene, 'export', side_effect=OSError('fixture I/O')):
                with self.assertRaises(OSError):
                    compute.assemble(self.root, [pose()])
            with self.assertRaises(ValueError):
                compute.assemble(self.root, [dict(pose(), passed=True)])
        self.assertFalse((self.root / 'outputs/stage_assembly/search_checkpoint.json').exists())
        self.assertFalse((self.root / 'outputs/stage_assembly/export_failure.json').exists())

    def test_scale_and_policy_changes_invalidate_checkpoint(self):
        with compute.assembly_scope({}):
            compute.assemble(self.root, [pose()])
            with patch.object(compute, 'policy_binding', return_value={'changed': True}):
                with self.assertRaisesRegex(ValueError, 'changed'):
                    compute.assemble(self.root, [pose()], resume=True)
            save(self.root / 'outputs/scale_then_axis_v1/observation/scale_only.json', dict(scale_mm_per_model_unit=2.))
            with self.assertRaisesRegex(ValueError, 'changed'):
                compute.assemble(self.root, [pose()], resume=True)


class IntegrationTests(fixtures.WorkflowFixture):
    def setUp(self):
        replacement = SimpleNamespace(initialize_workflow=policy.initialize_efficient_assembly, Controller=policy.Controller)
        with patch.object(fixtures, 'workflow', replacement):
            super().setUp()

    def test_new_binding_preserves_qualitative_review_and_old_sources(self):
        self.assertFalse(self.state.spec['structure_protection_v1'])
        self.assertEqual(self.state.spec[policy.POLICY], policy.policy_binding())
        for filename, checksum in read(self.directory / 'release.json')['files'].items():
            self.assertEqual(digest(filename), checksum)
        with self.assertRaises(ValueError):
            policy.initialize_efficient_assembly(lambda: self.directory)

    def test_original_path_full_worker_and_reviews(self):
        self.seed()
        self.assertTrue(self.assembly()['hard_pass'])
        self.assertIsNone(self.state.latest('repair'))
        self.assertEqual(self.review_assembly()['status'], 'accepted')
        self.assertEqual(self.state.role(), 'global')
        self.assertNotEqual(self.state.data['status'], 'complete')
        self.controller.execute('global', 'approve_handoff', dict(accepted=True, reason='Measured current result verified.',
            version_choice='prefer_current'))
        self.assertEqual(self.state.data['status'], 'complete')

    def test_bundle_permissions_cache_and_no_extra_stage(self):
        for role in ('mm', 'trellis', 'global', 'assembly'):
            with self.assertRaises(PermissionError):
                self.controller.execute(role, 'diagnose', dict(bundle='assembly_health_v1'))
        self.seed()
        first = self.controller.execute('assembly', 'diagnose', dict(bundle='assembly_health_v1'))
        self.assertEqual(first['status'], 'completed')
        again = self.controller.execute('assembly', 'diagnose', dict(bundle='assembly_health_v1'))
        self.assertTrue(again['cached'])
        self.assertFalse(again['new_evidence'])
        self.assertEqual(len(self.state.data['diagnostics']), 1)
        self.assertEqual(self.state.next_stage(), 'assembly')
        self.state.data['consultation'] = dict(role='assembly', stage='assembly')
        with self.assertRaises(PermissionError):
            self.controller.execute('assembly', 'diagnose', dict(bundle='assembly_health_v1'))

    def test_retry_without_bound_failure_is_rejected(self):
        self.seed()
        with self.assertRaises(ValueError):
            self.backend.execute('assembly', 'assembly', operation='retry_export')
        self.assertIsNone(self.state.latest('assembly'))

    def failed_export(self):
        self.seed()
        attempt = self.state.begin('assembly', 'assembly', 'novel')
        root = self.backend.prepare(attempt)
        with compute.assembly_scope({}):
            with patch.object(trimesh.Scene, 'export', side_effect=OSError('fixture I/O')):
                with self.assertRaises(OSError):
                    compute.assemble(root, [pose()])
        self.state.produced(attempt, dict(hard_pass=False, checks=dict(worker_completed=False),
            media=[], evidence=dict(error_type='OSError')), manifest(root))
        self.controller.execute('assembly', 'review_stage', dict(stage='assembly', token=attempt['artifact_hash'],
            verdicts=dict(target_fit=False), reason='Final export failed with a recorded I/O error.', symptoms=['export']))
        return attempt

    def retry_plan(self, previous):
        return dict(cause='The search completed but export encountered an I/O error.',
            change='Retry only finalization with unchanged geometry and measured poses.',
            expected_check='Fresh separated controls, exported fit and independent inspection.', evidence_ids=[previous['id']])

    def test_bound_export_retry_runs_without_new_solver_and_needs_review(self):
        previous = self.failed_export()
        self.assertTrue(self.backend.export_retry_option()['available'])
        result = self.controller.execute('assembly', 'execute_stage', dict(stage='assembly', operation='retry_export',
            plan=self.retry_plan(previous)))
        self.assertTrue(result['hard_pass'])
        self.assertEqual(result['status'], 'awaiting_review')
        current = self.state.latest('assembly')
        self.assertEqual(current['export_retry_of'], previous['id'])
        self.assertFalse((self.directory / 'attempts' / current['id'] / 'sandbox').exists())
        self.assertEqual(self.review_assembly()['status'], 'accepted')
        self.assertEqual(self.state.role(), 'global')
        self.assertEqual(self.state.data['status'], 'active')
        self.assertEqual(previous['status'], 'rejected')

    def test_retry_rejects_tampered_checkpoint_and_code_override(self):
        previous = self.failed_export()
        with self.assertRaises(PermissionError):
            self.backend.execute('assembly', 'assembly', 'retry_export', code='changed()', plan=self.retry_plan(previous))
        path = self.backend.root(previous) / 'outputs/stage_assembly/search_checkpoint.json'
        value = read(path)
        value['records'][0]['static_pass'] = False
        save(path, value)
        with self.assertRaises((ValueError, RuntimeError)):
            self.backend.export_retry_option()

    def test_retry_rejects_stale_dependencies_and_numerical_failures(self):
        previous = self.failed_export()
        original = self.state.data['current']['candidates']
        self.state.data['current']['candidates'] = 'changed'
        self.assertFalse(self.backend.export_retry_option()['available'])
        self.state.data['current']['candidates'] = original
        previous['receipt']['checks']['worker_completed'] = True
        self.assertFalse(self.backend.export_retry_option()['available'])

    def test_retry_is_bounded_to_one_attempt_per_search(self):
        previous = self.failed_export()

        def io_failure(root, settings, name='worker'):
            save(root / 'failure.json', dict(error_type='OSError', reason='fixture repeated I/O'))
            return 1

        with patch.object(self.backend, 'run_worker', side_effect=io_failure):
            result = self.backend.execute('assembly', 'assembly', 'retry_export', plan=self.retry_plan(previous))
        self.assertFalse(result['hard_pass'])
        current = self.state.latest('assembly')
        self.controller.execute('assembly', 'review_stage', dict(stage='assembly', token=current['artifact_hash'],
            verdicts=dict(target_fit=False), reason='The bounded retry also failed.', symptoms=['export']))
        self.assertFalse(self.backend.export_retry_option()['available'])

    def test_changed_bundle_evidence_invalidates_cache_and_pending_blocks_it(self):
        self.seed()
        first = self.controller.execute('assembly', 'diagnose', dict(bundle='assembly_health_v1', checks=['mesh_health']))
        self.state.data['repair_requested'] = True
        second = self.controller.execute('assembly', 'diagnose', dict(bundle='assembly_health_v1', checks=['mesh_health']))
        self.assertNotEqual(first['id'], second['id'])
        self.assertTrue(second['cached'])
        self.assertFalse(second['new_evidence'])
        self.state.data['pending'] = dict(kind='escalation')
        with self.assertRaises(PermissionError):
            self.controller.execute('assembly', 'diagnose', dict(bundle='assembly_health_v1'))

    def test_standard_diagnostic_rejects_modified_cached_evidence(self):
        self.seed()
        result = self.controller.execute('assembly', 'diagnose', dict(bundle='assembly_health_v1', checks=['mesh_health']))
        save(Path(result['root']) / 'diagnosis.json', dict(acceptance=True))
        with self.assertRaises((RuntimeError, ValueError)):
            self.controller.execute('assembly', 'diagnose', dict(bundle='assembly_health_v1', checks=['mesh_health']))

    def test_builtin_assembly_keeps_its_original_worker(self):
        self.seed()
        root = self.backend.root(self.state.latest('candidates'))
        self.state.spec['attachment_type'] = 'spherical_socket_ball'
        with patch('autonomous.uses_generic', return_value=False):
            with patch.object(policy.WorkflowBackend, 'run_worker', return_value=17) as original:
                self.assertEqual(self.backend.run_worker(root, dict(stage='assembly', operation='default')), 17)
                original.assert_called_once()

    def test_paused_run_cannot_start_a_standard_diagnostic(self):
        self.seed()
        self.state.data['status'] = 'paused_resource_budget'
        with self.assertRaises(PermissionError):
            self.controller.execute('assembly', 'diagnose', dict(bundle='assembly_health_v1'))
        self.assertEqual(self.state.data['diagnostics'], [])


if __name__ == '__main__':
    unittest.main()
