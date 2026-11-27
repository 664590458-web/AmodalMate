import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

with patch.object(sys, 'path', list(sys.path)):
    import preparation_backend_v1 as backend
    import adapters
    import autonomous
    from common import HERE, ROLES, object_hash, save
    import geometry_preparation_v1 as preparation
    import inspection_worker_v1 as worker
    import regions
    import repair_comparison
    import structure_guard
    from state import State
    import test_autonomous as fixtures


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.mesh = trimesh.creation.box(extents=[2., 3., 4.])
        self.context = dict(stage='repair', scale=1., region='one', validator='original')

    def test_identical_arrays_reuse_but_one_float_or_face_change_misses(self):
        with preparation.inspection_scope(self.context) as cache:
            first = regions.solid(self.mesh)
            self.assertIs(regions.solid(self.mesh.copy()), first)
            changed = self.mesh.copy()
            changed.vertices[0, 0] = np.nextafter(changed.vertices[0, 0], 0.)
            self.assertIsNot(regions.solid(changed), first)
            reordered = self.mesh.copy()
            reordered.faces = np.roll(reordered.faces, 1, axis=0)
            self.assertIsNot(regions.solid(reordered), first)
            self.assertEqual(cache.stats['solid_hits'], 1)
            self.assertEqual(cache.stats['solid_builds'], 3)

    def test_context_change_invalidates_existing_preparation(self):
        with preparation.inspection_scope(self.context) as cache:
            previous = regions.solid(self.mesh)
            for field in ('scale', 'region', 'validator'):
                self.context[field] = 'changed'
                current = regions.solid(self.mesh)
                self.assertIsNot(current, previous)
                previous = current
            self.assertEqual(cache.stats['context_invalidations'], 3)

    def test_queries_are_lazy_exact_and_rebuild_after_mutation(self):
        points = np.array([[0., 0., 0.], [9., 5., 1.]])
        with preparation.inspection_scope(self.context) as cache:
            query = structure_guard.SurfaceQuery(self.mesh)
            unused = structure_guard.SurfaceQuery(self.mesh)
            self.assertEqual(cache.stats['query_builds'], 0)
            for actual, expected in zip(query.closest(points), autonomous.SurfaceQuery(self.mesh).closest(points)):
                np.testing.assert_array_equal(actual, expected)
            query.closest(points * 2.)
            self.assertEqual(cache.stats['query_builds'], 1)
            self.mesh.vertices += .25
            for actual, expected in zip(query.closest(points), autonomous.SurfaceQuery(self.mesh).closest(points)):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(cache.stats['query_builds'], 2)
            self.assertEqual(cache.stats['lazy_query_handles'], 2)
        with self.assertRaises(RuntimeError):
            unused.closest(points)
        self.assertFalse(cache.active)
        self.assertTrue(all(not value for value in cache.caches.values()))

    def test_no_cross_scope_reuse_and_exception_restores_original_bindings(self):
        original = [(module, module.solid) for module in (adapters, regions, repair_comparison, structure_guard)]
        query = structure_guard.SurfaceQuery
        with self.assertRaisesRegex(ValueError, 'intentional'):
            with preparation.inspection_scope(self.context) as cache:
                first = regions.solid(self.mesh)
                raise ValueError('intentional')
        for module, function in original:
            self.assertIs(module.solid, function)
        self.assertIs(structure_guard.SurfaceQuery, query)
        self.assertFalse(cache.active)
        with preparation.inspection_scope(self.context) as fresh:
            self.assertIsNot(regions.solid(self.mesh), first)
            self.assertEqual(fresh.stats['solid_hits'], 0)

    def test_invalid_mesh_and_failed_construction_do_not_poison_cache(self):
        invalid = self.mesh.copy()
        invalid.faces = invalid.faces[:-1]
        with preparation.inspection_scope(self.context) as cache:
            for _ in range(2):
                with self.assertRaises(ValueError):
                    regions.solid(invalid)
            self.assertEqual(cache.stats['solid_builds'], 0)
            self.assertFalse(cache.caches['solid'])
            regions.solid(self.mesh)
            self.mesh.vertices *= 2.
            self.assertAlmostEqual(regions.solid(self.mesh).volume(), 192.)
            self.assertEqual(cache.stats['solid_builds'], 2)

    def test_bounds_evict_without_skipping_preparation(self):
        cache = preparation.Preparation(self.context, regions.solid, autonomous.SurfaceQuery, max_entries=1)
        first = cache.solid(self.mesh)
        changed = self.mesh.copy()
        changed.vertices *= 2.
        cache.solid(changed)
        self.assertIsNot(cache.solid(self.mesh), first)
        self.assertEqual(cache.stats['solid_builds'], 3)
        self.assertEqual(cache.stats['evictions'], 2)
        uncached = preparation.Preparation(self.context, regions.solid, autonomous.SurfaceQuery, solid_bytes=1)
        self.assertIsNot(uncached.solid(self.mesh), uncached.solid(self.mesh))
        self.assertFalse(uncached.caches['solid'])

    def test_nested_scope_rejected_and_outer_scope_still_restored(self):
        original = regions.solid
        with preparation.inspection_scope(self.context):
            with self.assertRaisesRegex(RuntimeError, 'Nested'):
                with preparation.inspection_scope(self.context):
                    pass
            self.assertAlmostEqual(regions.solid(self.mesh).volume(), 24.)
        self.assertIs(regions.solid, original)

    def test_full_structure_measurements_equal_including_real_rejection(self):
        original = trimesh.creation.box(extents=[2., 2., 2.])
        for changed in (original.copy(), trimesh.creation.box(extents=[1.99, 2., 2.]),
                trimesh.creation.box(extents=[2.01, 2., 2.])):
            contract = fixtures.protection()
            expected = structure_guard.inspect_structure(original, changed, contract)
            with preparation.inspection_scope(dict(contract=contract)):
                actual = structure_guard.inspect_structure(original, changed, contract)
            self.assertEqual(actual, expected)


class CachedStructureProtectionTests(fixtures.StructureProtectionTests):
    def setUp(self):
        super().setUp()
        scope = preparation.inspection_scope(dict(test=self.id()))
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)


class WorkerBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.root = self.directory / 'attempts/repair_001/workspace/cases/fixture'
        self.root.mkdir(parents=True)
        self.settings = dict(root=str(self.root), stage='repair', phase='inspect', operation='default',
            v1_collaboration=True, region=dict(id='region'), **{preparation.POLICY: preparation.policy_binding()})

    def test_executor_other_stages_and_unbound_worker_are_rejected(self):
        for field, value in (('stage', 'assembly'), ('phase', 'execute'), ('v1_collaboration', False), (preparation.POLICY, None)):
            settings = dict(self.settings, **{field: value})
            with patch.object(worker.stage_worker, 'main') as execute:
                with self.assertRaises(ValueError):
                    worker.inspect(settings)
                execute.assert_not_called()

    def test_original_inspector_runs_once_and_still_rejects(self):
        original = regions.solid
        with patch.object(worker, 'identity', return_value=dict(fixed='input')), patch.object(worker.stage_worker, 'main', side_effect=ValueError('original rejection')) as execute:
            with self.assertRaisesRegex(ValueError, 'original rejection'):
                worker.inspect(self.settings)
            execute.assert_called_once_with(self.settings)
        self.assertIs(regions.solid, original)

    def test_input_drift_after_inspection_is_rejected(self):
        with patch.object(worker, 'identity', side_effect=[dict(version=1), dict(version=2)]), patch.object(worker.stage_worker, 'main'):
            with self.assertRaisesRegex(ValueError, 'changed during'):
                worker.inspect(self.settings)

    def test_worker_identity_tracks_inputs_scale_contract_and_validator_version(self):
        paths = ('outputs/solid_repair_final/raw.npz', 'outputs/stage_repair/repaired.npz',
            'outputs/scale_then_axis_v1/observation/scale_only.json', 'inputs/observation.json')
        for name in paths:
            save(self.root / name, dict(revision=1))
        original = object_hash(worker.identity(self.settings))
        for name in paths:
            with self.subTest(file=name):
                save(self.root / name, dict(revision=2))
                self.assertNotEqual(object_hash(worker.identity(self.settings)), original)
                save(self.root / name, dict(revision=1))
        changed = copy.deepcopy(self.settings)
        changed['region']['repair_plan'] = dict(structure_contract=dict(budget=2))
        self.assertNotEqual(object_hash(worker.identity(changed)), original)
        with patch.object(worker, 'policy_binding', return_value=dict(version='different')):
            self.assertNotEqual(object_hash(worker.identity(self.settings)), original)
        self.assertEqual(object_hash(worker.identity(self.settings)), original)

    def state(self):
        for role in ROLES:
            save(self.directory / 'memory' / role / 'catalog.json', dict(methods=[]))
        return State.create(self.directory, dict(case_id='fixture', attachment_type='spherical_socket_ball',
            intent='Fixture', imports={}, v1_collaboration=True, **{preparation.POLICY: preparation.policy_binding()}))

    def test_separate_original_execution_and_optimized_inspection_keep_environment(self):
        instance = backend.Backend(self.state())
        settings = dict(stage='repair', operation='default', region={})
        with (patch.dict(backend.os.environ, dict(TEST_API_KEY='never_forward', TEST_PASSWORD='never_forward')),
                patch.object(backend.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as execute):
            self.assertEqual(instance.run_worker(self.root, settings), 0)
        calls = execute.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].args[0][2], str(HERE / 'stage_worker.py'))
        self.assertEqual(calls[1].args[0][2], str(HERE / 'inspection_worker_v1.py'))
        for call in calls:
            environment = call.kwargs['env']
            self.assertNotIn('TEST_API_KEY', environment)
            self.assertNotIn('TEST_PASSWORD', environment)
            self.assertEqual(environment['OMP_NUM_THREADS'], '4')
            self.assertEqual(environment['OPENBLAS_NUM_THREADS'], '4')
        from common import read
        self.assertNotIn(preparation.POLICY, read(self.root.parent.parent.parent / 'worker_job.json'))
        self.assertEqual(read(self.root.parent.parent.parent / 'inspection_job.json')[preparation.POLICY], preparation.policy_binding())

    def test_failed_execution_does_not_run_inspection_and_assembly_is_unchanged(self):
        instance = backend.Backend(self.state())
        with patch.object(backend.subprocess, 'run', return_value=SimpleNamespace(returncode=9)) as execute:
            self.assertEqual(instance.run_worker(self.root, dict(stage='repair', operation='default')), 9)
            self.assertEqual(execute.call_count, 1)
        with patch.object(backend.FrozenBackend, 'run_worker', return_value=3) as execute:
            settings = dict(stage='assembly', operation='novel')
            self.assertEqual(instance.run_worker(self.root, settings), 3)
            execute.assert_called_once_with(self.root, settings, 'worker')

    def test_every_other_stage_region_and_unbound_run_delegate_to_original_backend(self):
        state = self.state()
        instance = backend.Backend(state)
        requests = [(stage, 'worker') for stage in ('mm', 'trellis', 'cleanup', 'scale', 'solid', 'candidates', 'assembly')]
        requests.extend([('repair', 'region'), ('repair', 'diagnostic')])
        for stage, name in requests:
            with self.subTest(stage=stage, name=name), patch.object(backend.FrozenBackend, 'run_worker', return_value=7) as execute:
                settings = dict(stage=stage, operation='default')
                self.assertEqual(instance.run_worker(self.root, settings, name), 7)
                execute.assert_called_once_with(self.root, settings, name)
        state.spec.pop(preparation.POLICY)
        with patch.object(backend.FrozenBackend, 'run_worker', return_value=8) as execute:
            settings = dict(stage='repair', operation='default')
            self.assertEqual(instance.run_worker(self.root, settings), 8)
            execute.assert_called_once_with(self.root, settings, 'worker')

    def test_reinspection_only_runs_the_independent_inspector(self):
        instance = backend.Backend(self.state())
        with patch.object(backend.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as execute:
            self.assertEqual(instance.run_worker(self.root, dict(stage='repair', operation='reinspect')), 0)
            self.assertEqual(execute.call_count, 1)
            self.assertEqual(execute.call_args.args[0][2], str(HERE / 'inspection_worker_v1.py'))

    def test_backend_policy_drift_rejects_before_any_worker(self):
        state = self.state()
        state.spec[preparation.POLICY] = dict(version='stale')
        with patch.object(backend.subprocess, 'run') as execute:
            with self.assertRaisesRegex(ValueError, 'preparation policy changed'):
                backend.Backend(state).run_worker(self.root, dict(stage='repair', operation='default'))
            execute.assert_not_called()
        self.assertFalse((self.root.parent.parent.parent / 'worker_job.json').exists())


if __name__ == '__main__':
    unittest.main()
