import copy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from common import HERE, STAGES, digest, manifest, read, save
from backend import Backend
import cleanup_proxy_v1 as proxy
import review_efficiency_v1 as review
import stage_worker
from state import State
import workflow_actions_v1 as actions
import workflow_contracts_v1 as contracts


class ReworkSchemaTests(unittest.TestCase):
    def setUp(self):
        self.source = dict(id='mm_000', stage='mm', status='invalidated', artifact_hash='reviewed-hash')
        self.state = SimpleNamespace(spec={'workflow_convergence_v1': {'review_efficiency': review.VERSION},
            'mm_geometry_prior_v1': True},
            next_stage=lambda: 'mm', latest=lambda stage: self.source)

    def schema(self, role='mm', action='execute_stage'):
        schema = contracts.closed(dict(plan=contracts.closed(dict(evidence_ids=copy.deepcopy(review.IDS))),
            evidence_ids=copy.deepcopy(review.IDS), review_evidence_ids=copy.deepcopy(review.IDS)))
        with patch('workflow_evidence_v1.forwardable', return_value={'diagnostic_044': {}}), \
                patch('workflow_diagnostics_v1.reusable_trials', return_value={'diagnostic_044': {}}):
            return review.action_schema(self.state, role, action, schema)['properties']

    def test_reviewed_mm_source_is_citable_only_in_rework_plan(self):
        fields = self.schema()
        self.assertIn('mm_000', fields['plan']['properties']['evidence_ids']['items']['enum'])
        self.assertNotIn('mm_000', fields['evidence_ids']['items']['enum'])
        self.assertNotIn('mm_000', fields['review_evidence_ids']['items']['enum'])

    def test_other_role_cannot_cite_invalidated_mm(self):
        fields = self.schema(role='trellis')
        self.assertNotIn('mm_000', fields['plan']['properties']['evidence_ids']['items']['enum'])

    def test_review_never_exposes_invalidated_source(self):
        fields = self.schema(action='review_stage')
        self.assertNotIn('mm_000', fields['plan']['properties']['evidence_ids']['items']['enum'])

    def test_no_unreviewed_or_unbound_source(self):
        for status in ('running', 'awaiting_review', 'accepted'):
            self.source['status'] = status
            self.assertIsNone(review.rework_source(self.state, 'mm'))
        self.source.update(status='invalidated', artifact_hash=None)
        self.assertIsNone(review.rework_source(self.state, 'mm'))

    def test_rework_does_not_open_historical_or_B_references(self):
        field = self.schema()['plan']['properties']['evidence_ids']
        for identity in ('mm_old', 'assembly_000', 'diagnostic_B'):
            with self.assertRaises(contracts.ContractError):
                contracts.validate([identity], field, 'plan.evidence_ids')

    def test_actual_02140_snapshot_and_state_plan_contract_agree(self):
        snapshot = read(Path(os.environ['JOINABLE_REVIEW_AUDIT']) / 'consistent_snapshot.json')
        documents = snapshot['runs']['latest_02140_20261102_v1']['documents']
        state = object.__new__(State)
        state.data, state.spec = copy.deepcopy(documents['state.json']), copy.deepcopy(documents['spec.json'])
        self.assertEqual(state.latest('mm')['status'], 'invalidated')
        self.assertEqual(state.next_stage(), 'mm')
        actual = actions.schema(state, 'mm', 'execute_stage')
        field = actual['properties']['plan']['properties']['evidence_ids']
        contracts.validate(['mm_000', 'diagnostic_044'], field, 'plan.evidence_ids')
        state.data.update(status='active', pending=None)
        with patch.object(state, 'commit'), patch('workflow_diagnostics_v1.validate_solid_rework'):
            attempt = state.begin('mm', 'mm', 'geometry_prior', dict(cause='reviewed source',
                change='authorized repair', expected_check='independent review', evidence_ids=['mm_000']))
        self.assertEqual(attempt['plan']['evidence_ids'], ['mm_000'])
        self.assertEqual(attempt['status'], 'running')


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE / 'reports')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source, self.proxy, self.record = proxy.paths(self.root)
        self.source.parent.mkdir(parents=True)
        self.vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        self.faces = np.array([[0, 1, 2]], dtype=np.int32)
        np.savez_compressed(self.source, vertices=self.vertices, faces=self.faces)

    def write_proxy(self):
        np.savez_compressed(self.proxy, vertices=self.vertices, faces=self.faces)
        save(self.record, dict(proxy.binding(self.source), proxy_sha256=digest(self.proxy)))

    def test_current_bound_proxy_is_reused(self):
        self.write_proxy()
        with patch.object(proxy.subprocess, 'run') as worker:
            self.assertTrue(proxy.ensure(self.root, 3)['reused'])
        worker.assert_not_called()

    def test_changed_mesh_never_reuses_old_proxy(self):
        self.write_proxy()
        np.savez_compressed(self.source, vertices=self.vertices * 2, faces=self.faces)
        self.assertFalse(proxy.valid(self.root))

    def test_unbound_proxy_is_not_assumed_current(self):
        np.savez_compressed(self.proxy, vertices=self.vertices, faces=self.faces)
        self.assertFalse(proxy.valid(self.root))

    def test_proxy_tampering_and_implementation_change_invalidate(self):
        self.write_proxy()
        record = read(self.record)
        record['implementation_sha256'] = 'old'
        save(self.record, record)
        self.assertFalse(proxy.valid(self.root))
        self.write_proxy()
        np.savez_compressed(self.proxy, vertices=self.vertices * 3, faces=self.faces)
        self.assertFalse(proxy.valid(self.root))

    def test_default_cleanup_records_existing_official_proxy(self):
        np.savez_compressed(self.proxy, vertices=self.vertices, faces=self.faces)
        with patch.object(proxy.subprocess, 'run') as worker:
            proxy.ensure(self.root, 3, newly_cleaned_default=True)
        worker.assert_not_called()
        self.assertTrue(proxy.valid(self.root))

    def test_recovery_uses_current_mesh_original_gpu_and_no_secrets(self):
        source_hash = digest(self.source)
        with patch.object(proxy.subprocess, 'run', side_effect=lambda *args, **kwargs: self.write_proxy()) as worker, \
                patch.dict(os.environ, {'TEST_API_KEY': 'never-forward'}):
            proxy.ensure(self.root, 3)
        command = worker.call_args.args[0]
        self.assertEqual(command[0], proxy.PYTHON)
        self.assertEqual(command[-1], source_hash)
        self.assertEqual(worker.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '3')
        self.assertNotIn('TEST_API_KEY', worker.call_args.kwargs['env'])
        self.assertEqual(digest(self.source), source_hash)

    def test_missing_gpu_or_failed_preflight_cannot_start_scale(self):
        with self.assertRaises(ValueError):
            proxy.ensure(self.root, None)
        settings = dict(root=str(self.root), stage='scale', operation='default', phase='execute', cleanup_proxy_gpu=3)
        with patch.object(stage_worker, 'ensure_fit_proxy', side_effect=ValueError('proxy invalid')), \
                patch.object(stage_worker, 'load') as legacy:
            with self.assertRaisesRegex(ValueError, 'proxy invalid'):
                stage_worker.main(settings)
        legacy.assert_not_called()

    def test_no_success_marker_after_incomplete_build(self):
        with patch.object(proxy.subprocess, 'run'):
            with self.assertRaisesRegex(ValueError, 'provenance failed'):
                proxy.ensure(self.root, 3)

    def test_invalid_indices_nonfinite_and_unsigned_arrays(self):
        for vertices, faces in ((self.vertices * np.nan, self.faces), (self.vertices, [[-1, 1, 2]]),
                (self.vertices, np.array([[0., 1., 2.]])), (self.vertices, [[0, 1, 3]])):
            np.savez_compressed(self.proxy, vertices=vertices, faces=faces)
            with self.assertRaises(ValueError):
                proxy.arrays(self.proxy)
        np.savez_compressed(self.proxy, vertices=self.vertices, faces=self.faces.astype(np.uint32))
        proxy.arrays(self.proxy)

    def test_symlink_cannot_replace_frozen_source(self):
        self.proxy.symlink_to(self.source)
        with self.assertRaises(ValueError):
            proxy.ensure(self.root, 3, newly_cleaned_default=True)

    def test_authored_cleanup_delivers_proxy_without_replaying_edit(self):
        work = self.root / 'proposal'
        work.mkdir()
        np.savez_compressed(work / 'repaired.npz', vertices=self.vertices * 2, faces=self.faces)
        settings = dict(root=str(self.root), stage='cleanup', operation='novel', phase='execute',
            sandbox=str(self.root / 'sandbox'), code='authored code', cleanup_proxy_gpu=3)
        with patch.object(stage_worker, 'sandbox_run', return_value=work) as editor, \
                patch.object(stage_worker, 'ensure_fit_proxy', side_effect=lambda *args, **kwargs: self.write_proxy()) as prepared:
            stage_worker.main(settings)
        editor.assert_called_once()
        prepared.assert_called_once_with(self.root, 3, newly_cleaned_default=False)
        self.assertTrue(np.array_equal(proxy.arrays(self.source)[0], self.vertices * 2))


class FreshDerivedWorkspaceTests(unittest.TestCase):
    def scenario(self, stage, operation):
        temporary = tempfile.TemporaryDirectory(dir=HERE / 'runs')
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        (directory / 'input_A').mkdir()
        (directory / 'input_A/observation.json').write_text('{}')
        upstream_stage, upstream_folder, stage_folder = {
            'scale': ('cleanup', 'official_geometry_standard/G4', 'scale_then_axis_v1/observation'),
            'cleanup': ('trellis', 'G4', 'official_geometry_standard/G4')}[stage]
        upstream = dict(id=upstream_stage + '_002', stage=upstream_stage, status='accepted')
        dependencies = {upstream_stage: upstream['id']}
        previous = dict(id=stage + '_002', stage=stage, status='rejected', dependencies=dependencies)
        current = dict(id=stage + '_003', stage=stage, operation=operation, dependencies=dependencies)
        backend = Backend(SimpleNamespace(directory=directory, spec=dict(case_id='fixture', intent='unchanged'),
            data=dict(attempts=[upstream, previous, current])))
        source = backend.root(upstream) / 'outputs' / upstream_folder
        source.mkdir(parents=True)
        (source / 'raw.npz').write_bytes(b'accepted-current-mesh')
        stale = backend.root(previous) / 'outputs' / stage_folder
        stale.mkdir(parents=True)
        (stale / 'failed_output.json').write_text('{}')
        before = {row['id']: manifest(backend.root(row)) for row in (upstream, previous)}
        root = backend.prepare(current)
        for row in (upstream, previous):
            self.assertEqual(manifest(backend.root(row)), before[row['id']])
        return root, stage_folder, upstream_folder

    def test_fresh_scale_starts_from_accepted_cleanup_not_failed_scale_directory(self):
        root, stage_folder, upstream_folder = self.scenario('scale', 'default')
        self.assertFalse((root / 'outputs' / stage_folder).exists())
        self.assertEqual((root / 'outputs' / upstream_folder / 'raw.npz').read_bytes(), b'accepted-current-mesh')

    def test_fresh_cleanup_does_not_reuse_old_raw_or_fit_proxy(self):
        root, stage_folder, upstream_folder = self.scenario('cleanup', 'default')
        self.assertFalse((root / 'outputs' / stage_folder).exists())
        self.assertTrue((root / 'outputs' / upstream_folder / 'raw.npz').is_file())

    def test_read_only_scale_reinspection_retains_previous_artifacts(self):
        root, stage_folder, upstream_folder = self.scenario('scale', 'reinspect')
        self.assertTrue((root / 'outputs' / stage_folder / 'failed_output.json').is_file())

    def test_authored_cleanup_keeps_the_intended_edit_source(self):
        root, stage_folder, upstream_folder = self.scenario('cleanup', 'novel')
        self.assertTrue((root / 'outputs' / stage_folder / 'failed_output.json').is_file())


if __name__ == '__main__':
    unittest.main()
