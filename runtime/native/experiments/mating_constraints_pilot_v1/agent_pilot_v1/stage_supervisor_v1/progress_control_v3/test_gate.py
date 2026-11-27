import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from contracts import default_contract
from gate import POLICY, RepairSupervisor, contract_v2
from mesh_probe import diagnose
from paths import digest, manifest, object_hash, read, save
from runtime import GateBackend, GateController, GateMemory, install_tools


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE, prefix='test_')
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.memory = GateMemory(self.directory/'memory', 'planar_seating')
        self.memory.initialize()
        self.contract = contract_v2(default_contract('Restore the flat contact face of A'))
        self.contract['attachment_type'] = 'planar_seating'
        self.engine = RepairSupervisor.create(self.directory/'run', self.contract, self.memory)
        self.evidence = dict(watertight=False, winding_consistent=False, is_volume=False,
            components=2, zero_area_faces=0)

    def produce(self, stage, evidence=None, checks=None):
        attempt = self.engine.begin(stage, 'default', {})
        directory = self.engine.directory/attempt['id']
        save(directory/'artifact.json', dict(stage=stage))
        files = manifest(directory)
        checks = dict(worker_completed=True, **(checks or {}))
        self.engine.produced(attempt['id'], files, dict(artifact_hash=object_hash(files),
            hard_pass=all(checks.values()), checks=checks, evidence=evidence or {}, media=[]))
        return attempt

    def review(self, stage, passed=True, tags=None):
        inspection = self.engine.inspect(stage)
        return self.engine.review(stage, inspection['inspection_token'],
            {key: passed for key in inspection['rubrics']}, tags or [], 'Reviewed current independent evidence')

    def raw_failure(self, appearance=True, checks=None):
        self.produce('mm')
        self.review('mm')
        self.produce('trellis', self.evidence, checks)
        return self.review('trellis', appearance)['issue']

    def diagnostic(self, issue):
        self.engine.retrieve(issue['id'])
        report = self.engine.directory/'diagnostics/test.json'
        save(report, dict(self.evidence, finite_mesh=True,
            component_details=[dict(faces=12, boundary_edges=4, bounds=[[0, 0, 0], [1, 1, 1]])]))
        event = dict(kind='diagnostic', probe=POLICY, diagnosis_id='probe_test', status='completed',
            issue_id=issue['id'], source_hash=object_hash(self.engine.latest('trellis')['files']),
            report=str(report.relative_to(self.engine.directory)), report_sha256=digest(report))
        self.engine.state['events'].append(event)
        self.engine.commit()
        return event

    def authorize(self, issue):
        return self.engine.authorize_cleanup(issue['id'], 'probe_test',
            'Trusted open-edge/component evidence indicates a raw topology defect.',
            'Try the existing standard cleanup on a preserved copy before solid review.',
            'Compare body, target and internal surfaces before/after; reject lost material.')

    def corridor(self):
        issue = self.raw_failure()
        self.diagnostic(issue)
        self.authorize(issue)
        return issue

    def to_solid(self, closed=True):
        self.corridor()
        for stage in ('cleanup', 'scale'):
            self.produce(stage)
            self.review(stage)
        self.produce('solid', checks={'closed_solid': closed})

    def test_old_contract_is_not_modified_or_loadable_as_v2(self):
        original = default_contract('old')
        before = copy.deepcopy(original)
        contract_v2(original)
        self.assertEqual(original, before)
        with self.assertRaisesRegex(ValueError, 'separately frozen'):
            RepairSupervisor.create(self.directory/'old', original, self.memory)

    def test_raw_topology_cannot_be_silently_accepted(self):
        with self.assertRaisesRegex(ValueError, 'Invalid stage'):
            self.engine.begin('invalid', 'default', {})
        with self.assertRaisesRegex(ValueError, 'No current stage'):
            self.engine.review('trellis', '', {}, [], 'No artifact yet')
        issue = self.raw_failure()
        self.assertIn('open_boundary', issue['tags'])
        self.assertEqual(self.engine.latest('trellis')['status'], 'rejected')
        with self.assertRaisesRegex(ValueError, 'Upstream'):
            self.engine.begin('cleanup', 'default', {})

    def test_supported_closed_mesh_uses_normal_path(self):
        self.evidence.update(watertight=True, winding_consistent=True, is_volume=True, components=1)
        self.assertIsNone(self.raw_failure())
        self.assertEqual(self.engine.latest('trellis')['status'], 'accepted')
        self.engine.begin('cleanup', 'default', {})

    def test_missing_target_is_not_deferred(self):
        issue = self.raw_failure(appearance=False)
        self.diagnostic(issue)
        with self.assertRaisesRegex(ValueError, 'appearance'):
            self.authorize(issue)

    def test_hard_failure_is_not_deferred(self):
        issue = self.raw_failure(checks={'finite_mesh': False})
        self.diagnostic(issue)
        with self.assertRaisesRegex(ValueError, 'hard-check'):
            self.authorize(issue)

    def test_unknown_defect_cannot_be_deferred(self):
        issue = self.raw_failure()
        issue['tags'].append('global_distortion')
        self.diagnostic(issue)
        with self.assertRaisesRegex(ValueError, 'Only raw topology'):
            self.authorize(issue)

    def test_retrieval_is_mandatory(self):
        issue = self.raw_failure()
        with self.assertRaisesRegex(ValueError, 'Retrieve'):
            self.authorize(issue)

    def test_file_listing_is_not_geometric_diagnosis(self):
        issue = self.raw_failure()
        event = self.diagnostic(issue)
        event['probe'] = 'files_only'
        with self.assertRaisesRegex(ValueError, 'trusted geometry'):
            self.authorize(issue)

    def test_stale_diagnosis_rejected(self):
        issue = self.raw_failure()
        event = self.diagnostic(issue)
        event['source_hash'] = 'stale'
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.authorize(issue)

    def test_modified_diagnosis_rejected(self):
        issue = self.raw_failure()
        event = self.diagnostic(issue)
        save(self.engine.directory/event['report'], {}, replace=True)
        with self.assertRaisesRegex(ValueError, 'Diagnosis changed'):
            self.authorize(issue)

    def test_passage_is_not_acceptance_and_does_not_reset_budgets(self):
        issue = self.raw_failure()
        self.diagnostic(issue)
        started = self.engine.state['started_at']
        self.authorize(issue)
        self.assertEqual(len(self.engine.state['attempts']), 2)
        self.assertEqual(self.engine.state['started_at'], started)
        self.assertEqual(self.engine.latest('trellis')['status'], 'repair_only')
        self.assertFalse(self.engine.state['reviews'][-1]['passed'])
        self.assertFalse(self.engine.open_passages()[0]['final_acceptance'])
        self.engine.begin('cleanup', 'default', {})

    def test_candidate_and_B_stages_blocked(self):
        self.corridor()
        for stage in ('candidates', 'repair', 'assembly'):
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, 'Upstream'):
                self.engine.begin(stage, 'default', {})

    def test_cannot_regenerate_repair_only_source(self):
        self.corridor()
        with self.assertRaisesRegex(ValueError, 'cannot be regenerated'):
            self.engine.begin('trellis', 'default', {'seed': 43})

    def test_persisted_corridor_keeps_gate(self):
        self.corridor()
        self.engine = RepairSupervisor(self.engine.directory, self.memory)
        self.engine.begin('cleanup', 'default', {})
        with self.assertRaisesRegex(ValueError, 'Upstream'):
            self.engine.begin('candidates', 'default', {})

    def test_final_topology_failure_pauses(self):
        self.to_solid(closed=False)
        self.assertFalse(self.review('solid')['passed'])
        self.assertEqual(self.engine.state['status'], 'paused_no_progress')
        self.assertEqual(self.engine.state['repair_passages'][0]['status'], 'failed')
        with self.assertRaisesRegex(ValueError, 'paused'):
            self.engine.begin('solid', 'default', {})

    def test_closed_but_wrong_material_still_fails(self):
        self.to_solid()
        self.assertFalse(self.review('solid', False)['passed'])
        self.assertEqual(self.engine.latest('trellis')['status'], 'repair_only')

    def test_success_resolves_debt_without_rewriting_old_review(self):
        self.to_solid()
        self.assertTrue(self.review('solid')['passed'])
        self.assertEqual(self.engine.latest('trellis')['status'], 'accepted')
        self.assertEqual(self.engine.state['repair_passages'][0]['status'], 'resolved')
        self.assertFalse(next(row for row in self.engine.state['reviews'] if row['attempt'] == 'attempts/trellis_000')['passed'])
        self.engine.begin('candidates', 'default', {})

    def test_cleanup_damage_blocks_later_stages(self):
        self.corridor()
        self.produce('cleanup')
        self.review('cleanup', False)
        with self.assertRaisesRegex(ValueError, 'Upstream'):
            self.engine.begin('scale', 'default', {})

    def test_same_gate_cannot_loop_after_rollback(self):
        self.corridor()
        self.produce('cleanup')
        self.review('cleanup', False)
        self.engine.rollback('cleanup', 'trellis', 'Upstream geometry requires a targeted revision')
        self.assertEqual(self.engine.state['repair_passages'][0]['status'], 'invalidated')
        self.assertEqual(len(self.engine.state['repair_passages']), 1)

    def test_downstream_rollback_does_not_erase_upstream_debt(self):
        self.corridor()
        self.produce('cleanup')
        self.review('cleanup')
        self.produce('scale')
        self.review('scale', False)
        self.engine.rollback('scale', 'cleanup', 'Cleanup caused unsupported scale correspondence')
        self.assertEqual(self.engine.state['repair_passages'][0]['status'], 'open')
        self.assertEqual(self.engine.latest('trellis')['status'], 'repair_only')

    def test_wall_budget_still_enforced(self):
        issue = self.raw_failure()
        self.diagnostic(issue)
        self.engine.state['started_at'] = 1
        with self.assertRaisesRegex(ValueError, 'time budget'):
            self.authorize(issue)

    def test_attempt_budget_still_enforced(self):
        self.corridor()
        self.engine.contract['max_total_attempts'] = 2
        with self.assertRaisesRegex(ValueError, 'attempt budget'):
            self.engine.begin('cleanup', 'default', {})

    def test_snapshot_explains_unresolved_obligation(self):
        self.corridor()
        controller = GateController(self.engine, GateBackend(self.engine))
        messages = controller.snapshot()
        snapshot = json.loads(messages[1]['content'][0]['text'])
        self.assertEqual(snapshot['repair_passages'][0]['status'], 'open')
        self.assertIn('NOT PASS', messages[0]['content'])

    def test_agent_tool_dispatch_can_authorize_and_stop_without_network(self):
        issue = self.raw_failure()
        self.diagnostic(issue)
        calls = [('authorize_cleanup_trial', dict(issue_id=issue['id'], diagnosis_id='probe_test',
            cause='Trusted boundaries locate raw topology uncertainty.',
            action='Use standard cleanup on a copy, then independently check the solid.',
            preservation_check='Compare body and target surfaces before and after cleanup.')),
            ('pause_task', dict(reason='Mock integration completed; no real generator or API invoked.'))]
        transport = MagicMock()
        transport.calls = []
        transport.request.side_effect = [dict(output=[dict(type='function_call', call_id=str(index),
            name=name, arguments=json.dumps(arguments))]) for index, (name, arguments) in enumerate(calls)]
        install_tools()
        with patch.dict(sys.modules, {'transport': SimpleNamespace(Transport=lambda *args: transport)}):
            result = GateController(self.engine, GateBackend(self.engine)).live()
        self.assertEqual(result['status'], 'paused_needs_evidence')
        self.assertEqual(self.engine.latest('trellis')['status'], 'repair_only')
        self.assertEqual(transport.request.call_count, 2)
        self.assertIn('authorize_cleanup_trial', [row['name'] for row in transport.request.call_args.args[1]])

    def test_real_read_only_probe_uses_budget_and_blocks_repeat(self):
        issue = self.raw_failure()
        self.engine.retrieve(issue['id'])
        save(self.engine.directory/'inputs.json', dict(case_id='synthetic'))
        save(self.engine.directory/'input_A/input.json', dict(A_only=True))
        backend = GateBackend(self.engine)
        root = backend.root(self.engine.latest('trellis'))
        (root/'outputs/G4').mkdir(parents=True)
        mesh = trimesh.creation.box()
        source = root/'outputs/G4/raw.npz'
        np.savez(source, vertices=mesh.vertices, faces=mesh.faces[:-1])
        before = digest(source)
        result = backend.diagnose_raw_mesh(issue['id'])
        self.assertEqual(result['status'], 'diagnostic_completed')
        self.assertFalse(result['stage_acceptance'])
        self.assertGreater(result['evidence']['component_details'][0]['boundary_edges'], 0)
        self.assertEqual(digest(source), before)
        self.assertEqual(len(self.engine.state['events']), 1)
        with self.assertRaisesRegex(ValueError, 'Identical diagnostic'):
            backend.diagnose_raw_mesh(issue['id'])


class ProbeTests(unittest.TestCase):
    def test_open_mesh_and_separate_component_are_described_not_deleted(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            mesh = trimesh.creation.box()
            second = mesh.copy()
            second.apply_translation([3, 0, 0])
            combined = trimesh.util.concatenate([mesh, second])
            path = Path(temporary)/'mesh.npz'
            np.savez(path, vertices=combined.vertices, faces=combined.faces[:-1])
            before = digest(path)
            result = diagnose(path)
            self.assertEqual(result['components'], 2)
            self.assertFalse(result['containment_or_solidity_proven'])
            self.assertFalse(result['watertight'])
            self.assertEqual(digest(path), before)

    def test_invalid_and_overbudget_mesh_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            mesh = trimesh.creation.box()
            path = Path(temporary)/'mesh.npz'
            np.savez(path, vertices=mesh.vertices, faces=mesh.faces)
            with self.assertRaisesRegex(ValueError, 'budget'):
                diagnose(path, max_faces=1)
            vertices = mesh.vertices.copy()
            vertices[0, 0] = np.nan
            np.savez(path, vertices=vertices, faces=mesh.faces)
            with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                diagnose(path)


if __name__ == '__main__':
    unittest.main()
