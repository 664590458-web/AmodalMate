import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

from common import HERE, OWNERS, ROLES, STAGES, copy_tree, digest, manifest, object_hash, read, save
from interface_access import b_available
from joint_interfaces import candidates, inspect_candidates, selection_request
from runtime import Backend, Controller
from stage_worker import inspect_outputs
from state import State
from test_corner import fixture as corner_fixture
from test_recess import fixed_fixture

sys.path.insert(0, str(HERE))


class JointInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        cache = patch('numba.config.CACHE_DIR', str(self.directory / 'render_cache'))
        cache.start()
        self.addCleanup(cache.stop)
        self.run = self.directory / 'run'
        for side in ('A', 'B'):
            (self.run / ('input_' + side)).mkdir(parents=True)
        for name in ('A_occluded.png', 'A_visible_white.png'):
            Image.new('RGB', (16, 16), 'brown').save(self.run / 'input_A' / name)
        Image.new('L', (16, 16), 0).save(self.run / 'input_A/occluder_mask.png')
        (self.run / 'input_A/prompt.txt').write_text('Historical fixture prompt')
        fixed_fixture().export(self.run / 'input_B/B_full.ply')
        self.state = State.create(self.run, dict(case_id='fixture', intent='Joint interface fixture',
            attachment_type='rectangular_block_in_fixed_recess', generation_authorized=False, imports={}))
        self.backend = Backend(self.state)
        for stage in STAGES[:STAGES.index('candidates')]:
            attempt = dict(id=stage + '_000', stage=stage, owner=OWNERS[stage], status='accepted',
                dependencies={}, artifact_hash=stage, receipt=dict(hard_pass=True, media=[], evidence={}))
            self.state.data['attempts'].append(attempt)
            self.state.data['current'][stage] = attempt['id']
        self.solid_root = self.backend.root(self.state.latest('solid'))
        self.write_geometry(self.solid_root, trimesh.creation.box(extents=[24, 12, 10]))
        self.state.latest('solid')['files'] = manifest(self.solid_root)
        self.state.latest('solid')['artifact_hash'] = object_hash(self.state.latest('solid')['files'])
        self.state.data['handoffs'] = dict(mm='mm', trellis=self.state.latest('solid')['artifact_hash'])
        self.state.commit()
        save(self.run / 'inputs.json', {side: manifest(self.run / ('input_' + side)) for side in ('A', 'B')})
        for role in ROLES:
            save(self.run / 'memory' / role / 'catalog.json', dict(methods=[]))
        save(self.run / 'memory/global/cross_role_index.json', [])
        self.geometry = self.directory / 'geometry'
        copy_tree(self.solid_root / 'outputs', self.geometry / 'outputs')
        copy_tree(self.run / 'input_B', self.geometry / 'inputs')

    def write_geometry(self, root, mesh):
        (root / 'outputs/solid_repair_final').mkdir(parents=True, exist_ok=True)
        np.savez_compressed(root / 'outputs/solid_repair_final/raw.npz', vertices=mesh.vertices, faces=mesh.faces)
        save(root / 'outputs/scale_then_axis_v1/observation/scale_only.json', dict(scale_mm_per_model_unit=1.))

    def inspect(self, root=None):
        root = self.geometry if root is None else root
        save(root / 'worker_result.json', dict(completed=True))
        return inspect_candidates(root, root / 'inspection', 'rectangular_block_in_fixed_recess')

    def test_B_available_before_any_candidate_but_only_after_solid_handoff(self):
        self.assertIsNone(self.state.latest('candidates'))
        self.assertTrue(b_available(self.state, 'assembly'))
        self.assertFalse(b_available(self.state, 'mm'))
        self.assertFalse(b_available(self.state, 'trellis'))
        self.state.data['handoffs'].pop('trellis')
        self.assertFalse(b_available(self.state, 'assembly'))
        with self.assertRaisesRegex(PermissionError, 'accepted solid handoff'):
            self.backend.diagnostic('assembly', kind='inspect_b')
        self.assertFalse((self.run / 'diagnostics').exists())

    def test_B_diagnostic_and_views_before_candidate_freeze(self):
        result = self.backend.diagnostic('assembly', kind='inspect_b')
        self.assertEqual(result['status'], 'completed', result)
        self.assertTrue(result['B_available'])
        self.assertTrue(result['findings']['recesses'])
        self.assertTrue(Path(result['findings']['media'][0]).is_file())
        snapshot = Controller(self.run).snapshot('assembly')
        body = json.loads(snapshot[1]['content'][0]['text'])
        self.assertTrue(body['interface_selection_contract']['B_available'])
        self.assertFalse(body['interface_selection_contract']['A_only_candidate_gate'])
        self.assertIsNone(self.state.latest('candidates'))

    def test_joint_sandbox_has_readonly_B_but_no_host_or_GT(self):
        private = self.directory / '.env'
        raw = self.directory / 'source-cad'
        private.touch()
        raw.mkdir()
        code = """import json
from pathlib import Path
partner=Path('/input/inputs/B_full.ply')
blocked=False
try:
 partner.write_bytes(b'bad')
except OSError:
 blocked=True
Path('/work/diagnosis.json').write_text(json.dumps(dict(B_present=partner.is_file(),B_readonly=blocked,A_present=Path('/input/outputs/solid_repair_final/raw.npz').is_file(),host_visible=Path(PRIVATE_MARKER).exists(),GT_visible=Path(RAW_MARKER).exists())))
""".replace('PRIVATE_MARKER', repr(str(private))).replace('RAW_MARKER', repr(str(raw)))
        checksum = digest(self.run / 'input_B/B_full.ply')
        result = self.backend.diagnostic('assembly', code)
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(result['findings'], dict(B_present=True, B_readonly=True, A_present=True,
            host_visible=False, GT_visible=False))
        execution = read(self.run / 'diagnostics' / result['id'] / 'sandbox/execution.json')
        self.assertTrue(execution['B_mounted'])
        self.assertEqual(digest(self.run / 'input_B/B_full.ply'), checksum)
        self.assertTrue(self.backend.read_diagnostic('assembly', result['id'])['program'])
        self.state.latest('solid')['status'] = 'invalidated'
        with self.assertRaisesRegex(PermissionError, 'accepted solid handoff'):
            self.backend.read_diagnostic('assembly', result['id'])

    def test_worker_joint_candidates_and_review_still_precede_editing(self):
        result = self.backend.execute('assembly', 'candidates')
        self.assertTrue(result['hard_pass'], self.state.latest('candidates')['receipt'])
        attempt = self.state.latest('candidates')
        root = self.backend.root(attempt)
        frozen = read(root / 'outputs/agent_frozen/candidates.json')
        self.assertTrue(frozen['B_used'])
        self.assertTrue(frozen['B_features']['recesses'])
        self.assertEqual(digest(root / 'inputs/B_full.ply'), digest(self.run / 'input_B/B_full.ply'))
        with self.assertRaises(ValueError):
            self.backend.execute('assembly', 'repair')
        self.state.review('assembly', 'candidates', attempt['artifact_hash'], dict(target_identity=True),
            'Synthetic joint A/B fixture review', [])
        with self.assertRaisesRegex(ValueError, '3D region'):
            self.backend.execute('assembly', 'repair')

    def test_agent_can_select_joint_interfaces_in_the_real_proposal_sandbox(self):
        controller = Controller(self.run)
        controller.execute('assembly', 'retrieve_methods', dict(symptoms=[]))
        code = """import json
from pathlib import Path
assert Path('/input/inputs/B_full.ply').is_file()
assert Path('/input/outputs/solid_repair_final/raw.npz').is_file()
Path('/work/candidates.json').write_text(json.dumps(dict(selected_ids=['block_00'],reason='Synthetic A frame and complete B recess support this joint candidate')))
"""
        result = controller.execute('assembly', 'execute_stage', dict(stage='candidates', operation='novel', code=code))
        attempt = controller.state.latest('candidates')
        self.assertTrue(result['hard_pass'], attempt['receipt'])
        self.assertEqual(attempt['receipt']['evidence']['selection']['selected_ids'], ['block_00'])
        self.assertEqual(attempt['receipt']['evidence']['candidates'][0]['selection_context'], 'A_and_B_agent_selection')
        execution = read(self.run / 'attempts' / attempt['id'] / 'sandbox/execution.json')
        self.assertTrue(execution['B_mounted'])

    def test_joint_selection_records_both_sources_and_checks_measurements(self):
        pool = candidates(self.geometry, 'rectangular_block_in_fixed_recess')
        identity = pool['candidates'][0]['id']
        request = dict(selected_ids=[identity], reason='Measured A block frame matches the complete B recess feature')
        result = candidates(self.geometry, 'rectangular_block_in_fixed_recess', request)
        self.assertEqual(result['selection']['selected_ids'], [identity])
        self.assertEqual(result['candidates'][0]['selection_context'], 'A_and_B_agent_selection')
        self.assertFalse(result['fit_or_target_identity_certified'])
        receipt = self.inspect()
        self.assertTrue(receipt['hard_pass'], receipt)
        frozen_path = self.geometry / 'outputs/agent_frozen/candidates.json'
        tampered = read(frozen_path)
        tampered['candidates'][0]['bounds_mm'][0][0] += 1
        save(frozen_path, tampered)
        self.assertFalse(self.inspect()['hard_pass'])

    def test_changed_B_or_A_invalidates_joint_provenance(self):
        candidates(self.geometry, 'rectangular_block_in_fixed_recess')
        partner = trimesh.load(self.geometry / 'inputs/B_full.ply', force='mesh', process=False)
        partner.apply_translation([1, 0, 0])
        partner.export(self.geometry / 'inputs/B_full.ply')
        receipt = self.inspect()
        self.assertFalse(receipt['hard_pass'])
        self.assertFalse(receipt['checks']['B_available_and_unchanged'])
        candidates(self.geometry, 'rectangular_block_in_fixed_recess')
        self.write_geometry(self.geometry, trimesh.creation.box(extents=[25, 12, 10]))
        self.assertFalse(self.inspect()['hard_pass'])

    def test_unmeasured_interfaces_and_self_certified_geometry_rejected(self):
        with self.assertRaisesRegex(ValueError, 'not supported'):
            candidates(self.geometry, 'rectangular_block_in_fixed_recess',
                dict(selected_ids=['made_up'], reason='B should fit here'))
        for proposal in (dict(selected_ids=['block_00']), dict(seeds=[], reason=''),
                dict(selected_ids=['block_00', 'block_00'], reason='duplicate'), dict(local_support_verified=True)):
            with self.subTest(proposal=proposal), self.assertRaises(ValueError):
                selection_request(proposal)

    def test_B_informed_seed_proposals_still_require_A_support(self):
        frame, plate = corner_fixture()
        self.write_geometry(self.geometry, frame)
        plate.export(self.geometry / 'inputs/B_full.ply')
        result = candidates(self.geometry, 'orthogonal_corner_frame_plate',
            dict(seeds=[dict(seed_mm=[.1, .1, 0])], reason='Select the supported A inner corner for the B plate'))
        self.assertTrue(result['candidates'])
        self.assertTrue(all(row['B_used_for_location'] and row['local_support_verified'] for row in result['candidates']))
        save(self.geometry / 'worker_result.json', dict(completed=True))
        receipt = inspect_candidates(self.geometry, self.geometry / 'inspection', 'orthogonal_corner_frame_plate')
        self.assertTrue(receipt['hard_pass'], receipt)
        result = candidates(self.geometry, 'orthogonal_corner_frame_plate', [dict(seed_mm=[100, 100, 100])])
        self.assertEqual(result['candidates'], [])
        self.assertFalse(inspect_candidates(self.geometry, self.geometry / 'inspection', 'orthogonal_corner_frame_plate')['hard_pass'])

    def test_channel_and_sphere_adapters_accept_joint_context(self):
        from adapters import mesh_from, solid
        from mating import spherical_cutter
        housing = mesh_from(solid(trimesh.creation.box(extents=[12, 20, 10]))
            - solid(trimesh.creation.box(extents=[8, 24, 6])))
        self.write_geometry(self.geometry, housing)
        trimesh.creation.box(extents=[7, 30, 5]).export(self.geometry / 'inputs/B_full.ply')
        kind = 'rectangular_through_channel'
        result = candidates(self.geometry, kind, dict(seeds=[dict(seed_mm=[0, 0, 0])],
            reason='Measured A channel selected for the B slider'))
        self.assertTrue(result['candidates'])
        save(self.geometry / 'worker_result.json', dict(completed=True))
        receipt = inspect_candidates(self.geometry, self.geometry / 'inspection', kind)
        self.assertTrue(receipt['hard_pass'], receipt)
        radius = 3.7
        outer = trimesh.creation.cylinder(radius=5., height=4.8, sections=96)
        outer.apply_translation([0., 0., -1.9])
        housing = mesh_from(solid(outer) - spherical_cutter(radius, [0., 0., 0.]))
        ball = trimesh.creation.icosphere(subdivisions=3, radius=radius)
        rod = trimesh.creation.cylinder(radius=1.2, height=9., sections=48)
        rod.apply_translation([0., 0., 5.])
        partner = mesh_from(solid(ball) + solid(rod))
        self.write_geometry(self.geometry, housing)
        partner.export(self.geometry / 'inputs/B_full.ply')
        kind = 'spherical_socket_ball'
        result = candidates(self.geometry, kind, dict(seeds=[dict(center_mm=[0., 0., 0.],
            radius_mm=radius, opening_axis=[0., 0., 1.])], reason='A supported socket and B convex sphere'))
        self.assertTrue(result['candidates'])
        receipt = inspect_candidates(self.geometry, self.geometry / 'inspection', kind)
        self.assertTrue(receipt['hard_pass'], receipt)

    def test_legacy_candidate_import_keeps_its_original_provenance(self):
        from adapters import candidates as old_candidates
        old_candidates(self.geometry, 'rectangular_block_in_fixed_recess')
        save(self.geometry / 'worker_result.json', dict(completed=True))
        before = digest(self.geometry / 'outputs/agent_frozen/candidates.json')
        inspect_outputs(dict(root=str(self.geometry), stage='candidates', operation='import',
            attachment_type='rectangular_block_in_fixed_recess'))
        self.assertTrue(read(self.geometry / 'inspection/receipt.json')['hard_pass'])
        self.assertEqual(digest(self.geometry / 'outputs/agent_frozen/candidates.json'), before)


if __name__ == '__main__':
    unittest.main()
