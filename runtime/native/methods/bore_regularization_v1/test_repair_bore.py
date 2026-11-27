import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from repair_bore import PROJECT, aperture_clearance, basis, bounded_edit, check_channel, cylinder, digest, export_safe, from_solid, load_mesh, measure_wall, overlap, quantize_bore_safely, run, solid, validated_reference


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.origin = np.zeros(3)
        self.axis = np.array([0., 0., 1.])
        self.segment = [-1.2, 1.2]
        self.ring = trimesh.creation.annulus(r_min=3., r_max=7., height=2., sections=256)

    def test_existing_round_opening(self):
        clearance = aperture_clearance(self.ring, self.origin, self.axis, self.segment)
        self.assertAlmostEqual(clearance, 3 * np.cos(np.pi / 256), places=9)
        self.assertTrue(check_channel(self.ring, self.origin, self.axis, .9 * clearance, self.segment)['all_clear'])

    def test_nonround_opening_is_not_rejected_as_failed_cylinder(self):
        irregular = self.ring.copy()
        irregular.vertices[:, 0] *= 1.2
        clearance = aperture_clearance(irregular, self.origin, self.axis, self.segment)
        self.assertGreater(clearance, 2.9)
        self.assertTrue(check_channel(irregular, self.origin, self.axis, .9 * clearance, self.segment)['all_clear'])
        measure = measure_wall(irregular, self.origin, self.axis, 3., [-1., 1.])
        self.assertEqual(measure['hits'], 384)
        self.assertGreater(measure['max_radius_mm'] - measure['min_radius_mm'], .5)

    def test_local_plug_is_not_a_through_hole(self):
        plug = trimesh.creation.cylinder(radius=1., height=.5)
        combined = trimesh.util.concatenate([self.ring, plug])
        self.assertEqual(aperture_clearance(combined, self.origin, self.axis, self.segment), 0.)
        self.assertFalse(check_channel(combined, self.origin, self.axis, 2., self.segment)['all_clear'])

    def test_solid_spanning_entire_segment_is_not_empty(self):
        model = trimesh.creation.box(extents=[12., 12., 10.])
        self.assertTrue(check_channel(model, self.origin, self.axis, 2., self.segment)['all_clear'])
        self.assertEqual(aperture_clearance(model, self.origin, self.axis, self.segment), 0.)

    def test_remote_body_is_not_deleted_or_classed_as_local_plug(self):
        remote = trimesh.creation.box(extents=[16., 16., 2.])
        remote.apply_translation([0., 0., -8.])
        model = trimesh.util.concatenate([self.ring, remote])
        check = check_channel(model, self.origin, self.axis, 2., self.segment)
        self.assertTrue(check['all_clear'])
        self.assertEqual(check['rays_with_remote_intersections'], 65)
        support = cylinder(self.origin, self.axis, 7., [-12., 1.])
        edited, bounds = bounded_edit(model, support, self.origin, self.axis, 4., self.segment)
        self.assertLess(overlap(solid(remote), solid(edited)) - remote.volume, 1e-6)
        self.assertAlmostEqual(overlap(solid(remote), solid(edited)), remote.volume, places=6)
        self.assertLessEqual(bounds['removed']['outside_frozen_slab_mm3'], 1e-6)
        self.assertLessEqual(bounds['added']['outside_frozen_slab_mm3'], 1e-6)

    def test_supported_addition_for_oversized_existing_hole(self):
        original = trimesh.creation.annulus(r_min=5., r_max=7., height=2., sections=256)
        support = cylinder(self.origin, self.axis, 7., [-1., 1.])
        edited, bounds = bounded_edit(original, support, self.origin, self.axis, 4., self.segment)
        self.assertGreater(bounds['added']['volume_mm3'], 50.)
        self.assertEqual(measure_wall(edited, self.origin, self.axis, 4., [-1., 1.])['hits'], 384)
        self.assertLess(overlap(solid(edited), solid(cylinder(self.origin, self.axis, 4., self.segment))), 1e-6)

    def test_end_contact_is_distinct_from_positive_volume_blockage(self):
        segment = [-2., 2.]
        cutter = solid(cylinder(self.origin, self.axis, 4., segment))
        stock = solid(trimesh.creation.box(extents=[12., 12., 10.]))
        edited = stock - cutter
        self.assertFalse(check_channel(from_solid(edited), self.origin, self.axis, 4., segment)['all_clear'])
        self.assertLess(overlap(edited, cutter), 1e-10)

    def test_full_tool_detects_obstacle_between_probe_rays(self):
        chip = trimesh.creation.box(extents=[.03, .03, .03])
        chip.apply_translation([1.1, .7, 0.])
        self.assertTrue(check_channel(chip, self.origin, self.axis, 4., self.segment)['all_clear'])
        self.assertGreater(overlap(solid(chip), solid(cylinder(self.origin, self.axis, 4., self.segment))), 1e-6)

    def test_rigid_frame_invariance(self):
        rotation = Rotation.from_rotvec([.3, -.4, .1]).as_matrix()
        translation = np.array([17., -6., 44.])
        model = self.ring.copy()
        model.vertices = self.ring.vertices @ rotation.T + translation
        clearance = aperture_clearance(model, translation, rotation @ self.axis, self.segment)
        self.assertAlmostEqual(clearance, 3 * np.cos(np.pi / 256), places=8)

    def test_invalid_frames_rejected(self):
        for axis in [[0., 0., 0.], [float('nan'), 0., 1.]]:
            with self.assertRaises(ValueError):
                basis(axis)
        with self.assertRaises(ValueError):
            check_channel(self.ring, self.origin, self.axis, 3., [1., -1.])


class PrecisionTests(unittest.TestCase):
    def test_sides_and_caps_round_away_from_void(self):
        angles = np.arange(256) * 2 * np.pi / 256
        side = np.column_stack([4 * np.cos(angles), 4 * np.sin(angles), np.zeros(256)])
        segment = [-1.8441138036391593, 1.8441138036391593]
        vertices = np.vstack([side, [0., 0., segment[0]], [0., 0., segment[1]]])
        quantized, metrics = quantize_bore_safely(vertices, 4., segment)
        decoded = quantized.astype(np.float64) * 1000
        normals = np.column_stack([np.cos(angles + np.pi / 256), np.sin(angles + np.pi / 256)])
        for index in range(256):
            for adjacent in [index, (index - 1) % 256]:
                self.assertGreaterEqual(decoded[index, :2] @ normals[adjacent], 4 * np.cos(np.pi / 256))
        self.assertLess(decoded[-2, 2], segment[0])
        self.assertGreater(decoded[-1, 2], segment[1])
        self.assertLess(metrics['maximum_local_interface_displacement_mm'], 1e-6)

    def test_unrelated_vertices_receive_no_directed_adjustment(self):
        points = np.array([[20.3, 17.2, -33.1], [0., 0., -8.]])
        quantized, metrics = quantize_bore_safely(points, 4., [-1., 1.])
        np.testing.assert_array_equal(quantized, (points * .001).astype(np.float32))
        self.assertEqual(metrics['selected_local_vertices'], 0)

    def test_real_blockage_not_hidden_by_export_rounding(self):
        with tempfile.TemporaryDirectory() as directory:
            stock = trimesh.creation.box(extents=[12., 12., 10.])
            with self.assertRaisesRegex(ValueError, 'Actual material'):
                export_safe(stock, [0., 0., 0.], [0., 0., 1.], 4., [-2., 2.], [-1., 1.], directory)

    def test_export_applies_local_node_transform(self):
        origin = np.array([117., -43., 8.])
        axis = np.array([1., 1., 0.]) / np.sqrt(2)
        frame = basis(axis)
        ring = trimesh.creation.annulus(r_min=4., r_max=7., height=2., sections=256)
        ring.vertices = ring.vertices @ frame.T + origin
        with tempfile.TemporaryDirectory() as directory:
            result = export_safe(ring, origin, axis, 4., [-1.2, 1.2], [-1., 1.], directory)
            self.assertTrue(result['passed'])
            reloaded = trimesh.load(result['path'], force='mesh', process=False)
            np.testing.assert_allclose(reloaded.centroid * 1000, origin, atol=1e-5)


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='bore_method_test_', dir=PROJECT / 'experiments')
        self.root = Path(self.temporary.name)
        self.input = self.root / 'source.npz'
        model = trimesh.creation.annulus(r_min=3., r_max=7., height=2., sections=128)
        np.savez_compressed(self.input, vertices=model.vertices, faces=model.faces)
        self.reference = {'input_sha256': digest(self.input), 'localization_frozen': True, 'location_source': 'generated_A', 'B_used_for_location': False, 'GT_used': False, 'origin_mm': [0., 0., 0.], 'axis': [0., 0., 1.], 'edit_segment_mm': [-1.2, 1.2], 'wall_segment_mm': [-1., 1.], 'source_to_mm': 1., 'input_role': 'existing_A'}
        self.reference_path = self.root / 'reference.json'
        self.reference_path.write_text(json.dumps(self.reference))

    def tearDown(self):
        self.temporary.cleanup()

    def args(self):
        return SimpleNamespace(operation='audit', input=self.input, reference=self.reference_path, output=self.root / 'candidate', b_fit=None, support=None)

    def test_reference_hash_mismatch_rejected(self):
        self.reference['input_sha256'] = 'wrong'
        with self.assertRaises(ValueError):
            validated_reference(self.reference, self.input)

    def test_b_or_gt_localization_rejected(self):
        for key in ['B_used_for_location', 'GT_used']:
            reference = dict(self.reference, **{key: True})
            with self.assertRaises(ValueError):
                validated_reference(reference, self.input)

    def test_audit_source_unchanged_and_output_not_overwritten(self):
        args = self.args()
        checksum = digest(self.input)
        self.assertEqual(run(args), 0)
        self.assertEqual(digest(self.input), checksum)
        result = json.loads((args.output / 'result.json').read_text())
        self.assertFalse(result['strict_reconstruction_accepted'])
        with self.assertRaises(ValueError):
            run(args)

    def test_audit_does_not_read_b(self):
        args = self.args()
        args.b_fit = self.root / 'does_not_exist_B.json'
        self.assertEqual(run(args), 2)
        result = json.loads((args.output / 'result.json').read_text())
        self.assertIn('A-only audit', result['reason'])

    def test_missing_hole_stops_before_B(self):
        model = trimesh.creation.box(extents=[12., 12., 3.])
        np.savez_compressed(self.input, vertices=model.vertices, faces=model.faces)
        self.reference['input_sha256'] = digest(self.input)
        self.reference_path.write_text(json.dumps(self.reference))
        args = self.args()
        args.operation = 'edit'
        args.b_fit = self.root / 'does_not_exist_B.json'
        self.assertEqual(run(args), 2)
        self.assertIn('No finite local opening', json.loads((args.output / 'result.json').read_text())['reason'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
