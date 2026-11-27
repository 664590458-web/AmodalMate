import unittest

import numpy as np
import trimesh
from regions import change_check, mesh_from, region_solid, solid, validate_proposal


class RegionTests(unittest.TestCase):
    def proposal(self, bounds=None):
        return dict(coordinate_frame='A_native_mm', model_hash='current',
            volumes=[dict(type='box', bounds_mm=bounds or [[-6, -6, -6], [6, 6, 6]])],
            reason='Measured cavity and backing require a three dimensional repair volume', evidence_ids=['candidate'])

    def approved(self, bounds=None):
        result = validate_proposal(self.proposal(bounds), 'current', {'candidate'})
        result['status'] = 'approved'
        return result

    def test_over_five_percent_not_rejected(self):
        original = trimesh.creation.box(extents=[10, 10, 10])
        cutter = trimesh.creation.box(extents=[4, 4, 4])
        modified = mesh_from(solid(original) - solid(cutter))
        result = change_check(original, modified, self.approved(), 'current')
        self.assertTrue(result['passed'])
        self.assertGreater(result['changed_fraction'], .05)
        self.assertFalse(result['legacy_5_percent_would_pass'])

    def test_outside_requests_revision_and_expansion_works(self):
        original = trimesh.creation.box(extents=[10, 10, 10])
        cutter = trimesh.creation.box(extents=[2, 2, 2])
        cutter.apply_translation([4, 0, 0])
        modified = mesh_from(solid(original) - solid(cutter))
        result = change_check(original, modified, self.approved([[-1, -1, -1], [1, 1, 1]]), 'current')
        self.assertFalse(result['passed'])
        self.assertEqual(result['next_action'], 'revise_region_or_operation')
        self.assertTrue(change_check(original, modified, self.approved(), 'current')['passed'])

    def test_addition_requires_volume_not_only_faces(self):
        original = trimesh.creation.box(extents=[10, 10, 10])
        addition = trimesh.creation.box(extents=[2, 2, 2])
        addition.apply_translation([5, 0, 0])
        modified = mesh_from(solid(original) + solid(addition))
        self.assertFalse(change_check(original, modified, self.approved([[-5, -5, -5], [5, 5, 5]]), 'current')['passed'])
        self.assertTrue(change_check(original, modified, self.approved(), 'current')['passed'])

    def test_stale_unapproved_invalid_regions_and_meshes(self):
        mesh = trimesh.creation.box()
        with self.assertRaises(ValueError):
            change_check(mesh, mesh, self.approved(), 'stale')
        with self.assertRaises(ValueError):
            change_check(mesh, mesh, self.proposal(), 'current')
        proposal = self.proposal(); proposal['coordinate_frame'] = 'image_pixels'
        with self.assertRaises(ValueError):
            validate_proposal(proposal, 'current', {'candidate'})
        proposal = self.proposal(); proposal['volumes'][0]['bounds_mm'][0][0] = float('nan')
        with self.assertRaises(ValueError):
            validate_proposal(proposal, 'current', {'candidate'})
        mesh.update_faces(np.arange(len(mesh.faces) - 1))
        with self.assertRaises(ValueError):
            change_check(mesh, mesh, self.approved(), 'current')

    def test_uniform_rescale_is_rejected_even_inside_region(self):
        original = trimesh.creation.box()
        enlarged = original.copy()
        enlarged.apply_scale(1.1)
        with self.assertRaises(ValueError):
            change_check(original, enlarged, self.approved(), 'current')
        enlarged.faces = enlarged.faces[::-1]
        with self.assertRaises(ValueError):
            change_check(original, enlarged, self.approved(), 'current')


if __name__ == '__main__':
    unittest.main()
