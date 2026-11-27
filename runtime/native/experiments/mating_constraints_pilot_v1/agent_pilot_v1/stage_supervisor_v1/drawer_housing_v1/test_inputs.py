import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RUN = HERE / 'runs/upstream_v1'


class HousingInputTests(unittest.TestCase):
    def test_approved_mask_and_pixels(self):
        source = HERE.parents[2] / 'next_assembly_preview_v1/drawer_candidate/housing_mask_proposal_v1'
        mask = np.asarray(Image.open(RUN / 'input_A/occluder_mask.png')) >= 128
        self.assertEqual(int(mask.sum()), 185 * 185)
        expected = np.asarray(Image.open(source / 'housing_occluded_proposal.png'))
        self.assertTrue(np.array_equal(np.asarray(Image.open(RUN / 'input_A/A_occluded.png')), expected))
        white = np.asarray(Image.open(RUN / 'input_A/A_visible_white.png'))
        self.assertTrue(np.array_equal(white[~mask], expected[~mask]))
        self.assertTrue((white[mask] == 255).all())

    def test_role_swap_and_gt_separation(self):
        approval = json.loads((HERE / 'approval.json').read_text())
        self.assertEqual(approval['pipeline_A'], 'occluded_original_B_housing')
        self.assertEqual(approval['pipeline_B'], 'complete_original_A_drawer')
        metadata = json.loads((RUN / 'inputs.json').read_text())
        self.assertFalse(metadata['GT_copied'])
        self.assertFalse(any(path.name.startswith('B_') for path in (RUN / 'input_A').iterdir()))
        self.assertFalse(any('true' in path.name or 'ground_truth' in path.name for path in RUN.rglob('*')))
        camera = json.loads((RUN / 'input_A/camera.json').read_text())
        self.assertEqual(set(camera), {'span_mm', 'resolution', 'projection'})

    def test_input_hashes_and_previous_proposals(self):
        metadata = json.loads((RUN / 'inputs.json').read_text())
        for side in ('A', 'B'):
            for name, checksum in metadata[side].items():
                self.assertEqual(hashlib.sha256((RUN / ('input_' + side) / name).read_bytes()).hexdigest(), checksum)
        for filename, checksum in json.loads((HERE / 'protected_preview.json').read_text()).items():
            self.assertEqual(hashlib.sha256(Path(filename).read_bytes()).hexdigest(), checksum)

    def test_cavity_contract_and_progress_policy(self):
        contract = json.loads((RUN / 'contract.json').read_text())
        self.assertEqual(contract['attachment_type'], 'rectangular_containment')
        self.assertEqual(contract['phase'], 'upstream_only_not_assembly')
        self.assertFalse(contract['whole_task_success'])
        self.assertFalse(contract['GT_for_prediction'])
        self.assertFalse(contract['B_mutable'])
        self.assertIsNone(contract['max_known_tokens'])
        self.assertIsNone(contract['max_total_attempts'])
        self.assertEqual([row['id'] for row in contract['stages']], ['mm', 'trellis', 'cleanup', 'scale', 'solid'])


if __name__ == '__main__':
    unittest.main()
