import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from common import object_hash
import workflow_efficiency_v1 as efficiency


class EncodingTests(unittest.TestCase):
    def test_exact_roundtrip_and_material_reduction(self):
        evidence = dict(checks=[dict(id=str(index), displacement_mm=index / 300, passed=False) for index in range(100)])
        body = dict(current=evidence, history=[evidence, evidence], reason='不能跳过碰撞检查', zero=0, empty=None)
        before = copy.deepcopy(body)
        packed = efficiency.pack(body)
        self.assertEqual(efficiency.unpack(packed), before)
        self.assertEqual(body, before)
        self.assertLess(len(efficiency.encode(packed)), len(efficiency.encode(body)) * .5)

    def test_unique_failures_and_strings_are_preserved(self):
        body = dict(result=dict(passed=False, collision_mm3=.013674505232403862),
            reasons=['x' * 2000, 'x' * 2000], code='raise ValueError("do not accept")', negative=-1e-18)
        self.assertEqual(efficiency.unpack(efficiency.pack(body)), body)

    def test_collisions_cycles_missing_refs_and_nan_fail_closed(self):
        with self.assertRaises(ValueError):
            efficiency.pack({efficiency.REFERENCE: 'user_content'})
        with self.assertRaises(ValueError):
            efficiency.pack(dict(value=float('nan')))
        for shared, error in (({'s0': {efficiency.REFERENCE: 's0'}}, ValueError), ({}, KeyError)):
            with self.assertRaises(error):
                efficiency.unpack(dict(format=efficiency.POLICY, snapshot={efficiency.REFERENCE: 's0'}, shared_values=shared))


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temporary.cleanup)
        self.state = SimpleNamespace(directory=Path(self.temporary.name),
            spec={efficiency.POLICY: dict(version=efficiency.POLICY, instructions_sha256=object_hash(efficiency.INSTRUCTIONS))},
            data=dict(transactions=[], attempts=[dict(id='repair_000')], regions=[], retrievals=[],
                diagnostics=[dict(id='own', status='completed'), dict(id='hidden', status='completed'), dict(id='running', status='running')]),
            scope=lambda: 'current')
        self.body = dict(stage='repair', stages=dict(repair=dict(id='repair_000', status='rejected')),
            current_attempt=dict(id='repair_000', stage='repair', status='rejected', artifact_hash='old'),
            diagnostics=[dict(id='own'), dict(id='running')], region_preflight_feedback=[dict(id='preflight_001')])

    def test_only_visible_typed_evidence_and_current_review_are_advertised(self):
        result = efficiency.readiness(self.state, 'assembly', self.body)
        self.assertEqual(result['forwarding_diagnostic_ids'], ['own'])
        self.assertEqual(result['rework_evidence_ids'], ['own', 'repair_000', 'running'])
        self.assertFalse(result['review']['available'])
        self.assertIsNone(result['review']['token'])
        self.assertFalse(result['own_memory_retrieved_current'])
        self.state.data['retrievals'].append(dict(role='assembly', kind='direct', scope='current'))
        self.body['current_attempt']['status'] = 'awaiting_review'
        result = efficiency.readiness(self.state, 'assembly', self.body)
        self.assertTrue(result['own_memory_retrieved_current'])
        self.assertEqual(result['review']['token'], 'old')
        self.state.data['retrievals'][0]['scope'] = 'stale'
        self.assertFalse(efficiency.readiness(self.state, 'assembly', self.body)['own_memory_retrieved_current'])

    def test_stale_approval_is_not_revalidated_or_mutated(self):
        self.state.data['regions'] = [dict(region_id='region_0', status='approved')]
        self.body['regions'] = copy.deepcopy(self.state.data['regions'])
        before = copy.deepcopy(self.state.data)
        with patch.object(efficiency.collaboration, 'validate_plan', side_effect=ValueError('stale')):
            result = efficiency.readiness(self.state, 'assembly', self.body)
        self.assertFalse(result['repair_approvals'][0]['current_contract'])
        self.assertEqual(self.state.data, before)

    def controller(self):
        class Parent:
            def snapshot(inner, role):
                return [dict(role='system', content='all original safety instructions'),
                    dict(role='user', content=[dict(type='input_text', text=json.dumps(self.body)),
                        dict(type='input_image', image_url='data:image/jpeg;base64,unchanged')])]

        class Controller(efficiency.EfficiencyMixin, Parent):
            pass

        controller = Controller()
        controller.state = self.state
        return controller

    def test_images_instructions_and_every_original_field_are_kept(self):
        controller = self.controller()
        messages = controller.snapshot('assembly')
        decoded = efficiency.unpack(json.loads(messages[1]['content'][0]['text']))
        decoded.pop('action_readiness')
        self.assertEqual(decoded, self.body)
        self.assertEqual(messages[1]['content'][1]['image_url'], 'data:image/jpeg;base64,unchanged')
        self.assertTrue(messages[0]['content'].startswith('all original safety instructions'))
        self.assertEqual(controller.snapshot('mm')[0]['content'], 'all original safety instructions')
        self.assertEqual(controller.snapshot('trellis')[0]['content'], 'all original safety instructions')

    def test_missing_binding_does_not_silently_upgrade_a_run(self):
        self.state.spec.clear()
        with self.assertRaises(ValueError):
            self.controller().snapshot('assembly')


if __name__ == '__main__':
    unittest.main()
