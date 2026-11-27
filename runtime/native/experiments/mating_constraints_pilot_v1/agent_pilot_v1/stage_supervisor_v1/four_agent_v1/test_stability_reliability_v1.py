import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from common import HERE, digest, object_hash, read, save
with patch.object(sys, 'path', list(sys.path)):
    import stability_reliability_v1 as policy
    import stability_media_v1 as media
    import stability_mm_colors_v1 as colors
    import stability_preflight_v1 as preflight
    import test_body_repair_guidance_v1 as body_fixture
    import test_mm_geometry_reasoning as mm_fixture
    import test_deferred_validation_recovery_v1 as deferred_fixture
from tools.geometry_primitives import polygon_mask


def multicolor_rectangle():
    proposal, values = mm_fixture.rectangle()
    observed, mask, visible, baseline = values
    for index in range(9):
        left, top = 40 + index % 3 * 20, 60 + index // 3 * 20
        width = 5 if index == 8 else 10
        primitive = dict(id='patch_' + str(index), kind='polygon',
            vertices=[[left, top], [left + width, top], [left + width, top + width], [left, top + width]],
            color=[30 + index, 50 + index * 2, 70 + index * 3])
        proposal['primitives'].append(primitive)
        region = polygon_mask(mask.shape, primitive['vertices'])
        observed[region] = primitive['color']
        baseline[region] = primitive['color']
    return proposal, values


class ColorTests(unittest.TestCase):
    def test_observed_non_top8_colors_receive_full_original_validation(self):
        proposal, values = multicolor_rectangle()
        with self.assertRaisesRegex(ValueError, 'Primitive color'):
            colors.BASE_RENDER(proposal, values[0], values[2])
        with colors.scope():
            result, candidate = colors.geometry.evaluate(proposal, values)
        self.assertTrue(result['applicable'], result)
        self.assertEqual(len(result['per_color']), 10)
        self.assertTrue(all(row['iou'] == 1 for row in result['per_color']))
        np.testing.assert_array_equal(candidate[~values[1]], values[0][~values[1]])
        self.assertFalse(result['hidden_shape_proven'])

    def test_extra_color_wrong_geometry_still_fails(self):
        proposal, values = multicolor_rectangle()
        proposal['primitives'][-1]['vertices'][1][0] += 6
        proposal['primitives'][-1]['vertices'][2][0] += 6
        with colors.scope():
            result, unused = colors.geometry.evaluate(proposal, values)
        self.assertFalse(result['applicable'])
        self.assertFalse(result['checks']['per_color_fit'])

    def test_unknown_and_sparse_colors_rejected(self):
        for count in (0, 19):
            proposal, values = mm_fixture.rectangle()
            proposal['primitives'][0]['color'] = [1, 2, 3]
            values[0][40, 40:40 + count] = [1, 2, 3]
            with patch.object(colors, 'BASE_COLORS', return_value=(np.array([[160, 90, 30]]), np.array([5000]))):
                with self.assertRaisesRegex(ValueError, 'Primitive color'):
                    colors.render(proposal, values[0], values[2])

    def test_whole_mask_removal_and_legacy_contract_unchanged(self):
        proposal, values = mm_fixture.rectangle()
        values[3][20:30, 200:230] = [17, 34, 51]
        with colors.scope():
            result, candidate = colors.geometry.evaluate(proposal, values)
            self.assertIn('3..32', colors.geometry.capability_contract()['observed_palette'])
        self.assertTrue(result['applicable'])
        self.assertTrue((candidate[20:30, 200:230] == 255).all())
        self.assertIs(colors.geometry.render, colors.BASE_RENDER)


class MediaTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.image = self.root / 'diagnostics/diagnostic_000/sandbox/work/view.png'
        self.image.parent.mkdir(parents=True)
        Image.new('RGB', (12, 12), 'blue').save(self.image)
        self.diagnostic = dict(id='diagnostic_000', owner='assembly', status='completed', scope='current', B_available=True,
            findings={'media': ['/work/view.png']}, artifact_files={'work/view.png': digest(self.image)},
            historical_attempts=[{'id': 'assembly_000', 'original_status': 'invalidated'}])
        self.state = SimpleNamespace(directory=self.root, scope=lambda: 'current', next_stage=lambda: 'assembly',
            latest=lambda stage: {'status': 'accepted'} if stage == 'solid' else None,
            data=dict(handoffs={'trellis': True}, diagnostics=[self.diagnostic]))

    def test_owner_and_authorized_global_receive_real_images_with_historical_label(self):
        for role in ('assembly', 'global'):
            messages = [{}, {'content': []}]
            media.append_images(messages, self.state, role)
            self.assertEqual(messages[1]['content'][-1]['type'], 'input_image')
            self.assertIn('invalidated', messages[1]['content'][0]['text'])
        self.assertEqual(media.diagnostic_images(self.state, 'mm'), [])
        self.assertEqual(media.diagnostic_images(self.state, 'trellis'), [])

    def test_stale_hash_scope_b_permission_and_symlinks_are_blocked(self):
        for change in ('hash', 'scope', 'permission', 'symlink'):
            with self.subTest(change=change):
                saved = copy.deepcopy(self.diagnostic)
                if change == 'hash':
                    self.diagnostic['artifact_files']['work/view.png'] = 'bad'
                elif change == 'scope':
                    self.diagnostic['scope'] = 'obsolete'
                elif change == 'permission':
                    self.state.data['handoffs'] = {}
                else:
                    original = self.image.with_name('real.png')
                    self.image.rename(original)
                    self.image.symlink_to(original)
                self.assertEqual(media.diagnostic_images(self.state, 'assembly'), [])
                self.diagnostic.clear()
                self.diagnostic.update(saved)
                self.state.data['handoffs'] = {'trellis': True}

    def test_paths_and_cardinality_are_bounded(self):
        self.diagnostic['findings']['media'] = ['/work/../../secret.png', '/secret.png', str(self.image)]
        self.assertEqual(media.diagnostic_images(self.state, 'assembly'), [])
        self.diagnostic['findings']['media'] = ['/work/view.png'] * 20
        self.assertEqual(len(media.diagnostic_images(self.state, 'assembly')), 1)


class CacheTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = self.root / 'run'
        save(self.run / 'spec.json', {'policy': 'frozen'})
        for name in ('outputs/solid_repair_final/raw.npz', 'outputs/stage_repair/repaired.npz',
                'outputs/scale_then_axis_v1/observation/scale_only.json', 'outputs/agent_frozen/candidates.json', 'inputs/B_full.ply'):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('fixture')
        self.calls = 0

    def fake(self, root, proposals, definition, code, directory, **kwargs):
        self.calls += 1
        save(directory / 'report.json', dict(passed=True, geometry_acceptance=False, execution_count=2))

    def invoke(self, code='original', definition=None, poses=None):
        with patch.object(preflight, 'BASE_PREFLIGHT', self.fake):
            preflight.cached_preflight(self.root, poses or [{'pose': 1}], definition or {'requirement': 1},
                code, self.root / 'preflight', self.run)
        return read(self.root / 'preflight/report.json')

    def test_hit_reuses_program_check_only(self):
        self.assertFalse(self.invoke()['cache_hit'])
        warm = self.invoke()
        self.assertTrue(warm['cache_hit'])
        self.assertFalse(warm['geometry_acceptance'])
        self.assertTrue(warm['current_assembly_acceptance_still_required'])
        self.assertEqual(self.calls, 1)

    def test_all_input_code_pose_definition_spec_and_validator_changes_miss(self):
        self.invoke()
        self.assertFalse(self.invoke(code='changed')['cache_hit'])
        self.assertFalse(self.invoke(definition={'requirement': 2})['cache_hit'])
        self.assertFalse(self.invoke(poses=[{'pose': 2}])['cache_hit'])
        for path in [self.run / 'spec.json', self.root / 'inputs/B_full.ply', self.root / 'outputs/stage_repair/repaired.npz']:
            path.write_text(path.read_text() + ' ')
            self.assertFalse(self.invoke()['cache_hit'])
        with patch.object(preflight.reuse.compute, 'policy_binding', return_value={'changed': True}):
            self.assertFalse(self.invoke()['cache_hit'])

    def test_corrupt_cache_and_failure_never_become_success(self):
        self.invoke()
        entry = next((self.run / 'attempts/.acceptance_preflight_cache').glob('*.json'))
        entry.write_text('{broken')
        self.assertFalse(self.invoke()['cache_hit'])
        with patch.object(preflight, 'BASE_PREFLIGHT', side_effect=ValueError('not frame invariant')):
            with self.assertRaisesRegex(ValueError, 'not frame invariant'):
                preflight.cached_preflight(self.root, [], {}, 'failure', self.root / 'failed', self.run)
        self.assertEqual(len(list((self.run / 'attempts/.acceptance_preflight_cache').glob('*.json'))), 1)

    def test_optional_cache_failure_does_not_reject_valid_preflight(self):
        original_save = preflight.save

        def failing_cache_save(path, value):
            if path.parent.name == '.acceptance_preflight_cache':
                raise OSError('cache quota')
            original_save(path, value)

        with patch.object(preflight, 'save', failing_cache_save):
            report = self.invoke()
        self.assertTrue(report['passed'])
        self.assertIn('cache quota', report['cache_write_error'])
        self.assertEqual(len(list((self.run / 'attempts/.acceptance_preflight_cache').glob('*.json'))), 0)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.fixture = body_fixture.BodyReviewTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_new_run_freezes_extension_and_keeps_old_policies(self):
        old_binding = policy.initialize_repair_tools.__globals__['policy_binding']()
        policy.initialize_stability(lambda: self.fixture.directory)
        controller = policy.Controller(self.fixture.directory)
        self.assertIsInstance(controller.backend, policy.BackendMixin)
        self.assertEqual(policy.initialize_repair_tools.__globals__['policy_binding'](), old_binding)
        for role in ('mm', 'trellis', 'assembly', 'global'):
            messages = controller.snapshot(role)
            self.assertIn('whole-occlusion replacement', messages[0]['content'])
            self.assertNotIn('local_geometry_contract', str(messages))
        release = read(self.fixture.directory / 'release.json')
        for name in policy.FILES:
            self.assertEqual(release['files'][str(HERE / name)], digest(HERE / name))

    def test_frozen_old_run_rejected_without_mutation(self):
        self.fixture.enable()
        before = digest(self.fixture.directory / 'spec.json')
        with self.assertRaises(ValueError):
            policy.Controller(self.fixture.directory)
        self.assertEqual(before, digest(self.fixture.directory / 'spec.json'))

    def test_assembly_dispatch_composes_with_existing_reliability_worker(self):
        import execution_reliability_v1 as reliability
        policy.initialize_stability(lambda: self.fixture.directory)
        controller = policy.Controller(self.fixture.directory)
        root = self.fixture.directory / 'attempts/assembly_000/workspace/cases/fixture'
        root.mkdir(parents=True)
        job = root / 'job.json'

        def delegate(backend, workspace, settings, name='worker'):
            save(job, settings)
            return policy.subprocess.run(['python', '-B', str(HERE / 'acceptance_reuse_worker_v1.py'), '--job', str(job)])

        with patch.object(reliability.RoundoffBackend, 'run_worker', delegate), \
                patch.object(policy.subprocess, 'run', return_value=7) as launch:
            self.assertEqual(controller.backend.run_worker(root, dict(stage='assembly')), 7)
        self.assertEqual(Path(launch.call_args.args[0][2]).name, 'stability_worker_v1.py')
        settings = read(job)
        self.assertEqual(settings['stability_original_worker'], 'reliability_worker_v1.py')
        self.assertEqual(settings[policy.POLICY], policy.policy_binding())
        self.assertEqual(settings[reliability.POLICY], reliability.policy_binding())


class WorkerTests(unittest.TestCase):
    def test_actual_mm_worker_and_independent_inspection_keep_legacy_rendering(self):
        fixture = mm_fixture.ReasoningTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        controller, source, unused = fixture.fixture()
        state = controller.state
        state.spec[policy.POLICY] = policy.policy_binding()
        save(state.directory / 'spec.json', state.spec)
        state.data['spec_hash'] = object_hash(state.spec)
        state.commit()
        controller.backend.__class__ = type('StabilityTestBackend', (policy.BackendMixin, controller.backend.__class__), {})
        proposal, unused = mm_fixture.rectangle()
        result = fixture.correct(controller, source, proposal)
        attempt = state.latest('mm')
        self.assertTrue(result['hard_pass'], attempt['receipt'])
        self.assertEqual(attempt['status'], 'awaiting_review')
        root = controller.backend.root(attempt)
        for name in ('worker_job.json', 'inspection_job.json'):
            job = read(root.parents[2] / name)
            self.assertEqual(job[policy.POLICY], policy.policy_binding())
            self.assertEqual(job['stability_original_worker'], 'stage_worker.py')
        self.assertFalse((root / 'geometry_reasoning_inputs/inputs/B_full.ply').exists())


class DeferredTests(deferred_fixture.RecoveryTests):
    def test_mixin_routes_through_existing_advice_and_keeps_global_approval(self):
        class OrdinaryController:
            def execute(self, role, action, args):
                return dict(role=role, action=action, args=args)
        class Controller(policy.StabilityMixin, OrdinaryController):
            pass
        controller = object.__new__(Controller)
        controller.state = self.state
        result = controller.execute('assembly', 'return_advice', dict(advice='Actual checks verified.',
            evidence_ids=['assembly_003'], deferred_validation=self.payload()))
        self.assertTrue(result['deferred_validation']['global_approval_required'])
        self.assertNotIn('deferred_validation', result['args'])
        self.assertEqual(self.state.data['status'], 'active')


if __name__ == '__main__':
    unittest.main()
