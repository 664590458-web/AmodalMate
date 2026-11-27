import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import trimesh

from common import HERE, ROLES, digest, object_hash, read, save, verify
from geometry_consistency_v1 import Controller, FrozenController, INSTRUCTIONS, POLICY, initialize_current, policy_binding
from state import State
from structure_guard import inspect_structure
import run_current


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        for role in ROLES:
            save(self.directory / 'memory' / role / 'catalog.json', dict(methods=[]))
        self.state = State.create(self.directory, dict(case_id='roundoff_fixture', intent='Preserve geometry.',
            attachment_type='spherical_socket_ball', generation_authorized=False, imports={},
            numerical=dict(length_tolerance_mm=.001, full_B_collision_mm3=1e-6)))
        save(self.directory / 'release.json', dict(files={str(HERE / 'runtime.py'): digest(HERE / 'runtime.py')},
            role_catalogs={role: digest(self.directory / 'memory' / role / 'catalog.json') for role in ROLES}))

    def enable(self):
        initialize_current(lambda: self.directory)
        self.state = State(self.directory)

    def test_new_run_freezes_policy_without_changing_numeric_limits(self):
        before = copy.deepcopy(self.state.spec)
        original_release = read(self.directory / 'release.json')
        self.enable()
        self.assertEqual(self.state.spec.pop(POLICY), policy_binding())
        self.assertEqual(self.state.spec, before)
        self.assertEqual(State(self.directory).data['spec_hash'], object_hash(State(self.directory).spec))
        release = read(self.directory / 'release.json')
        self.assertEqual(release['role_catalogs'], original_release['role_catalogs'])
        for filename, checksum in release['files'].items():
            self.assertEqual(digest(filename), checksum)
        self.assertIn(str(HERE / 'ops/launch_current.py'), release['files'])

    def test_all_roles_receive_policy_without_changing_snapshot_evidence(self):
        self.enable()
        for role in ROLES:
            with self.subTest(role=role):
                original = FrozenController(self.directory).snapshot(role)
                actual = Controller(self.directory).snapshot(role)
                self.assertEqual(actual[0]['content'], original[0]['content'] + '\n' + INSTRUCTIONS)
                self.assertEqual(actual[1:], original[1:])
        self.assertIn('not exactly zero', INSTRUCTIONS)
        self.assertIn('new plan approval', INSTRUCTIONS)
        self.assertIn('SHA256 hashes', INSTRUCTIONS)
        self.assertIn('protected image pixels', INSTRUCTIONS)

    def test_old_run_prompt_and_spec_are_unchanged(self):
        before = {name: digest(self.directory / name) for name in ('state.json', 'spec.json', 'release.json')}
        self.assertEqual(Controller(self.directory).snapshot('assembly'), FrozenController(self.directory).snapshot('assembly'))
        verify(self.directory, before)
        self.assertNotIn(POLICY, self.state.spec)

    def test_started_run_or_second_initialization_is_rejected(self):
        self.state.data['transactions'].append(dict(id=0, status='completed'))
        self.state.commit()
        before = digest(self.directory / 'spec.json')
        with self.assertRaisesRegex(ValueError, 'initialization-only'):
            self.enable()
        self.assertEqual(digest(self.directory / 'spec.json'), before)
        self.state.data['transactions'] = []
        self.state.commit()
        self.enable()
        with self.assertRaisesRegex(ValueError, 'initialization-only'):
            self.enable()

    def test_policy_drift_does_not_silently_change_prompt(self):
        self.enable()
        with patch('geometry_consistency_v1.INSTRUCTIONS', INSTRUCTIONS + 'different'):
            with self.assertRaisesRegex(ValueError, 'policy changed'):
                Controller(self.directory).snapshot('global')

    def test_execute_and_live_checks_are_inherited_without_overrides(self):
        self.assertIs(Controller.execute, FrozenController.execute)
        self.assertIs(Controller.live, FrozenController.live)

    def test_file_hashes_still_require_exact_equality(self):
        self.enable()
        source = self.directory / 'source.txt'
        source.write_text('0.5000000000000000\n')
        save(self.directory / 'release.json', dict(files={str(source): digest(source)}, role_catalogs={}))
        source.write_text('0.50000000000000000\n')
        with self.assertRaisesRegex(ValueError, 'Frozen runtime changed'):
            Controller(self.directory).live()

    def test_cli_initializes_both_kinds_with_default_policy(self):
        with patch.object(run_current, 'initialize_current') as initialize:
            run_current.main(['init', '--case', 'channel', '--revision', 'v15'])
            initialize.assert_called_once_with(run_current.initialize, 'channel', 'v15')
        with patch.object(run_current, 'initialize_current') as initialize:
            run_current.main(['init-new', '--preview', str(self.directory), '--gpu', '3', '--run-name', 'fixture_v1'])
            initialize.assert_called_once_with(run_current.initialize_approved, self.directory, '3', 'fixture_v1')

    def test_cli_status_never_calls_live(self):
        controller = Mock()
        controller.state = self.state
        with patch.object(run_current, 'Controller', return_value=controller), patch('builtins.print'):
            run_current.main(['status', '--run-name', 'fixture_v1', '--send'])
        controller.live.assert_not_called()


class GeometryBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.original = trimesh.creation.box(extents=[1., 1., 1.])
        self.contract = dict(failure_mode='pose_or_interface', evidence_ids=['fixture'],
            limits=dict(max_removed_mm3=0., max_added_mm3=0., max_surface_displacement_mm=0.),
            protected_features=[dict(kind='material', reason='Preserve central body.', max_changed_mm3=0.,
                volumes=[dict(type='box', bounds_mm=[[-.1, -.1, -.1], [.1, .1, .1]])])])

    def test_nonidentical_float_vertices_pass_existing_zero_edit_contract(self):
        after = self.original.copy()
        after.vertices = np.nextafter(np.asarray(after.vertices), np.zeros_like(after.vertices))
        self.assertFalse(np.array_equal(self.original.vertices, after.vertices))
        self.assertEqual(float(np.max(np.abs(after.vertices - self.original.vertices))), 5.551115123125783e-17)
        self.assertTrue(inspect_structure(self.original, after, self.contract)['passed'])

    def test_real_displacement_remains_rejected(self):
        after = self.original.copy()
        after.vertices += .001
        result = inspect_structure(self.original, after, self.contract)
        self.assertFalse(result['passed'])
        self.assertFalse(result['checks']['sampled_bidirectional_displacement'])

    def test_real_material_change_remains_rejected(self):
        for scale, check in ((.99, 'cumulative_removed'), (1.01, 'cumulative_added')):
            with self.subTest(scale=scale):
                after = self.original.copy()
                after.vertices *= scale
                result = inspect_structure(self.original, after, self.contract)
                self.assertFalse(result['passed'])
                self.assertFalse(result['checks'][check])


if __name__ == '__main__':
    unittest.main()
