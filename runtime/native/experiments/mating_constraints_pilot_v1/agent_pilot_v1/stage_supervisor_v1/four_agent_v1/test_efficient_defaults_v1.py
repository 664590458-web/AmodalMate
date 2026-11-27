import copy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from common import HERE, ROLES, digest, manifest, object_hash, read, save, verify
import efficient_defaults_v1 as defaults
from geometry_consistency_v1 import Controller as GeometryController, POLICY as GEOMETRY_POLICY
from runtime import Backend as FrozenBackend, Controller as FrozenController
from state import State
from workflow_efficiency_v1 import POLICY, unpack
import run_efficient_v1 as entry
from ops import launch_efficient_v1 as launcher
import test_geometry_consistency_v1 as fixtures


class DefaultPolicyTests(unittest.TestCase):
    setUp = fixtures.PolicyTests.setUp

    def enable(self):
        defaults.initialize_efficient(lambda: self.directory)
        self.state = State(self.directory)

    def test_only_policy_bindings_change_and_all_files_are_frozen(self):
        original_spec = copy.deepcopy(self.state.spec)
        original_state = copy.deepcopy(self.state.data)
        self.enable()
        spec = copy.deepcopy(self.state.spec)
        for name in (GEOMETRY_POLICY, POLICY, defaults.ENTRY_POLICY, defaults.PREPARATION_POLICY):
            self.assertIn(name, spec)
            spec.pop(name)
        self.assertEqual(spec, original_spec)
        changed = copy.deepcopy(self.state.data)
        changed['spec_hash'] = original_state['spec_hash']
        self.assertEqual(changed, original_state)
        self.assertEqual(self.state.data['spec_hash'], object_hash(self.state.spec))
        release = read(self.directory / 'release.json')
        for path, checksum in release['files'].items():
            self.assertEqual(digest(path), checksum)
        for name in ('workflow_efficiency_v1.py', 'run_efficient_v1.py', 'ops/launch_efficient_v1.py',
                'geometry_preparation_v1.py', 'inspection_worker_v1.py', 'preparation_backend_v1.py',
                'protocols/geometry_preparation_v1.md'):
            self.assertIn(str(HERE / name), release['files'])

    def test_old_custom_or_partial_policy_run_is_not_upgraded(self):
        for name in (GEOMETRY_POLICY, POLICY, defaults.ENTRY_POLICY, defaults.PREPARATION_POLICY):
            with self.subTest(name=name):
                self.state.spec[name] = dict(unrelated='old')
                save(self.directory / 'spec.json', self.state.spec)
                self.state.data['spec_hash'] = object_hash(self.state.spec)
                self.state.commit()
                before = manifest(self.directory)
                with self.assertRaisesRegex(ValueError, 'Initialization-only'):
                    self.enable()
                verify(self.directory, before)
                self.state.spec.pop(name)
                save(self.directory / 'spec.json', self.state.spec)
                self.state.data['spec_hash'] = object_hash(self.state.spec)
                self.state.commit()
        before = manifest(self.directory)
        with self.assertRaisesRegex(ValueError, 'historical/custom'):
            defaults.Controller(self.directory)
        verify(self.directory, before)

    def test_started_run_is_rejected_without_writes(self):
        self.state.data['transactions'].append(dict(id=0, status='completed'))
        self.state.commit()
        before = manifest(self.directory)
        with self.assertRaisesRegex(ValueError, 'initialization-only'):
            self.enable()
        verify(self.directory, before)

    def test_second_initialization_and_binding_drift_are_rejected(self):
        self.enable()
        before = manifest(self.directory)
        with self.assertRaises(ValueError):
            self.enable()
        verify(self.directory, before)
        with patch.object(defaults, 'INSTRUCTIONS', defaults.INSTRUCTIONS + 'changed'):
            with self.assertRaisesRegex(ValueError, 'historical/custom'):
                defaults.Controller(self.directory)

    def test_role_snapshots_preserve_fields_images_and_generation_inputs(self):
        self.enable()
        controller = defaults.Controller(self.directory)
        original_controller = GeometryController(self.directory)
        for role in ROLES:
            with self.subTest(role=role):
                original = original_controller.snapshot(role)
                actual = controller.snapshot(role)
                if role in ('mm', 'trellis'):
                    self.assertEqual(actual, original)
                else:
                    decoded = unpack(json.loads(actual[1]['content'][0]['text']))
                    decoded.pop('action_readiness')
                    self.assertEqual(decoded, json.loads(original[1]['content'][0]['text']))
                    self.assertEqual(actual[1]['content'][1:], original[1]['content'][1:])
                    self.assertTrue(actual[0]['content'].startswith(original[0]['content']))

    def test_original_execution_live_and_upstream_generation_remain_available(self):
        self.enable()
        controller = defaults.Controller(self.directory)
        self.assertIs(defaults.Controller.execute, FrozenController.execute)
        self.assertIs(defaults.Controller.live, FrozenController.live)
        for role, stage in (('mm', 'mm'), ('trellis', 'trellis'), ('assembly', 'assembly')):
            arguments = dict(stage=stage, operation='novel', code='proposal')
            with patch.object(FrozenController, 'execute', side_effect=ValueError('original checks')) as execute:
                with self.assertRaisesRegex(ValueError, 'original checks'):
                    controller.execute(role, 'execute_stage', arguments)
                execute.assert_called_once_with(role, 'execute_stage', arguments)

    def test_new_run_uses_bound_preparation_backend(self):
        self.enable()
        controller = defaults.Controller(self.directory)
        self.assertIs(type(controller.backend), defaults.PreparationBackend)
        self.assertIs(controller.backend.state, controller.state)
        self.assertEqual(self.state.spec[defaults.PREPARATION_POLICY], defaults.preparation_binding())

    def test_entry_without_preparation_binding_retains_original_backend_without_writes(self):
        self.enable()
        self.state.spec.pop(defaults.PREPARATION_POLICY)
        save(self.directory / 'spec.json', self.state.spec)
        self.state.data['spec_hash'] = object_hash(self.state.spec)
        self.state.commit()
        before = manifest(self.directory)
        controller = defaults.Controller(self.directory)
        self.assertIs(type(controller.backend), FrozenBackend)
        self.assertNotIn(defaults.PREPARATION_POLICY, controller.state.spec)
        verify(self.directory, before)

    def test_invalid_preparation_binding_is_rejected_without_writes(self):
        self.enable()
        for binding in (None, {}, dict(version='stale')):
            with self.subTest(binding=binding):
                self.state.spec[defaults.PREPARATION_POLICY] = binding
                save(self.directory / 'spec.json', self.state.spec)
                self.state.data['spec_hash'] = object_hash(self.state.spec)
                self.state.commit()
                before = manifest(self.directory)
                with self.assertRaisesRegex(ValueError, 'preparation policy changed'):
                    defaults.Controller(self.directory)
                verify(self.directory, before)

    def test_preparation_source_drift_is_still_rejected_by_original_release_check(self):
        self.enable()
        release = read(self.directory / 'release.json')
        for name in ('geometry_preparation_v1.py', 'inspection_worker_v1.py', 'preparation_backend_v1.py'):
            with self.subTest(name=name):
                changed = copy.deepcopy(release)
                changed['files'][str(HERE / name)] = 'not-the-frozen-checksum'
                save(self.directory / 'release.json', changed)
                with self.assertRaisesRegex(ValueError, 'Frozen runtime changed'):
                    defaults.Controller(self.directory).live()


class EntryTests(unittest.TestCase):
    def test_new_preview_and_regression_initialization_use_the_bundle(self):
        with patch.object(entry, 'initialize_efficient') as initialize:
            entry.main(['init-new', '--preview', '/fixture', '--gpu', '3', '--run-name', 'example_v1'])
            initialize.assert_called_once_with(entry.initialize_approved, Path('/fixture'), '3', 'example_v1')
        with patch.object(entry, 'initialize_efficient') as initialize:
            entry.main(['init', '--case', 'ball', '--revision', 'v8'])
            initialize.assert_called_once_with(entry.initialize, 'ball', 'v8')

    def test_status_and_unsent_run_are_read_only_even_for_historical_runs(self):
        state = Mock(data=dict(status='complete', pending=None))
        for arguments in (['status', '--send'], ['run']):
            with patch.object(entry, 'State', return_value=state), patch.object(entry, 'Controller') as controller, patch('builtins.print'):
                entry.main([*arguments, '--run-name', 'old_case_v1'])
                controller.assert_not_called()

    def test_explicit_send_uses_new_controller_under_lock(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            root = Path(temporary)
            (root / 'runs/example_v1').mkdir(parents=True)
            with patch.object(entry, 'HERE', root), patch.object(entry, 'Controller') as controller, patch('builtins.print'):
                entry.main(['run', '--run-name', 'example_v1', '--send'])
                controller.assert_called_once_with(root / 'runs/example_v1')
                controller.return_value.live.assert_called_once_with()

    def test_launcher_preserves_dependency_environment_and_arguments(self):
        environment = dict(PYTHONPATH='fixture')
        arguments = ['status', '--run-name', 'example_v1']
        with patch.object(launcher, 'prepare_dependencies', return_value=(environment, {})), patch.object(launcher.os, 'execve') as execute:
            launcher.main(arguments)
            execute.assert_called_once_with(launcher.CPU,
                [launcher.CPU, '-B', str(launcher.ROOT / 'run_efficient_v1.py'), *arguments], environment)


if __name__ == '__main__':
    unittest.main()
