from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from common import HERE, digest, object_hash, read, save
import key_delivery_v1 as delivery
from portable_memory_v1 import PortableMemory


class EntryTests(unittest.TestCase):
    def test_new_initializer_freezes_policy_and_sources(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root = Path(directory)
            save(root / 'spec.json', dict(unchanged='base policy'))
            save(root / 'state.json', dict(transactions=[]))
            save(root / 'release.json', dict(files={}))
            with patch.object(delivery, 'initialize_authored', return_value=root):
                delivery.initialize_delivery(None)
            spec = read(root / 'spec.json')
            self.assertEqual(spec[delivery.POLICY], delivery.policy_binding())
            self.assertEqual(spec['unchanged'], 'base policy')
            self.assertEqual(read(root / 'state.json')['spec_hash'], object_hash(spec))
            for filename, checksum in read(root / 'release.json')['files'].items():
                self.assertEqual(digest(filename), checksum)

    def test_started_run_is_not_upgraded(self):
        with tempfile.TemporaryDirectory(dir=HERE) as directory:
            root = Path(directory)
            save(root / 'spec.json', {})
            save(root / 'state.json', dict(transactions=[dict(id=1)]))
            with patch.object(delivery, 'initialize_authored', return_value=root):
                with self.assertRaisesRegex(ValueError, 'New runs only'):
                    delivery.initialize_delivery(None)

    def test_delivery_runs_after_parent_completes_and_publishes(self):
        controller = delivery.Controller.__new__(delivery.Controller)
        controller.state = SimpleNamespace(data=dict(status='complete'), directory=HERE / 'runs/example',
            spec={delivery.POLICY: delivery.policy_binding()})
        order = []
        def parent(instance):
            order.append('parent_completed_and_published')
            return 'complete'
        def archive(*args, **kwargs):
            order.append('archive')
            return dict(verified_files=10, released_bytes=100)
        with patch.object(delivery.AuthoredController, 'live', parent), patch.object(delivery, 'compact', archive):
            self.assertEqual(controller.live(), 'complete')
        self.assertEqual(order, ['parent_completed_and_published', 'archive'])

    def test_pause_or_debug_keeps_workspaces(self):
        for status, debug in [('paused_transport_or_controller', False), ('complete', True)]:
            controller = delivery.Controller.__new__(delivery.Controller)
            controller.state = SimpleNamespace(data=dict(status=status),
                spec={delivery.POLICY: delivery.policy_binding(debug)})
            with patch.object(delivery.AuthoredController, 'live', return_value=status), patch.object(delivery, 'compact') as archive:
                controller.live()
                archive.assert_not_called()

    def test_controller_uses_portable_role_memory(self):
        controller = delivery.Controller.__new__(delivery.Controller)
        controller.memory_root = HERE / 'memory'
        self.assertIsInstance(controller.memory('mm'), PortableMemory)

    def test_confirmed_foreground_controller_inherits_delivery(self):
        from ops.confirmed_key_delivery_v1 import LiveController
        self.assertTrue(issubclass(LiveController, delivery.Controller))


if __name__ == '__main__':
    unittest.main()
