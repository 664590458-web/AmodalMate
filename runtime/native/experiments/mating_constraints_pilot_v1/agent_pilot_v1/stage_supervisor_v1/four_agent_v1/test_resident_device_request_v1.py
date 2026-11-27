import copy
import fcntl
import json
from pathlib import Path
import tempfile
import unittest

from common import digest
from resident_pool_host_v1 import requested_devices, requested_rows, reserve_requested


class RequestedDeviceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.request = dict(user_statement='Use GPU 4; preserve TRELLIS device 1.', shared_use_authorized=True,
            devices=dict(mm=dict(index='4', uuid='GPU-mm', minimum_free_mib=30720),
                trellis=dict(index='1', uuid='GPU-trellis', minimum_free_mib=24576)))
        self.rows = [dict(index='1', uuid='GPU-trellis', used=39000, total=81920, utilization=100),
            dict(index='4', uuid='GPU-mm', used=4433, total=40960, utilization=0)]

    def write_request(self, request=None):
        path = self.root / 'device_request.json'
        path.write_text(json.dumps(self.request if request is None else request))
        return dict(device_request_sha256=digest(path))

    def test_default_unchanged(self):
        self.assertIsNone(requested_devices(self.root, {}))

    def test_unsigned_or_changed_assignment_rejected(self):
        configured = self.write_request()
        with self.assertRaises(PermissionError):
            requested_devices(self.root, {})
        self.request['devices']['mm']['index'] = '3'
        self.write_request()
        with self.assertRaises(PermissionError):
            requested_devices(self.root, configured)

    def test_missing_authorization_rejected(self):
        self.request['shared_use_authorized'] = False
        with self.assertRaises(PermissionError):
            requested_devices(self.root, self.write_request())

    def test_duplicate_devices_rejected(self):
        self.request['devices']['trellis'] = copy.deepcopy(self.request['devices']['mm'])
        with self.assertRaises(ValueError):
            requested_devices(self.root, self.write_request())

    def test_uuid_and_memory_are_checked(self):
        request = requested_devices(self.root, self.write_request())
        self.assertEqual([row['index'] for row in requested_rows(self.rows, request)], ['4', '1'])
        rows = copy.deepcopy(self.rows)
        rows[1]['uuid'] = 'GPU-replaced'
        self.assertEqual(requested_rows(rows, request), [])
        rows = copy.deepcopy(self.rows)
        rows[1]['used'] = 20000
        self.assertEqual(requested_rows(rows, request), [])

    def test_authorized_shared_devices_retain_role_order(self):
        held = reserve_requested(self.rows, self.root / 'locks', self.request)
        try:
            self.assertEqual([row['index'] for row, stream in held], ['4', '1'])
        finally:
            for row, stream in held:
                stream.close()

    def test_second_lock_failure_releases_first(self):
        locks = self.root / 'locks'
        locks.mkdir()
        with (locks / 'GPU-trellis.lock').open('a') as blocker:
            fcntl.flock(blocker, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(reserve_requested(self.rows, locks, self.request), [])
            with (locks / 'GPU-mm.lock').open('a') as released:
                fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_no_fallback_to_other_cards(self):
        self.rows[1]['used'] = 20000
        self.rows.append(dict(index='0', uuid='GPU-unrequested', used=0, total=81920, utilization=0))
        self.assertEqual(reserve_requested(self.rows, self.root / 'locks', self.request), [])


if __name__ == '__main__':
    unittest.main()
