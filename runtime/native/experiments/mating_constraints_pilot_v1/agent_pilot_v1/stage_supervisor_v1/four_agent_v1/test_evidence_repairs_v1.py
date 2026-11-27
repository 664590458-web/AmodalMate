import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

from common import HERE, digest, read, save
import evidence_delivery_repair_v1 as media
import preflight_evidence_repair_v1 as audit
import stream_failure_repair_v1 as stream
from reliable_transport_v1 import RequestUnavailable
from test_execution_reliability_v1 import Response, parse


class MediaTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE / 'reports')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.state = SimpleNamespace(directory=self.root, spec=dict(case_id='case'),
            data=dict(diagnostics=[], pending={}, consultation=None), scope=lambda: 'current',
            latest=lambda stage: None, next_stage=lambda: 'candidates')
        save(self.root / 'inputs.json', dict(B={'B_full.ply': 'immutable'}))

    def diagnostic(self, identity, names, partner=False, owner='trellis', scope='current'):
        root = self.root / 'diagnostics' / identity / 'sandbox'
        if partner:
            root = self.root / 'diagnostics' / identity / 'workspace/cases/case'
        hashes, declared = {}, []
        for name in names:
            relative = ('B_inspection/' if partner else 'work/') + name
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (16, 16), 'blue').save(path)
            hashes[relative] = digest(path)
            declared.append(str(path) if partner else '/work/' + name)
        record = dict(id=identity, owner=owner, status='completed', scope=scope, B_available=partner,
            findings=dict(media=declared), artifact_files=hashes)
        if partner:
            record.update(root=str(root), dependency_artifacts=hashes, dependency_basis=dict(
                kind='trusted_B_local_inspection', B_files={'B_full.ply': 'immutable'}))
        self.state.data['diagnostics'].append(record)
        return record

    def test_multiple_cited_groups_are_attached_not_only_latest(self):
        self.diagnostic('diagnostic_002', ['sections.png', 'mm_reference.png'])
        self.diagnostic('diagnostic_003', ['reference_0.png', 'reference_1.png', 'reference_2.png'])
        self.diagnostic('diagnostic_004', ['layer_continuity.png'])
        self.state.data['pending'] = dict(evidence_ids=['diagnostic_002', 'diagnostic_003', 'diagnostic_004'])
        images, receipt = media.collect(self.state, 'trellis')
        self.assertEqual(len(images), 6)
        self.assertEqual(receipt['requested_current_missing'], [])
        self.assertFalse(receipt['new_experiment_progress'])

    def test_corrupt_newest_does_not_hide_valid_older_image(self):
        self.diagnostic('diagnostic_001', ['older.png'])
        recent = self.diagnostic('diagnostic_002', ['bad.png'])
        recent['artifact_files']['work/bad.png'] = 'tampered'
        images, receipt = media.collect(self.state, 'trellis')
        self.assertEqual([row['path'].name for row in images], ['older.png'])
        self.assertEqual(receipt['errors'][0]['reason'], 'artifact_hash_mismatch')

    def test_bound_native_b_view_survives_scope_change_only_for_authorized_roles(self):
        self.diagnostic('diagnostic_000', ['mesh_views.jpg'], partner=True, owner='assembly', scope='older')
        with patch.object(media, 'b_available', return_value=True):
            self.assertEqual(len(media.collect(self.state, 'assembly')[0]), 1)
            self.assertEqual(len(media.collect(self.state, 'global')[0]), 1)
            self.assertEqual(media.collect(self.state, 'mm')[0], [])
            self.assertEqual(media.collect(self.state, 'trellis')[0], [])
        save(self.root / 'inputs.json', dict(B={'B_full.ply': 'changed'}))
        with patch.object(media, 'b_available', return_value=True):
            self.assertEqual(media.collect(self.state, 'assembly')[0], [])

    def test_paths_stale_scope_and_uncited_global_are_denied(self):
        record = self.diagnostic('diagnostic_001', ['valid.png'])
        self.assertEqual(media.collect(self.state, 'global')[0], [])
        record['scope'] = 'stale'
        self.assertEqual(media.collect(self.state, 'trellis')[0], [])
        record['scope'] = 'current'
        for path in ('/etc/passwd.png', '/work/../../private.png'):
            record['findings']['media'] = [path]
            self.assertEqual(media.collect(self.state, 'trellis')[0], [])
        record['findings']['media'] = None
        self.assertEqual(media.collect(self.state, 'trellis')[0], [])


class PreflightTests(unittest.TestCase):
    def test_failed_frames_retain_small_actual_evidence_without_loosening(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'reports') as temporary:
            root = Path(temporary)
            mesh = trimesh.creation.box()
            values = iter((.1, .2))
            def runner(code, inputs, sandbox):
                request = read(inputs / 'request.json')
                numeric = next(values)
                return dict(measurements=[dict(case_id=row['id'], values=dict(center=dict(
                    value=numeric, A_faces=[0], B_faces=[0]))) for row in request['cases']])
            contract = dict(parameters={}, requirements=[dict(id='center', unit='mm', min=0, max=1)])
            pose = dict(A_to_B_R=np.eye(3).tolist(), A_to_B_t_mm=[0, 0, 0])
            with patch('adapters.load_A', return_value=(mesh, None)), patch.object(audit.reuse.trimesh, 'load', return_value=mesh):
                with self.assertRaisesRegex(ValueError, 'frame invariant'):
                    audit.preflight(root, [pose], contract, 'pass', root / 'audit', runner=runner)
            report = read(root / 'audit/report.json')
            self.assertFalse(report['passed'])
            self.assertFalse(report['geometry_acceptance'])
            self.assertTrue(report['thresholds_unchanged'])
            self.assertEqual(len(report['frames']), 2)
            self.assertEqual(report['frames'][0]['measurements']['preflight']['center']['value'], .1)
            self.assertEqual(report['frame_comparison']['metrics']['center']['failed_fields'], ['numeric_equal'])
            self.assertIn('blind_frame_seed', report['frames'][0])
            self.assertEqual(list((root / 'audit').iterdir()), [root / 'audit/report.json'])
            self.assertLess((root / 'audit/report.json').stat().st_size, 16000)

    def test_equal_values_with_different_support_remain_rejected_and_explained(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'reports') as temporary:
            root = Path(temporary)
            mesh = trimesh.creation.box()
            supports = iter(([0], [1]))
            def runner(code, inputs, sandbox):
                request = read(inputs / 'request.json')
                support = next(supports)
                return dict(measurements=[dict(case_id=row['id'], values=dict(center=dict(
                    value=.1, A_faces=support, B_faces=[0]))) for row in request['cases']])
            contract = dict(parameters={}, requirements=[dict(id='center', unit='mm', min=0, max=1)])
            pose = dict(A_to_B_R=np.eye(3).tolist(), A_to_B_t_mm=[0, 0, 0])
            with patch('adapters.load_A', return_value=(mesh, None)), patch.object(audit.reuse.trimesh, 'load', return_value=mesh):
                with self.assertRaisesRegex(ValueError, 'frame invariant'):
                    audit.preflight(root, [pose], contract, 'pass', root / 'audit', runner=runner)
            report = read(root / 'audit/report.json')
            result = report['frame_comparison']['metrics']['center']
            self.assertFalse(report['passed'])
            self.assertFalse(result['invariant'])
            self.assertTrue(result['numeric_equal'])
            self.assertFalse(result['A_support_equal'])
            self.assertTrue(result['B_support_equal'])
            self.assertTrue(result['verdict_equal'])
            self.assertEqual(result['failed_fields'], ['A_support_equal'])
            self.assertEqual(result['absolute_difference'], 0)


class StreamTests(unittest.TestCase):
    def transport(self, directory, responses):
        pending = iter(responses)
        class Session:
            def post(self, *args, **kwargs):
                return next(pending)
            def close(self):
                pass
        return stream.Transport(directory, session_factory=Session, connection_reader=lambda: ('http://fixture/v1', 'secret'),
            parser=parse, sleep=lambda seconds: None)

    def test_explicit_server_failure_retries_and_records_reason(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'reports') as temporary:
            directory = Path(temporary)
            failed = Response(events=[dict(type='response.failed', response=dict(error=dict(code='server_error', message='private')))])
            transport = self.transport(directory, [failed, Response()])
            self.assertEqual(transport.request([], [])['status'], 'completed')
            self.assertEqual(len(transport.calls), 2)
            self.assertEqual(transport.calls[0]['stream_failure']['code'], 'server_error')
            self.assertNotIn('stream_failure', transport.calls[1])
            self.assertFalse(transport.calls[0]['tool_executed'])
            self.assertNotIn('private', (directory / 'api_ledger.json').read_text())

    def test_auth_quota_incomplete_or_unknown_failure_is_not_retried(self):
        for code in ('invalid_api_key', 'insufficient_quota', 'max_output_tokens', 'unrecognized', None):
            with self.subTest(code=code), tempfile.TemporaryDirectory(dir=HERE / 'reports') as temporary:
                failed = Response(events=[dict(type='response.failed', response=dict(error=dict(code=code)))])
                transport = self.transport(Path(temporary), [failed])
                with self.assertRaises(RequestUnavailable):
                    transport.request([], [])
                self.assertEqual(len(transport.calls), 1)
                self.assertFalse(transport.calls[0]['stream_failure']['retryable'])

    def test_retries_remain_bounded_and_completed_decision_never_replayed(self):
        with tempfile.TemporaryDirectory(dir=HERE / 'reports') as temporary:
            failed = lambda: Response(events=[dict(type='error', code='upstream_timeout')])
            transport = self.transport(Path(temporary), [failed() for unused in range(4)])
            with self.assertRaises(RequestUnavailable):
                transport.request([], [])
            self.assertEqual(len(transport.calls), 4)
        trace = stream.StreamObservation()
        events = [dict(type='response.completed'), dict(type='error', code='server_error')]
        list(trace.lines([line for event in events for line in (b'data: ' + json.dumps(event).encode(), b'')]))
        self.assertTrue(trace.terminal)
        self.assertFalse(trace.failure['retryable'])


if __name__ == '__main__':
    unittest.main()
