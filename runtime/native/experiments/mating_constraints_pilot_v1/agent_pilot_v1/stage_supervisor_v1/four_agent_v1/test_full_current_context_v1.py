import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from common import HERE, digest, object_hash, save
import full_current_context_v1 as full
import runtime


class FullContextTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE / 'reports')
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.state = SimpleNamespace(directory=self.directory,
            spec={'workflow_convergence_v1': dict(context_mode=full.MODE)},
            data=dict(diagnostics=[], transactions=[], pending=None, regions=[]),
            scope=lambda: 'current', latest=lambda stage: None, next_stage=lambda: 'mm')

    def messages(self):
        return [dict(role='system', content='original policy'), dict(role='user', content=[
            dict(type='input_text', text=json.dumps(dict(role='mm', current_attempt=None))),
            dict(type='input_image', image_url='data:image/png;base64,unchanged')])]

    def diagnostic(self, identity, owner='mm', scope='current', exposed=False):
        return dict(id=identity, owner=owner, scope=scope, status='completed', B_available=exposed,
            findings=dict(measurements=list(range(40)), reason='x' * 3000), artifact_files={})

    def test_all_nested_values_and_files_survive_inside_snapshot_scope(self):
        value = dict(files={'source': 'hash'}, source_hashes={'input': 'hash'},
            rows=[dict(all_records=list(range(30)), code='long program\n' * 50) for unused in range(30)])
        with full.scope(self.state):
            copied = runtime.compact(value)
        self.assertEqual(copied, value)
        self.assertIsNot(copied, value)
        self.assertNotIn('files', runtime.compact(value))
        self.assertIn('remaining_items', runtime.compact(value)['rows'][-1])

    def test_scope_resets_after_error_and_does_not_upgrade_legacy_runs(self):
        with self.assertRaises(RuntimeError), full.scope(self.state):
            raise RuntimeError('stop')
        self.assertFalse(full.ACTIVE.get())
        self.state.spec = {}
        with full.scope(self.state):
            self.assertFalse(full.ACTIVE.get())

    def test_all_current_diagnostics_are_inline_without_last_eight_cutoff(self):
        self.state.data['diagnostics'] = [self.diagnostic('diagnostic_%03d' % index) for index in range(20)]
        messages = self.messages()
        original = copy.deepcopy(messages)
        delivered = full.enrich(messages, self.state, 'mm')
        body = json.loads(delivered[1]['content'][0]['text'])
        self.assertEqual(len(body['diagnostics']), 20)
        self.assertEqual(body['diagnostics'][19]['findings']['measurements'], list(range(40)))
        self.assertEqual(body['diagnostics'][19]['findings']['reason'], 'x' * 3000)
        self.assertEqual(messages, original)
        self.assertEqual(delivered[1]['content'][1:], original[1]['content'][1:])

    def test_b_and_other_role_diagnostics_do_not_leak_to_mm(self):
        self.state.data['diagnostics'] = [self.diagnostic('diagnostic_000', exposed=True),
            self.diagnostic('diagnostic_001', owner='assembly'), self.diagnostic('diagnostic_002')]
        body = json.loads(full.enrich(self.messages(), self.state, 'mm')[1]['content'][0]['text'])
        self.assertEqual([row['id'] for row in body['diagnostics']], ['diagnostic_002'])

    def test_stale_evidence_is_not_current_and_only_explicitly_referenced_is_included(self):
        self.state.data['diagnostics'] = [self.diagnostic('diagnostic_000', scope='old'),
            self.diagnostic('diagnostic_001', scope='old')]
        self.state.data['pending'] = dict(evidence_ids=['diagnostic_001'])
        body = json.loads(full.enrich(self.messages(), self.state, 'mm')[1]['content'][0]['text'])
        self.assertEqual([row['id'] for row in body['diagnostics']], ['diagnostic_001'])
        self.assertFalse(body['diagnostics'][0]['current_scope'])
        self.assertTrue(body['diagnostics'][0]['historical_reference_only'])

    def test_global_does_not_receive_b_diagnostics_when_pair_access_is_closed(self):
        self.state.data['diagnostics'] = [self.diagnostic('diagnostic_000', owner='assembly', exposed=True)]
        self.state.data['pending'] = dict(evidence_ids=['diagnostic_000'])
        body = json.loads(full.enrich(self.messages(), self.state, 'global')[1]['content'][0]['text'])
        self.assertEqual(body['diagnostics'], [])

    def detail(self):
        diagnostic = self.diagnostic('diagnostic_000')
        source = self.directory / 'diagnostics/diagnostic_000/sandbox/work/diagnosis.json'
        value = dict(checks=[dict(passed=False, reason='Failure must remain visible', values=list(range(100))) for unused in range(60)])
        save(source, value)
        diagnostic['artifact_files']['work/diagnosis.json'] = digest(source)
        diagnostic['findings'] = dict(_diagnostic_detail=dict(path='work/diagnosis.json', sha256=digest(source), summary_only=True))
        return diagnostic, source, value

    def test_retained_diagnostic_summary_is_rehydrated_and_hash_verified(self):
        diagnostic, source, value = self.detail()
        result = full.full_diagnostic(self.state, diagnostic)
        self.assertEqual(result['findings'], value)
        self.assertEqual(result['full_detail_provenance']['sha256'], digest(source))
        self.assertFalse(result['full_detail_provenance']['summary_used'])

    def test_current_diagnostic_code_is_inline_and_tampering_blocks_delivery(self):
        diagnostic, source, unused = self.detail()
        program = source.parent.parent / 'program.py'
        program.write_text('print("required current diagnostic")\n' * 50)
        diagnostic['artifact_files']['program.py'] = digest(program)
        self.assertEqual(full.full_diagnostic(self.state, diagnostic)['program'], program.read_text())
        program.write_text('changed')
        with self.assertRaises(full.ContextIntegrityError):
            full.full_diagnostic(self.state, diagnostic)

    def test_corrupted_or_missing_detail_stops_instead_of_falling_back_to_summary(self):
        diagnostic, source, unused = self.detail()
        source.write_text('{}')
        with self.assertRaises(full.ContextIntegrityError):
            full.full_diagnostic(self.state, diagnostic)
        source.unlink()
        with self.assertRaises(full.ContextIntegrityError):
            full.full_diagnostic(self.state, diagnostic)

    def test_untrusted_detail_path_is_rejected(self):
        diagnostic, unused, value = self.detail()
        diagnostic['findings']['_diagnostic_detail']['path'] = '../other.json'
        with self.assertRaises(full.ContextIntegrityError):
            full.full_diagnostic(self.state, diagnostic)

    def test_capacity_failure_is_explicit_and_does_not_mutate_payload(self):
        messages = self.messages()
        original = copy.deepcopy(messages)
        with patch.object(full, 'MAX_TEXT_BYTES', 1), self.assertRaisesRegex(full.ContextIntegrityError, 'no content was truncated or sent'):
            full.check_envelope(messages)
        self.assertEqual(messages, original)
        with patch.object(full, 'MAX_IMAGES', 0), self.assertRaises(full.ContextIntegrityError):
            full.check_envelope(messages)

    def test_payload_audit_hash_covers_full_messages(self):
        messages = self.messages()
        result = full.check_envelope(messages)
        self.assertEqual(result['payload_hash'], object_hash(messages))
        self.assertFalse(result['silently_omitted'])

    def test_current_images_are_not_silently_deferred_after_eight(self):
        import test_evidence_repairs_v1 as fixtures
        import evidence_delivery_repair_v1 as media
        fixture = fixtures.MediaTests(methodName='runTest')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.diagnostic('diagnostic_000', ['view_%02d.png' % index for index in range(10)])
        fixture.state.spec['workflow_convergence_v1'] = dict(context_mode=full.MODE)
        self.assertEqual(len(media.collect(fixture.state, 'trellis')[0]), 8)
        with full.scope(fixture.state):
            images, receipt = media.collect(fixture.state, 'trellis')
        self.assertEqual(len(images), 10)
        self.assertEqual(receipt['deferred'], [])
        self.assertEqual(receipt['errors'], [])


if __name__ == '__main__':
    unittest.main()
