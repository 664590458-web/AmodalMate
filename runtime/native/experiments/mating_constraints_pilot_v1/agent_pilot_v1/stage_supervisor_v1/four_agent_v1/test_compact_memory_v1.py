from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common import HERE, ROLES, digest, object_hash, read
from knowledge.schema import reference
import compact_memory_store_v1 as storage


def proposal(description='Measure supported geometry', owner='assembly'):
    return dict(stages=['cleanup'] if owner == 'trellis' else ['repair'] if owner == 'assembly' else [owner] if owner == 'mm' else [],
        description=description, conditions='Current evidence', exclusions='No GT or historical coordinates',
        tags=['duplicate_shell'] if owner == 'trellis' else ['collision'], record_kind='method')


class CompactMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE / 'reports')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.library = storage.Library(self.root / 'master', verifier=lambda *args: True)
        self.library.initialize()
        self.record = self.library.remember('assembly', proposal(), dict(hard_pass=False), 'print("one")\n')

    def run_copy(self, name='run'):
        storage.snapshot_from(self.library, self.root / name)
        return storage.Library(self.root / name, verifier=lambda *args: True)

    def test_no_cache_no_history_and_only_current_code_after_updates(self):
        for number in range(3):
            result = self.library.query('assembly', 'repair', ['collision'], 'fixture', 'evidence')
            self.assertFalse(result['cached'])
            self.assertEqual(result['records_read'], 0)
            self.record = self.library.remember('assembly', dict(method_ref=storage.stable_ref(self.record),
                procedure='step ' + str(number)), {}, f'print({number})\n')
        root = self.library.root
        self.assertEqual(len(list(root.glob('assembly/records/*.json'))), 1)
        self.assertEqual(len(list(root.glob('assembly/programs/*.py'))), 1)
        self.assertEqual(len(list(root.rglob('index.json'))), 1)
        for name in ('cache', 'head.json', 'indexes', 'manifests', '.pending.json', 'portable_v1'):
            self.assertFalse((root / name).exists())

    def test_index_only_queries_and_one_record_direct_read(self):
        with patch.object(storage, 'read', wraps=storage.read) as reader:
            self.library.query('assembly', 'repair', ['collision'], 'fixture', 'evidence')
            self.assertEqual([Path(call.args[0]).name for call in reader.call_args_list], ['index.json'])
        with patch.object(storage, 'read', wraps=storage.read) as reader:
            self.library.record(storage.stable_ref(self.record), 'assembly')
            paths = [Path(call.args[0]) for call in reader.call_args_list]
            self.assertEqual(sum(path.parent.name == 'records' for path in paths), 1)

    def test_same_method_update_new_route_and_idempotence(self):
        duplicate = self.library.remember('assembly', proposal(), dict(hard_pass=False), 'print("one")\n')
        self.assertEqual(self.record, duplicate)
        updated = self.library.remember('assembly', dict(method_ref=reference(self.record), procedure='New steps'), {})
        self.assertEqual(updated['id'], self.record['id'])
        other = self.library.remember('assembly', proposal('Different route'), {})
        self.assertNotEqual(other['id'], updated['id'])
        self.assertEqual(len(self.library.index()['entries']), 2)

    def test_validation_invalidated_but_failures_preserved(self):
        receipt = dict(hard_pass=True, review_status='accepted', acceptance_profile='fixture')
        self.library.certify('assembly', reference(self.record), [receipt], completed=True)
        certified = self.library.record(storage.stable_ref(self.record))
        self.assertEqual(certified['maturity'], 'completed_run_validated')
        updated = self.library.remember('assembly', dict(method_ref=reference(certified), conditions='Changed applicability'), {})
        self.assertEqual(updated['maturity'], 'provisional')
        self.assertTrue(updated['validation_summary']['failure_lessons'])
        self.assertFalse(updated['validation_summary']['profiles'])
        with self.assertRaisesRegex(ValueError, 'current execution'):
            storage.Library(self.library.root).certify('assembly', reference(updated), [receipt])

    def test_legacy_checksum_rejected_after_update_stable_ref_still_resolves(self):
        old_ref = reference(self.record)
        self.library.remember('assembly', dict(method_ref=old_ref, procedure='Different'), {})
        with self.assertRaisesRegex(ValueError, 'reread'):
            self.library.record(old_ref)
        self.assertEqual(self.library.record(storage.stable_ref(old_ref))['id'], self.record['id'])
        with self.assertRaises(PermissionError):
            storage.RoleMemory(self.library.root, 'mm').detail(storage.stable_ref(old_ref))

    def test_rejected_method_returns_only_after_content_or_evidence_changes(self):
        arguments = ('assembly', 'repair', ['collision'], 'fixture', 'evidence')
        self.assertFalse(self.library.query(*arguments, excluded=[reference(self.record)])['methods'])
        self.library.remember('assembly', dict(method_ref=reference(self.record), procedure='Corrected'), {})
        self.assertTrue(self.library.query(*arguments, excluded=[reference(self.record)])['methods'])

    def test_snapshot_is_immutable_and_query_sees_delta(self):
        run = self.run_copy()
        before = {str(path): digest(path) for path in (run.root / 'base').rglob('*') if path.is_file()}
        self.library.remember('assembly', proposal('Master new'), {})
        self.assertEqual(len(run.index()['entries']), 1)
        run.remember('assembly', dict(method_ref=reference(self.record), procedure='Run changed'), {})
        self.assertEqual(len(run.index()['entries']), 1)
        self.assertEqual(run.record(storage.stable_ref(self.record))['procedure'], 'Run changed')
        self.assertEqual(before, {str(path): digest(path) for path in (run.root / 'base').rglob('*') if path.is_file()})
        with self.assertRaises(PermissionError):
            storage.Library(run.root / 'base').remember('assembly', proposal('Forbidden'), {})
        storage.verify_snapshot(run.root, read(run.root / 'snapshot.json'))

    def test_publish_only_changes_not_stale_starting_snapshot(self):
        run = self.run_copy()
        self.library.remember('assembly', dict(method_ref=reference(self.record), procedure='Shared changed'), {})
        run.remember('assembly', proposal('Another method'), {})
        result = self.library.publish_from(run)
        self.assertEqual(result['changed_methods'], 1)
        self.assertEqual(self.library.record(storage.stable_ref(self.record))['procedure'], 'Shared changed')
        self.assertEqual(self.library.publish_from(run)['changed_methods'], 0)

    def test_conflict_saved_as_candidate_and_never_replaces_shared(self):
        run = self.run_copy()
        self.library.remember('assembly', dict(method_ref=reference(self.record), procedure='Shared route'), {})
        run.remember('assembly', dict(method_ref=reference(self.record), procedure='Run route'), {}, 'print("candidate")\n')
        result = self.library.publish_from(run)
        self.assertTrue(result['published'])
        candidate = self.library.record(result['conflicts'][0]['candidate'])
        self.assertEqual(candidate['procedure'], 'Run route')
        self.assertEqual(candidate['maturity'], 'provisional')
        self.library._validate_program(candidate)
        self.assertEqual(self.library.record(storage.stable_ref(self.record))['procedure'], 'Shared route')
        count = len(self.library.index()['entries'])
        self.library.publish_from(run)
        self.assertEqual(len(self.library.index()['entries']), count)

    def test_parallel_publications_merge_summaries_and_keep_new_records(self):
        left, right = self.run_copy('left'), self.run_copy('right')
        left.remember('assembly', dict(method_ref=reference(self.record)), dict(hard_pass=True))
        right.remember('assembly', dict(method_ref=reference(self.record)), {})
        left.remember('assembly', proposal('left'), {})
        right.remember('assembly', proposal('right'), {})
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda source: storage.Library(self.library.root).publish_from(source), [left, right]))
        self.assertTrue(all(result['published'] for result in results))
        self.assertFalse(any(result['conflicts'] for result in results))
        self.assertEqual(len(self.library.index()['entries']), 3)
        record = self.library.record(storage.stable_ref(self.record))
        self.assertEqual(set(record['validation_summary']['observed_outcomes']), {'checks_failed', 'checks_passed', 'unverified'})

    def test_partial_write_recovers_before_next_query(self):
        original = storage.atomic_json
        def fail(path, value):
            if Path(path).parent.name == 'records':
                raise OSError('Simulated disk interruption')
            return original(path, value)
        with patch.object(storage, 'atomic_json', side_effect=fail):
            with self.assertRaises(OSError):
                self.library.remember('assembly', dict(method_ref=reference(self.record), procedure='Recovered'), {}, 'print("recovered")\n')
        self.assertTrue((self.library.root / '.pending.json').is_file())
        recovered = storage.Library(self.library.root)
        self.assertEqual(recovered.query('assembly', 'repair', ['collision'], 'fixture', 'evidence')['total_relevant'], 1)
        self.assertEqual(recovered.record(storage.stable_ref(self.record))['procedure'], 'Recovered')
        self.assertFalse((self.library.root / '.pending.json').exists())
        self.assertEqual(len(list(self.library.root.glob('assembly/programs/*.py'))), 1)

    def test_rebuild_missing_index_and_stale_program_not_accepted(self):
        (self.library.root / 'index.json').unlink()
        self.assertEqual(self.library.record(reference(self.record)), self.record)
        path = self.library.path(self.record['program_relative'])
        path.write_text('tampered')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.library.rebuild()

    def test_routing_limits_cycles_stable_links_and_warning(self):
        upstream = self.library.remember('trellis', proposal('Inspect shells', 'trellis'), {})
        warning = self.library.remember('assembly', dict(proposal('Do not delete attached shells'),
            tags=['duplicate_shell'], record_kind='warning', links=[dict(relation='diagnose', target=reference(upstream))]), {})
        updated = self.library.remember('trellis', dict(method_ref=reference(upstream),
            links=[dict(relation='warning', target=storage.stable_ref(warning))]), {})
        self.assertEqual(updated['links'][0]['target'], storage.stable_ref(warning))
        for owner in ROLES:
            for number in range(3):
                self.library.remember(owner, dict(proposal(owner + str(number), owner), tags=['duplicate_shell']), {})
        result = self.library.query('global', 'assembly', ['multilayer'], 'fixture', 'evidence', routing=True)
        self.assertLessEqual(len(result['methods']), 5)
        self.assertLessEqual(len({(row['owner'], row['target_stage']) for row in result['methods']}), 3)
        self.assertTrue(all(not row['cause_confirmed'] for row in result['methods']))
        self.assertFalse(self.library.record(storage.stable_ref(warning))['executable'])
        self.assertFalse(self.library.query('global', 'assembly', ['truly_unmatched_label_xyz'], 'fixture', 'evidence', routing=True)['methods'])
        with self.assertRaises(PermissionError):
            self.library.query('mm', 'mm', ['duplicate_shell'], 'fixture', 'evidence', routing=True)

    def test_export_keeps_program_without_case_workspace(self):
        run = self.run_copy()
        destination = self.root / 'delivery'
        storage.export_library(run.root, destination)
        document = read(destination / 'assembly/methods.json')
        self.assertFalse(document['cross_role_read_allowed'])
        self.assertEqual(len(document['methods']), 1)
        self.assertTrue((destination / 'assembly' / document['methods'][0]['archived_program']).is_file())
        self.assertNotIn('cases', str(document))

    def test_old_full_snapshot_publish_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'changes'):
            self.library.publish_from(storage.Library(self.library.root))

    def test_execution_prepare_is_readonly_and_validates_links(self):
        before = {str(path): digest(path) for path in self.library.root.rglob('*') if path.is_file()}
        preview = self.library.prepare('assembly', dict(method_ref=reference(self.record), procedure='Changed steps'), 'print("changed")\n')
        self.assertEqual(preview['id'], self.record['id'])
        self.assertEqual(before, {str(path): digest(path) for path in self.library.root.rglob('*') if path.is_file()})
        with self.assertRaisesRegex(ValueError, 'Dangling'):
            self.library.prepare('assembly', dict(proposal(), links=[dict(relation='diagnose', target=dict(owner='trellis', id='absent'))]))

    def test_republishing_conflict_does_not_overwrite_updated_candidate(self):
        run = self.run_copy()
        self.library.remember('assembly', dict(method_ref=reference(self.record), procedure='Shared'), {})
        run.remember('assembly', dict(method_ref=reference(self.record), procedure='First proposal'), {})
        result = self.library.publish_from(run)
        candidate_ref = result['conflicts'][0]['candidate']
        self.library.remember('assembly', dict(method_ref=candidate_ref, procedure='Improved candidate'), {})
        result = self.library.publish_from(run)
        self.assertNotEqual(result['conflicts'][0]['candidate'], candidate_ref)
        self.assertEqual(self.library.record(candidate_ref)['procedure'], 'Improved candidate')

    def test_old_definition_certification_cannot_certify_changed_shared_method(self):
        run = self.run_copy()
        receipt = dict(hard_pass=True, review_status='accepted', acceptance_profile='old_definition')
        run.certify('assembly', reference(self.record), [receipt], completed=True)
        self.library.remember('assembly', dict(method_ref=reference(self.record), procedure='New definition'), {})
        self.library.publish_from(run)
        current = self.library.record(storage.stable_ref(self.record))
        self.assertEqual(current['maturity'], 'provisional')
        self.assertFalse(current['validation_summary']['profiles'])
        self.assertIn('Earlier definition profile: old_definition', current['validation_summary']['historical_labels'])

    def test_certification_detects_content_changed_during_verification(self):
        def verifier(*args):
            storage.Library(self.library.root).remember('assembly', dict(method_ref=reference(self.record), procedure='Concurrent edit'), {})
            return True
        checked = storage.Library(self.library.root, verifier=verifier)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            checked.certify('assembly', reference(self.record), [dict(hard_pass=True, review_status='accepted')])


if __name__ == '__main__':
    unittest.main()
