import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from common import HERE, ROLES, digest, object_hash, read, save
from knowledge.schema import reference
from knowledge.store import Library as HistoricalLibrary, initialize as initialize_legacy
from method_memory_store_v1 import MethodLibrary, MethodRoleMemory, assert_method_only, export_library
from method_memory_migration_v1 import audit, inspect, migrate


def proposal(description='Measure current supported fit'):
    return dict(stages=['repair'], description=description, conditions='Current measured support',
        exclusions='No old poses', tags=['collision'], record_kind='method')


def legacy_fixture(root):
    for role in ROLES:
        save(root / role / 'catalog.json', dict(methods=[dict(id=role + '_method', owner=role,
            stages=['cleanup'] if role == 'trellis' else ['repair'] if role == 'assembly' else [role] if role == 'mm' else [],
            description='Reusable instructions', conditions='Current evidence', exclusions='No hidden GT',
            tags=['duplicate_shell'] if role == 'trellis' else ['collision'], maturity='verified_conditional',
            executable=False, case_specific=False)]))
    initialize_legacy(root)
    library = HistoricalLibrary(root)
    method = library.remember('assembly', proposal(), dict(run='/old/run', attempt='repair_000', hard_pass=True), 'print("method")\n')
    library.certify('assembly', reference(method), [dict(hard_pass=True, review_status='accepted', artifact_hash='receipt')],
        completed=True, case_ids=[method['evidence_case_id']])
    library.remember('assembly', dict(method_ref=reference(method)), dict(run='/old/run', attempt='repair_001', hard_pass=False))
    return library


class MethodMemoryTests(unittest.TestCase):
    def setUp(self):
        sync = patch('os.fsync', return_value=None)
        sync.start()
        self.addCleanup(sync.stop)
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'old'
        self.target = self.root / 'methods'
        self.legacy = legacy_fixture(self.source)
        self.old_hashes = {str(path.relative_to(self.source)): digest(path) for path in self.source.rglob('*') if path.is_file()}
        self.report = migrate(self.source, self.target)
        self.library = MethodLibrary(self.target)

    def test_migration_has_no_case_objects_and_keeps_all_methods_and_code(self):
        result = audit(self.target)
        self.assertEqual(result['methods'], len(self.legacy.index()['entries']))
        self.assertEqual(result['programs'], 1)
        self.assertEqual(result['case_objects'], 0)
        self.assertNotIn('cases', self.library.index())
        self.assertFalse((self.library.directory / 'originals').exists())
        for name, checksum in self.old_hashes.items():
            self.assertEqual(digest(self.source / name), checksum)
        for meta in self.library.index()['entries'].values():
            record = self.library.record(meta['ref'])
            old = self.legacy.record(meta['ref'])
            self.assertEqual(record['method_version'], old['method_version'])
            if record.get('program_relative'):
                self.assertEqual(digest(self.library.path(record['program_relative'])), digest(self.legacy.path(old['program_relative'])))

    def test_migration_preserves_scope_and_failure_without_individual_history(self):
        records = [self.library.record(meta['ref']) for meta in self.library.index()['entries'].values()]
        record = next(row for row in records if row.get('program_relative'))
        summary = record['validation_summary']
        self.assertEqual(summary['level'], 'completed_run_validated')
        self.assertEqual(set(summary['observed_outcomes']), {'checks_passed', 'checks_failed'})
        self.assertTrue(summary['failure_lessons'])
        self.assertFalse(record['strict_assembly_certified'])
        self.assertNotIn('/old/run', str(record))

    def test_migration_is_explicit_and_idempotent(self):
        revision = self.library.revision()
        self.assertEqual(migrate(self.source, self.target)['revision'], revision)
        with self.assertRaisesRegex(ValueError, 'Source changed'):
            migrate(self.source, self.root / 'another', expected_revision='wrong')
        with self.assertRaises(ValueError):
            migrate(self.source, self.source)

    def test_old_library_can_be_absent_for_lookup_program_export_and_rebuild(self):
        shutil.rmtree(self.source)
        memory = MethodRoleMemory(self.target, 'assembly')
        result = memory.query('repair', ['collision'], 'new_type', 'evidence')
        self.assertTrue(result['methods'])
        for row in result['methods']:
            detail = memory.detail(row['id'])
            self.assertNotIn('case_ids', detail)
            self.assertNotIn('case_evidence', detail)
        export_library(self.target, self.root / 'portable')
        self.library.rebuild()
        self.assertTrue(list((self.root / 'portable').glob('*/programs/*.py')))
        audit(self.target)

    def test_repeat_feedback_does_not_grow_objects_or_change_revision(self):
        method = self.library.remember('assembly', proposal('repeat'), dict(hard_pass=False, attempt='one'), 'pass\n')
        revision = self.library.revision()
        count = len(list(self.library.directory.rglob('*.json')))
        for number in range(12):
            self.library.remember('assembly', dict(method_ref=reference(method)), dict(hard_pass=False, attempt=str(number)))
        self.assertEqual(self.library.revision(), revision)
        self.assertEqual(len(list(self.library.directory.rglob('*.json'))), count)
        audit(self.target)

    def test_changed_method_creates_candidate_not_overwrite(self):
        first = self.library.remember('assembly', proposal('first'), {}, 'pass\n')
        second = self.library.remember('assembly', proposal('second'), {}, 'pass\n')
        self.assertNotEqual(first['id'], second['id'])
        with self.assertRaisesRegex(ValueError, 'Changed method'):
            self.library.remember('assembly', dict(method_ref=reference(first), conditions='changed'), {})

    def test_cache_tracks_summary_version_evidence_and_exclusions(self):
        query = lambda evidence='one', excluded=None: self.library.query('assembly', 'repair', ['collision'], 'new', evidence, excluded=excluded)
        self.assertFalse(query()['cached'])
        self.assertTrue(query()['cached'])
        self.assertFalse(query('two')['cached'])
        method = self.library.remember('assembly', proposal('cache'), dict(hard_pass=False))
        self.assertFalse(query()['cached'])
        result = query(excluded=[reference(method)])
        self.assertNotIn(method['id'], [row['id'] for row in result['methods']])
        self.assertFalse(self.library.query('assembly', 'repair', ['no_such_tag'], 'new', 'one')['cached'])
        self.assertTrue(self.library.query('assembly', 'repair', ['no_such_tag'], 'new', 'one')['cached'])

    def test_role_isolation_stale_ref_and_no_case_pagination(self):
        memory = MethodRoleMemory(self.target, 'assembly')
        trellis = next(row['ref'] for row in self.library.index()['entries'].values() if row['owner'] == 'trellis')
        with self.assertRaises(PermissionError):
            memory.detail(trellis)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.library.record(dict(trellis, method_version='wrong'))
        with self.assertRaisesRegex(ValueError, 'pagination'):
            memory.detail('assembly_method', 5)

    def test_route_and_read_do_not_need_cases(self):
        result = self.library.query('global', 'assembly', ['internal_shell'], 'new', 'one', routing=True)
        self.assertEqual(result['methods'][0]['owner'], 'trellis')
        self.assertEqual(result['methods'][0]['target_stage'], 'cleanup')
        detail = MethodRoleMemory(self.target, 'trellis').detail(result['methods'][0]['ref'])
        self.assertEqual(detail['id'], 'trellis_method')

    def test_certification_requires_current_verifier_and_keeps_no_receipt_history(self):
        method = self.library.remember('assembly', proposal('certify'), dict(hard_pass=True))
        receipt = dict(hard_pass=True, review_status='accepted', artifact_hash='current')
        with self.assertRaisesRegex(ValueError, 'current execution linkage'):
            self.library.certify('assembly', reference(method), [receipt])
        checked = MethodLibrary(self.target, verifier=lambda owner, ref, rows, completed: rows == [receipt])
        checked.certify('assembly', reference(method), [receipt])
        self.assertEqual(checked.record(reference(method))['maturity'], 'stage_validated')
        with self.assertRaises(ValueError):
            checked.certify('assembly', reference(method), [dict(receipt, hard_pass=False)])
        audit(self.target)

    def test_mm_geometry_examples_cannot_be_promoted(self):
        method = self.library.remember('mm', dict(proposal(), stages=['mm']), dict(geometry_reasoning=True, hard_pass=True), 'pass\n')
        checked = MethodLibrary(self.target, verifier=lambda *args: True)
        with self.assertRaisesRegex(ValueError, '2D geometry'):
            checked.certify('mm', reference(method), [dict(hard_pass=True, review_status='accepted')])

    def test_concurrent_publish_merges_summaries_without_downgrade(self):
        method = self.library.remember('assembly', proposal('publish'), {})
        roots = [self.root / 'left', self.root / 'right']
        for root in roots:
            shutil.copytree(self.target, root)
        left = MethodLibrary(roots[0], verifier=lambda *args: True)
        right = MethodLibrary(roots[1])
        left.certify('assembly', reference(method), [dict(hard_pass=True, review_status='accepted')], completed=True)
        right.remember('assembly', dict(method_ref=reference(method)), dict(hard_pass=False))
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda source: MethodLibrary(self.target).publish_from(source), [left, right]))
        self.assertTrue(all(result['published'] for result in results))
        record = self.library.record(reference(method))
        self.assertEqual(record['maturity'], 'completed_run_validated')
        self.assertIn('checks_failed', record['validation_summary']['observed_outcomes'])
        self.library.publish_from(right)
        self.assertEqual(self.library.record(reference(method))['maturity'], 'completed_run_validated')

    def test_definition_conflict_does_not_replace_active_head(self):
        other = self.root / 'other'
        shutil.copytree(self.target, other)
        source = MethodLibrary(other)
        index = copy.deepcopy(source.index())
        key = next(iter(index['entries']))
        record = source.record(index['entries'][key]['ref'])
        record['conditions'] = 'Conflicting definition'
        index['entries'][key] = source.meta(record)
        source.commit(index['entries'], index['aliases'])
        revision = self.library.revision()
        self.assertFalse(self.library.publish_from(source)['published'])
        self.assertEqual(self.library.revision(), revision)

    def test_bad_links_and_outside_paths_rejected(self):
        with self.assertRaises(ValueError):
            self.library.path('../outside')
        with self.assertRaises(PermissionError):
            self.library.remember('assembly', dict(proposal(), links=[dict(relation='related', target=dict(owner='trellis', id='absent', method_version='one'))]), {})


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        sync = patch('os.fsync', return_value=None)
        sync.start()
        self.addCleanup(sync.stop)
        with patch.object(sys, 'path', list(sys.path)):
            import method_memory_v1 as policy
            import test_geometry_consistency_v1 as fixtures
        self.policy = policy
        fixtures.PolicyTests.setUp(self)
        self.state.spec['v1_collaboration'] = True
        self.state.data['spec_hash'] = object_hash(self.state.spec)
        save(self.directory / 'spec.json', self.state.spec)
        self.state.commit()
        self.master = self.directory / 'method_master'
        MethodLibrary(self.master).initialize()
        for role in ROLES:
            save(self.master / role / 'catalog.json', dict(methods=[]))
        self.master_patch = patch.object(policy, 'MASTER', self.master)
        self.master_patch.start()
        self.addCleanup(self.master_patch.stop)

    def enable(self):
        shutil.rmtree(self.directory / 'memory')
        shutil.copytree(self.master, self.directory / 'memory')
        self.policy.initialize_methods(lambda: self.directory)
        self.controller = self.policy.Controller(self.directory)
        self.state = self.controller.state

    def test_initializer_freezes_new_policy_preserves_acceptance_and_old_sources(self):
        before = copy.deepcopy(self.state.spec)
        self.enable()
        self.assertEqual(self.state.spec['numerical'], before['numerical'])
        self.assertEqual(self.state.spec[self.policy.POLICY], self.policy.policy_binding())
        self.assertTrue(self.state.spec['trellis_shape_review_v1'])
        self.assertEqual(self.state.data['memory_snapshot']['schema'], 'four_role_method_memory_v1')
        self.assertIsInstance(self.controller.memory('mm'), MethodRoleMemory)
        for name, checksum in read(self.directory / 'release.json')['files'].items():
            self.assertEqual(digest(name), checksum)

    def test_unbound_old_run_cannot_use_new_controller(self):
        before = digest(self.directory / 'state.json')
        with self.assertRaisesRegex(ValueError, 'explicitly initialized'):
            self.policy.Controller(self.directory)
        self.assertEqual(digest(self.directory / 'state.json'), before)

    def test_current_receipt_binding_survives_reload_and_cannot_certify_manual_memory(self):
        self.enable()
        method = self.controller.memory('assembly').remember(proposal('runtime'), {})
        receipt = dict(hard_pass=True, review_status='accepted', artifact_hash='current')
        self.state.data['attempts'].append(dict(id='repair_000', status='accepted', receipt=receipt))
        self.state.data['experiences'].append(dict(owner='assembly', id=method['id'], evidence_ids=['repair_000'], execution_backed=False, case_ids=[None]))
        self.state.commit()
        self.assertNotIn('case_ids', read(self.directory / 'state.json')['experiences'][0])
        with self.assertRaises(ValueError):
            self.controller.memory('assembly').certify(method['id'], [receipt])
        self.state.data['experiences'][0]['execution_backed'] = True
        self.state.commit()
        controller = self.policy.Controller(self.directory)
        controller.memory('assembly').certify(method['id'], [receipt])
        with self.assertRaises(ValueError):
            controller.memory('assembly').certify(method['id'], [dict(receipt, artifact_hash='unrelated')])
        with self.assertRaises(ValueError):
            controller.memory('assembly').certify(method['id'], [receipt], completed=True)

    def test_explicit_method_publication_and_export(self):
        self.enable()
        record = self.controller.memory('mm').remember(dict(proposal('mm'), stages=['mm']), {})
        self.controller.publish_experience()
        self.assertTrue(read(self.directory / 'memory_publication.json')['published'])
        self.assertEqual(MethodLibrary(self.master).record(reference(record))['id'], record['id'])
        self.assertTrue((self.master / 'portable_v1/mm/methods.json').exists())
        audit(self.master)

    def test_legacy_backend_factory_is_scoped_and_restored(self):
        self.enable()
        import memory_store
        original = memory_store.RoleMemory
        def action(instance, role, action, args):
            memory = memory_store.RoleMemory(self.directory / 'memory', role)
            self.assertIsInstance(memory, MethodRoleMemory)
            record = memory.remember(dict(proposal(), stages=['mm']), dict(hard_pass=False))
            self.state.data['experiences'].append(dict(owner=role, id=record['id'], case_ids=[record['evidence_case_id']]))
            return dict(id=record['id'])
        with patch.object(self.policy.ShapeController, 'execute', action):
            self.controller.execute('mm', 'execute_stage', {})
        self.assertIs(memory_store.RoleMemory, original)
        self.assertNotIn('case_ids', read(self.directory / 'state.json')['experiences'][0])
        audit(self.directory / 'memory')

    def test_new_foreground_entry_uses_method_controller(self):
        with patch.object(sys, 'path', list(sys.path)):
            from ops.confirmed_method_memory_v1 import LiveController
        self.assertTrue(issubclass(LiveController, self.policy.Controller))

    def test_initializer_redirects_old_memory_copy_to_method_master(self):
        import run
        record = MethodLibrary(self.master).remember('mm', dict(proposal('new-master'), stages=['mm']), {})
        shutil.rmtree(self.directory / 'memory')
        def initializer():
            run.migrate(HERE / 'memory')
            run.copy_tree(HERE / 'memory', self.directory / 'memory')
            return self.directory
        self.policy.initialize_methods(initializer)
        library = MethodLibrary(self.directory / 'memory')
        self.assertEqual(library.record(reference(record))['id'], record['id'])
        self.assertEqual(len(library.index()['entries']), 1)
        audit(self.directory / 'memory')

    def test_real_remember_action_saves_method_without_case_reference(self):
        self.enable()
        attempt = self.state.begin('mm', 'mm', 'default')
        self.state.produced(attempt, dict(hard_pass=True, checks={}, media=[]), {})
        entry = proposal('explicit memory')
        entry.pop('stages')
        result = self.controller.execute('mm', 'remember_experience', dict(entry, evidence_ids=[attempt['id']]))
        self.assertEqual(result['maturity'], 'provisional')
        stored = MethodLibrary(self.directory / 'memory').record(dict(owner='mm', id=result['id']))
        self.assertNotIn('case_ids', stored)
        self.assertNotIn('case_ids', read(self.directory / 'state.json')['experiences'][-1])

    def test_archive_exports_method_only_and_restores_historical_exporter(self):
        self.enable()
        import artifact_retention_v1
        old_exporter = artifact_retention_v1.export_library
        self.controller.memory('mm').remember(dict(proposal('archive'), stages=['mm']), {}, 'pass\n')
        def parent(instance):
            return artifact_retention_v1.export_library(instance.memory_root, self.directory / 'delivery/experience')
        with patch.object(self.policy.ShapeController, 'live', parent):
            result = self.controller.live()
        self.assertTrue(result['method_only'])
        self.assertIs(artifact_retention_v1.export_library, old_exporter)
        methods = read(self.directory / 'delivery/experience/mm/methods.json')['methods']
        self.assertEqual(len(methods), 1)
        self.assertNotIn('total_cases', methods[0])


if __name__ == '__main__':
    unittest.main()
