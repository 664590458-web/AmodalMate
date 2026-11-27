import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import OWNERS, ROLES, object_hash, read, save
from knowledge import routing
from knowledge.schema import reference
from knowledge.store import Library, frozen_snapshot, initialize, verify_snapshot
from memory_store import RoleMemory
from runtime import Controller
from state import State


def publish_copy(destination, source):
    return Library(Path(destination)).publish_from(Library(Path(source)))


class StructuredTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='memory_v1_test_', dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.root = self.directory / 'memory'
        entries = {
            'mm': [('image', ['mm'], ['missing_target'])],
            'trellis': [('shell_selection_v1', ['cleanup', 'solid'], ['duplicate_shell', 'internal_shell']),
                ('raw_mesh_diagnosis_then_cleanup_v2', ['trellis'], ['open_boundary'])],
            'assembly': [('exact_ray_recheck_v1', ['candidates', 'repair'], ['ray_miss', 'support_rejected']),
                ('pose', ['assembly'], ['collision']), ('fit_warning', ['repair'], ['bottom_breach'])],
            'global': [('global_distortion_requires_upstream_rework', [], ['global_distortion'])],
        }
        for role in ROLES:
            methods = [dict(id=name, owner=role, stages=stages, tags=tags, description='Owned private instructions',
                conditions='Current measured support', exclusions='No historical dimensions',
                maturity='known_failure_lesson' if name == 'fit_warning' else 'verified_conditional',
                executable=name == 'fit_warning', case_specific=False)
                for name, stages, tags in entries[role]]
            save(self.root / role / 'catalog.json', dict(methods=methods))
        self.report = initialize(self.root)
        self.library = Library(self.root)

    def proposal(self, tags=None):
        return dict(stages=['repair'], description='Bounded local candidate', conditions='Measured fit discrepancy',
            exclusions='No historical poses', tags=tags or ['radial_fit'], procedure=['Measure', 'Inspect'])

    def new_case(self, attempt='repair_000', passed=True):
        return RoleMemory(self.root, 'assembly').remember(self.proposal(),
            dict(attempt=attempt, hard_pass=passed, run='fixture', scope='scope'), code='print("proposal")\n')

    def test_migration_idempotent_preserves_originals_and_links(self):
        before = {path: path.read_bytes() for path in self.root.glob('*/catalog.json')}
        revision = self.library.revision()
        self.assertEqual(initialize(self.root), self.report)
        self.assertEqual(self.library.revision(), revision)
        self.assertEqual({path: path.read_bytes() for path in before}, before)
        for row in self.report['mappings']:
            self.assertEqual(self.library.record(row['method_ref'])['id'], row['legacy_id'])
            self.assertEqual(read(self.library.path(row['original_record']))['id'], row['legacy_id'])
        shell = RoleMemory(self.root, 'trellis').detail('shell_selection_v1')
        self.assertEqual(shell['links'][0]['target']['owner'], 'assembly')

    def test_legacy_maintenance_cannot_rewrite_archived_catalogs(self):
        from knowledge import backfill_programs
        from ops import freeze_corner_protocol
        revision = self.library.revision()
        for module in (backfill_programs, freeze_corner_protocol):
            with patch.object(module, 'ROOT', self.directory), self.assertRaises(ValueError):
                module.main()
        self.assertEqual(self.library.revision(), revision)

    def test_route_cross_stage_is_metadata_only_and_not_confirmed(self):
        result = self.library.query('global', 'assembly', ['internal_shell'], 'spherical_socket_ball', 'evidence', routing=True)
        self.assertEqual(result['methods'][0]['ref']['id'], 'shell_selection_v1')
        self.assertEqual(result['methods'][0]['target_stage'], 'cleanup')
        self.assertFalse(result['methods'][0]['cause_confirmed'])
        self.assertNotIn('Owned private', str(result))
        self.assertLessEqual(len(result['methods']), 5)
        self.assertLessEqual(len({(row['owner'], row['target_stage']) for row in result['methods']}), 3)

    def test_collision_alone_does_not_route_to_generation(self):
        result = self.library.query('global', 'assembly', ['collision'], 'spherical_socket_ball', 'evidence', routing=True)
        self.assertEqual({row['owner'] for row in result['methods']}, {'assembly'})
        self.assertTrue(all(not row['cause_confirmed'] for row in result['methods']))

    def test_conceptual_lookup_keeps_owner_stage_and_cache_isolation(self):
        proposal = dict(self.proposal(['conceptual_fixture']), attachment_type='spherical_socket_ball')
        record = self.library.remember('assembly', proposal,
            dict(attempt='repair_000', hard_pass=False, run='fixture', scope='scope'))
        arguments = ('assembly', 'repair', ['conceptual_fixture'], 'unseen_fixture_relation', 'evidence')
        strict = self.library.query(*arguments)
        self.assertEqual(strict['methods'], [])
        result = self.library.query(*arguments, conceptual=True)
        self.assertEqual([row['id'] for row in result['methods']], [record['id']])
        self.assertFalse(result['cached'])
        self.assertFalse(result['methods'][0]['executable'])
        self.assertFalse(result['methods'][0]['applicability_confirmed'])
        self.assertEqual(result['records_read'], 0)
        self.assertTrue(self.library.query(*arguments, conceptual=True)['cached'])
        self.assertTrue(self.library.query(*arguments)['cached'])
        self.assertEqual(self.library.query('assembly', 'candidates', ['conceptual_fixture'],
            'unseen_fixture_relation', 'evidence', conceptual=True)['methods'], [])
        self.assertEqual(self.library.query('mm', 'mm', ['conceptual_fixture'],
            'unseen_fixture_relation', 'evidence', conceptual=True)['methods'], [])
        with self.assertRaises(PermissionError):
            self.library.query('mm', 'repair', ['conceptual_fixture'],
                'unseen_fixture_relation', 'evidence', conceptual=True)

    def test_alias_negative_cache_and_direct_read_without_scan(self):
        memory = RoleMemory(self.root, 'trellis')
        with patch.object(memory, 'entries', side_effect=AssertionError('Full scan forbidden')):
            first = memory.query('cleanup', ['internal_shell'], 'sphere', 'same')
            self.assertFalse(first['cached'])
            self.assertTrue(memory.query('cleanup', ['duplicate_shell'], 'sphere', 'same')['cached'])
            self.assertEqual(memory.detail(reference(first['methods'][0]))['id'], 'shell_selection_v1')
            self.assertIn('duplicate_shell', memory.tags('cleanup'))
            self.assertEqual(first['records_read'], 0)
        self.assertFalse(memory.query('cleanup', ['unknown_xyz'], 'sphere', 'same')['cached'])
        self.assertTrue(memory.query('cleanup', ['unknown_xyz'], 'sphere', 'same')['cached'])

    def test_role_and_version_and_path_isolation(self):
        ref = reference(self.library.record(dict(owner='trellis', id='shell_selection_v1')))
        with self.assertRaises(PermissionError):
            RoleMemory(self.root, 'mm').detail(ref)
        with self.assertRaises(ValueError):
            RoleMemory(self.root, 'trellis').detail(dict(ref, method_version='stale'))
        with self.assertRaises(ValueError):
            self.library.record(dict(owner='mm', id='../../trellis'))
        with self.assertRaises(ValueError):
            self.library.path('../outside')
        with self.assertRaises(PermissionError):
            RoleMemory(self.root, 'mm').query('cleanup', [], 'sphere', 'scope')

    def test_cyclic_links_only_one_hop(self):
        shell = RoleMemory(self.root, 'trellis').detail('shell_selection_v1')
        target = shell['links'][0]['target']
        second = RoleMemory(self.root, 'assembly').detail(target)
        self.assertEqual(second['links'][0]['target']['id'], 'shell_selection_v1')
        self.assertNotIn('description', second['links'][0])

    def test_broken_link_does_not_commit(self):
        revision = self.library.revision()
        proposal = self.proposal()
        proposal['links'] = [dict(relation='related', target=dict(owner='mm', id='unknown', method_version='no'))]
        with self.assertRaises((ValueError, PermissionError)):
            RoleMemory(self.root, 'assembly').remember(proposal, dict(attempt='test'))
        self.assertEqual(self.library.revision(), revision)

    def test_same_method_groups_cases_not_similar_methods(self):
        first = self.new_case('repair_001', False)
        second = self.new_case('repair_002', True)
        self.assertEqual(first['id'], second['id'])
        self.assertEqual(len(second['case_ids']), 2)
        self.assertFalse(second['executable'])
        changed = RoleMemory(self.root, 'assembly').remember(dict(self.proposal(), conditions='Different support'),
            dict(attempt='repair_003'), code='print("proposal")\n')
        self.assertNotEqual(first['id'], changed['id'])

    def test_cases_are_paged_instead_of_expanding_the_entire_history(self):
        for number in range(7):
            entry = self.new_case('repair_' + str(number), False)
        memory = RoleMemory(self.root, 'assembly')
        first = memory.detail(entry['id'])
        self.assertEqual(first['failure_count'], 7)
        self.assertEqual(len(first['case_evidence']), 5)
        self.assertNotIn('failures', first)
        self.assertNotIn('case_ids', first)
        self.assertEqual(first['case_evidence'][0]['evidence']['attempt'], 'repair_6')
        second = memory.detail(entry['id'], case_offset=first['next_case_offset'])
        self.assertEqual(len(second['case_evidence']), 2)
        self.assertIsNone(second['next_case_offset'])

    def test_explicit_append_checks_method_and_keeps_failure(self):
        first = self.new_case('repair_001', False)
        proposal = dict(self.proposal(), method_ref=reference(first))
        second = RoleMemory(self.root, 'assembly').remember(proposal, dict(attempt='repair_002', hard_pass=True), code='print("proposal")\n')
        self.assertEqual(len(second['case_ids']), 2)
        self.assertEqual(len(second['failures']), 1)
        with self.assertRaises(ValueError):
            RoleMemory(self.root, 'assembly').remember(dict(proposal, conditions='Changed'), dict(attempt='repair_003'))

    def test_certify_exact_case_and_cache_invalidation(self):
        memory = RoleMemory(self.root, 'assembly')
        memory.query('repair', ['radial_fit'], 'sphere', 'evidence')
        first = self.new_case('repair_001', False)
        self.assertFalse(memory.query('repair', ['radial_fit'], 'sphere', 'evidence')['cached'])
        second = self.new_case('repair_002', True)
        receipt = dict(hard_pass=True, review_status='accepted', artifact_hash='accepted', acceptance_profile='exploratory')
        with self.assertRaises(ValueError):
            memory.certify(first['id'], [receipt], case_ids=[first['evidence_case_id']])
        memory.certify(second['id'], [receipt], case_ids=[second['evidence_case_id']])
        memory.query('repair', ['radial_fit'], 'sphere', 'evidence')
        memory.certify(second['id'], [receipt], completed=True, case_ids=[second['evidence_case_id']])
        self.assertFalse(memory.query('repair', ['radial_fit'], 'sphere', 'evidence')['cached'])
        result = memory.detail(second['id'])
        self.assertFalse(result['strict_assembly_certified'])
        self.assertEqual({case['outcome'] for case in result['case_evidence']}, {'failed', 'accepted_in_recorded_scope'})
        self.assertIn('code_withheld', result)

    def test_unknown_remains_unclassified_warning_not_executable(self):
        result = RoleMemory(self.root, 'assembly').remember(self.proposal(['unclassified_xyz']), dict(attempt='new'))
        self.assertEqual(result['classification'], 'pending')
        warning = RoleMemory(self.root, 'assembly').detail('fit_warning')
        self.assertEqual(warning['record_kind'], 'warning')
        self.assertFalse(warning['executable'])

    def test_snapshot_remains_valid_after_new_evidence(self):
        snapshot = frozen_snapshot(self.root)
        self.new_case()
        verify_snapshot(self.root, snapshot)
        self.assertNotEqual(snapshot['revision'], self.library.revision())

    def test_index_rebuild_uses_canonical_records_without_legacy_scan(self):
        revision = self.library.revision()
        head = read(self.library.directory / 'head.json')
        self.library.path(head['index']).unlink()
        with patch('knowledge.store.legacy_records', side_effect=AssertionError('Legacy scan forbidden')):
            self.assertEqual(self.library.rebuild(), revision)
        verify_snapshot(self.root, frozen_snapshot(self.root))

    def test_pointer_only_case_append_cannot_inject_file_or_certification(self):
        memory = RoleMemory(self.root, 'trellis')
        original = memory.lookup('shell_selection_v1')
        record = memory.remember(dict(method_ref=reference(original)), dict(attempt='cleanup_001', hard_pass=True))
        self.assertEqual(len(record['case_ids']), 2)
        memory.certify(record['id'], [dict(hard_pass=True, review_status='accepted', artifact_hash='accepted')],
            case_ids=[record['evidence_case_id']])
        self.assertEqual(memory.lookup(record['id'])['maturity'], 'verified_conditional')
        for extra in (dict(code_path='/tmp/hidden_GT.py'), dict(maturity='validated_on_completed_case')):
            with self.assertRaises(ValueError):
                memory.remember(dict(method_ref=reference(original), **extra), dict(attempt='cleanup_002'))

    def test_pagination_and_link_changes_invalidate_cache(self):
        memory = RoleMemory(self.root, 'assembly')
        for number in range(7):
            memory.remember(dict(self.proposal(), description='Candidate ' + str(number)), dict(attempt=str(number)))
        first = memory.query('repair', ['radial_fit'], 'sphere', 'same')
        self.assertEqual(len(first['methods']), 5)
        self.assertEqual(first['next_offset'], 5)
        self.assertEqual(len(memory.query('repair', ['radial_fit'], 'sphere', 'same', 5)['methods']), 2)
        index = copy.deepcopy(self.library.index())
        entry = self.library.record(reference(first['methods'][0]))
        entry['links'] = [dict(relation='related', target=reference(memory.lookup('fit_warning')))]
        index['entries']['assembly:' + entry['id']] = self.library.meta(entry)
        self.library.commit(index['entries'], index['cases'], index['aliases'])
        self.assertFalse(memory.query('repair', ['radial_fit'], 'sphere', 'same')['cached'])

    def test_conflicting_publication_preserves_published_definition(self):
        source = self.directory / 'conflicting'
        shutil.copytree(self.root, source)
        library = Library(source)
        index = copy.deepcopy(library.index())
        record = library.record(dict(owner='assembly', id='pose'))
        record['description'] = 'A conflicting same-version definition'
        index['entries']['assembly:pose'] = library.meta(record)
        library.commit(index['entries'], index['cases'], index['aliases'])
        result = self.library.publish_from(library)
        self.assertEqual(len(result['conflicts']), 1)
        self.assertEqual(self.library.record(dict(owner='assembly', id='pose'))['description'], 'Owned private instructions')

    def test_parallel_publish_unions_cases_without_downgrade(self):
        copies = [self.directory / name for name in ('copy_one', 'copy_two')]
        for root in copies:
            shutil.copytree(self.root, root)
        records = [RoleMemory(root, 'assembly').remember(self.proposal(), dict(attempt='repair_' + str(index), hard_pass=True))
            for index, root in enumerate(copies)]
        RoleMemory(copies[0], 'assembly').certify(records[0]['id'],
            [dict(hard_pass=True, review_status='accepted', artifact_hash='accepted')], completed=True,
            case_ids=[records[0]['evidence_case_id']])
        with ProcessPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(publish_copy, str(self.root), str(source)) for source in copies]
            self.assertTrue(all(not future.result()['conflicts'] for future in futures))
        self.library.publish_from(Library(copies[1]))
        record = RoleMemory(self.root, 'assembly').lookup(records[0]['id'])
        self.assertEqual(len(record['case_ids']), 2)
        self.assertEqual(record['maturity'], 'validated_on_completed_case')

    def test_actual_legacy_records_all_preserved(self):
        actual = self.directory / 'actual'
        for role in ROLES:
            shutil.copytree(ROOT / 'memory' / role, actual / role, ignore=shutil.ignore_patterns('queries', 'retrieval_usage.json'))
        report = initialize(actual)
        self.assertEqual(report['source_count'], 46)
        self.assertEqual(len(report['mappings']), 46)
        library = Library(actual)
        for mapping in report['mappings']:
            record = library.record(mapping['method_ref'])
            self.assertEqual(record['id'], mapping['legacy_id'])
            self.assertEqual(len(record['case_ids']), 1)
        self.assertTrue(all(library.record(row['method_ref'])['issue_codes'] for row in report['mappings']
            if row['legacy_id'].startswith('experience_')))


class RoutingTests(unittest.TestCase):
    setUp = StructuredTests.setUp
    def controller(self):
        state = State.create(self.directory, dict(case_id='test', attachment_type='spherical_socket_ball', imports={}))
        attempt = state.begin('mm', 'mm', 'default')
        state.produced(attempt, dict(hard_pass=True), {'fixture': 'hash'})
        state.review('mm', 'mm', attempt['artifact_hash'], dict(body_consistency=True, target_intent=True), 'Fixture', [])
        state.data['pending'] = dict(kind='escalation', from_stage='assembly', symptoms=['internal_shell'])
        state.commit()
        return Controller(self.directory)

    def test_handoff_direct_read_counts_as_retrieval(self):
        controller = self.controller()
        result = controller.execute('global', 'lookup_issue', dict(symptoms=['internal_shell'], observed_stage='assembly'))
        ref = result['methods'][0]['ref']
        controller.execute('global', 'consult_role', dict(role='trellis', symptoms=['internal_shell'], method_refs=[ref], target_stage='cleanup'))
        self.assertEqual(controller.state.data['consultation']['stage'], 'cleanup')
        first = controller.execute('trellis', 'read_method', dict(ref=ref))
        self.assertTrue(first['new_information'])
        second = controller.execute('trellis', 'read_method', dict(ref=ref))
        self.assertFalse(second['new_information'])
        rows = controller.state.data['retrievals']
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['scope'], controller.state.scope())
        self.assertEqual(rows[0]['methods'], ['shell_selection_v1'])
        self.assertTrue(routing.retrieved_current(controller.state, 'trellis'))

    def test_feedback_alone_is_not_an_execution_prerequisite(self):
        controller = self.controller()
        controller.state.data['retrievals'].append(dict(kind='method_feedback', role='trellis', scope=controller.state.scope()))
        self.assertFalse(routing.retrieved_current(controller.state, 'trellis'))

    def test_manual_case_reference_is_not_execution_certification(self):
        controller = self.controller()
        self.assertFalse(controller.certifiable_experience(dict(owner='global', evidence_ids=['mm_000'])))
        self.assertFalse(controller.certifiable_experience(dict(owner='mm', execution_backed=False)))
        self.assertTrue(controller.certifiable_experience(dict(owner='mm', execution_backed=True)))

    def test_forwarding_checks_owner_version_and_B_access(self):
        controller = self.controller()
        ref = reference(self.library.record(dict(owner='trellis', id='shell_selection_v1')))
        for arguments in (dict(role='mm', method_refs=[ref]),
                dict(role='trellis', method_refs=[dict(ref, method_version='old')]),
                dict(role='trellis', method_refs=[ref], target_stage='assembly')):
            with self.assertRaises((ValueError, PermissionError)):
                controller.execute('global', 'consult_role', dict(symptoms=['duplicate_shell'], **arguments))
        controller.state.data['diagnostics'].append(dict(id='diagnostic_B', status='completed', B_available=True))
        with self.assertRaises(PermissionError):
            controller.execute('global', 'consult_role', dict(role='mm', symptoms=['missing_target'], evidence_ids=['diagnostic_B']))
        self.assertIsNone(controller.state.data.get('consultation'))

    def test_feedback_suppression_changes_with_evidence_and_rollback(self):
        controller = self.controller()
        ref = reference(self.library.record(dict(owner='trellis', id='shell_selection_v1')))
        controller.execute('global', 'consult_role', dict(role='trellis', symptoms=['internal_shell'], method_refs=[ref]))
        feedback = dict(ref=ref, disposition='inapplicable', reason='No independent components established', evidence_ids=['mm_000'])
        controller.execute('trellis', 'return_advice', dict(advice='Need support diagnosis', evidence_ids=['mm_000'], method_feedback=[feedback]))
        self.assertEqual(controller.execute('global', 'lookup_issue', dict(symptoms=['internal_shell']))['methods'], [])
        old = routing.evidence_key(controller.state)
        controller.state.data['diagnostics'].append(dict(id='diagnostic_new', status='completed', scope=controller.state.scope(), result_hash='new'))
        self.assertNotEqual(old, routing.evidence_key(controller.state))
        self.assertTrue(controller.execute('global', 'lookup_issue', dict(symptoms=['internal_shell']))['methods'])
        before = routing.evidence_key(controller.state)
        controller.state.rollback('global', 'mm', 'Changed evidence', 'Inspect anew')
        self.assertNotEqual(before, routing.evidence_key(controller.state))

    def test_specialist_cannot_route_or_reset_progress_by_lookup(self):
        controller = self.controller()
        before = controller.state.scope()
        controller.state.data['stalled_actions'] = 2
        result = controller.execute('global', 'lookup_issue', dict(symptoms=['internal_shell']))
        controller.state.progress(before, 'lookup_issue', result)
        self.assertEqual(controller.state.data['stalled_actions'], 3)
        controller.execute('global', 'consult_role', dict(role='trellis', symptoms=['internal_shell']))
        with self.assertRaises(PermissionError):
            controller.execute('trellis', 'lookup_issue', dict(symptoms=['internal_shell']))

    def test_legacy_publication_cannot_overwrite_structured_master(self):
        controller = self.controller()
        master = self.directory / 'master'
        shutil.copytree(self.root, master / 'memory')
        before = Library(master / 'memory').revision()
        (self.root / 'structured_v1/head.json').unlink()
        with patch('runtime.HERE', master):
            controller._publish_experience_locked()
        self.assertFalse(read(self.directory / 'memory_publication.json')['published'])
        self.assertEqual(Library(master / 'memory').revision(), before)


if __name__ == '__main__':
    unittest.main()
