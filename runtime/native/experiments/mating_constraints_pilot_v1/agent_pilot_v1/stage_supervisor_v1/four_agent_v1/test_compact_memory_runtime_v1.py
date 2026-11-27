from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from common import HERE, digest, object_hash, read, save
from knowledge import routing
from knowledge.schema import reference
import compact_memory_runtime_v1 as memory
import compact_memory_store_v1 as storage
import fresh_evidence_runtime_v1 as fresh
import test_authored_acceptance_v1 as fixtures
from test_compact_memory_v1 import proposal


class CPUController(fresh.EvidenceMixin, memory.MemoryMixin, fresh.controllers.Controller):
    pass


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE / 'reports')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.master = self.root / 'master'
        library = storage.Library(self.master)
        library.initialize()
        self.method = library.remember('trellis', proposal('Check shells', 'trellis'), {})
        self.mm = library.remember('mm', proposal('Check silhouette', 'mm'), {})
        self.master_patch = patch.object(memory, 'MASTER', self.master)
        self.master_patch.start()
        self.addCleanup(self.master_patch.stop)
        self.fixture = fixtures.IntegrationTests(methodName='runTest')
        self.addCleanup(self.fixture.doCleanups)

        def initialize(initializer):
            def create():
                import run
                directory = Path(initializer())
                shutil.rmtree(directory / 'memory')
                run.copy_tree(HERE / 'memory', directory / 'memory')
                spec, state = read(directory / 'spec.json'), read(directory / 'state.json')
                spec['numerical'] = dict(length_tolerance_mm=.001, full_B_collision_mm3=1e-6)
                state['spec_hash'] = object_hash(spec)
                save(directory / 'spec.json', spec)
                save(directory / 'state.json', state)
                return directory
            return fresh.initialize(create)

        with patch.object(fixtures.policy, 'initialize_authored', initialize), memory.scope():
            self.fixture.setUp()
        self.directory = self.fixture.directory
        self.controller = CPUController(self.directory)
        self.state = self.controller.state

    def test_complete_default_initialization_frozen_verification_and_no_catalogs(self):
        fresh.verify(self.directory)
        memory.verify(self.directory)
        with memory.scope():
            fresh.controllers.verify_run(self.directory)
        self.assertEqual(read(self.directory / 'release.json')['role_catalogs'], {})
        self.assertFalse(list((self.directory / 'memory').glob('*/catalog.json')))
        self.assertIsNotNone(self.state.data['memory_snapshot'])
        self.assertTrue(issubclass(fresh.ResidentController, memory.MemoryMixin))
        self.assertTrue(all(name in fresh.binding()['sources'] for name in memory.FILES))

    def test_cross_stage_route_consultation_and_direct_read_without_requery(self):
        with memory.scope():
            result = routing.lookup(self.controller, ['multilayer'], 'assembly')
            self.assertEqual(result['methods'][0]['ref']['owner'], 'trellis')
            refs, stage = routing.consultation(self.controller, 'trellis', dict(
                method_refs=[storage.stable_ref(self.method)], target_stage='cleanup'))
        self.assertEqual(stage, 'cleanup')
        detail = self.controller.memory('trellis').detail(refs[0])
        self.assertEqual(detail['records_read'], 1)
        routing.remember_reads(self.controller, 'trellis', detail)
        self.assertTrue(routing.retrieved_current(self.state, 'trellis'))
        self.assertEqual(detail['id'], self.method['id'])

    def test_controller_actual_read_remember_feedback_scope_and_prompt(self):
        first = self.controller.execute('mm', 'read_method', dict(ref=storage.stable_ref(self.mm)))
        second = self.controller.execute('mm', 'read_method', dict(ref=first['ref']))
        self.assertTrue(first['new_information'])
        self.assertFalse(second['new_information'])
        self.assertTrue(routing.retrieved_current(self.state, 'mm'))
        self.assertIn(memory.INSTRUCTIONS, self.controller.snapshot('mm')[0]['content'])
        with self.assertRaises(PermissionError):
            self.controller.execute('mm', 'read_method', dict(ref=storage.stable_ref(self.method)))
        self.state.data['diagnostics'].append(dict(id='current_diagnostic', status='completed',
            scope=self.state.scope(), owner='mm', kind='numeric', evidence={}, media=[]))
        self.state.commit()
        result = self.controller.execute('mm', 'remember_experience', dict(method_ref=first['ref'],
            procedure='Use visible outline', evidence_ids=['current_diagnostic']))
        self.assertEqual(result['id'], self.mm['id'])
        self.assertFalse(any(experience.get('case_ids') for experience in self.state.data['experiences']))

    def test_current_execution_binding_invalidates_on_substantive_edit(self):
        receipt = dict(hard_pass=True, review_status='accepted', media=[], evidence={})
        attempt = dict(id='mm_000', status='accepted', stage='mm', receipt=receipt)
        self.state.data['attempts'].append(attempt)
        record = self.controller.memory('mm').remember(dict(method_ref=reference(self.mm)),
            dict(attempt='mm_000', hard_pass=True))
        self.assertTrue(self.controller.verify_execution('mm', reference(record), [receipt], False))
        updated = self.controller.memory('mm').remember(dict(method_ref=reference(record), procedure='New steps'), {})
        self.assertFalse(self.controller.verify_execution('mm', reference(updated), [receipt], False))
        with self.assertRaisesRegex(ValueError, 'execution linkage'):
            self.controller.memory('mm').certify(updated['id'], [receipt], completed=False)

    def test_publication_and_delivery_use_changes_without_portable_master(self):
        self.controller.memory('mm').remember(dict(method_ref=reference(self.mm), procedure='Visible support'), {})
        result = self.controller.publish_experience()
        self.assertTrue(result['published'])
        self.assertEqual(result['changed_methods'], 1)
        self.assertFalse((self.master / 'portable_v1').exists())
        with memory.scope():
            import method_memory_v1
            method_memory_v1.export_library(self.directory / 'memory', self.root / 'delivery')
        self.assertTrue((self.root / 'delivery/mm/methods.json').is_file())

    def test_old_controller_refuses_current_master_publication(self):
        import method_memory_v1
        with patch.object(method_memory_v1, 'MASTER', self.master):
            with self.assertRaisesRegex(ValueError, 'explicitly migrated'):
                method_memory_v1.Controller.publish_experience(self.controller)

    def test_real_cpu_assembly_records_methods_and_publishes_after_global_review(self):
        fixture = self.fixture
        fixture.controller, fixture.state, fixture.backend = self.controller, self.state, self.controller.backend
        fixture.seed()
        fixture.register()
        self.assertTrue(fixture.assembly()['hard_pass'])
        self.assertEqual(fixture.review_assembly()['status'], 'accepted')
        self.controller.execute('global', 'approve_handoff', dict(accepted=True,
            reason='Actual supported interface measured with controls.', version_choice='prefer_current',
            acceptance_review=fixture.acceptance_review()))
        self.assertEqual(self.state.data['status'], 'complete')
        self.controller.certify_experience()
        result = self.controller.publish_experience()
        self.assertTrue(result['published'])
        self.assertGreater(result['changed_methods'], 0)
        self.assertTrue(self.state.data['method_execution_bindings'])
        self.assertIn('completed_run_validated', [row['maturity'] for row in storage.Library(self.master).index()['entries'].values()])
        self.assertFalse((self.master / 'portable_v1').exists())

    def test_delivery_exports_methods_then_prunes_readonly_initial_copy(self):
        import artifact_retention_v1 as retention
        plan = dict(prune=['memory'], artifacts=[], original_status='complete')
        def materialize(run, value):
            retention.export_library(run / 'memory', run / 'delivery/experience')
            save(run / 'delivery/manifest.json', dict(files={}, retained_artifacts=[]))
        with memory.scope(), patch.object(retention, 'checked_run', return_value=self.directory), \
                patch.object(retention, 'protected_runs', return_value=set()), \
                patch.object(retention, 'create_plan', return_value=plan), \
                patch.object(retention, 'materialize', side_effect=materialize), \
                patch.object(retention, 'verify_controls'), patch.object(retention, 'verify_delivery', return_value=0):
            result = retention.compact(self.directory, already_locked=True)
        self.assertEqual(result['status'], 'compacted')
        self.assertFalse((self.directory / 'memory').exists())
        self.assertTrue((self.directory / 'delivery/experience/mm/methods.json').exists())


if __name__ == '__main__':
    unittest.main()
