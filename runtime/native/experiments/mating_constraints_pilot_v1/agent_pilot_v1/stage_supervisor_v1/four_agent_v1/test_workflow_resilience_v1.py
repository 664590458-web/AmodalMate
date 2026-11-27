from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
import json
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from common import HERE, digest, manifest, object_hash, read, save
from state import State
import diagnostic_delivery_v1 as media
import resumable_storage_v1 as storage
import workflow_resilience_v1 as policy
import test_legacy_runtime_recovery_v1 as legacy_fixture
import test_stability_reliability_v1 as media_fixture
from ops import continue_workflow_resilience_v1 as entry


class StorageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'input_A/model.npz'
        self.source.parent.mkdir()
        self.source.write_bytes(b'unchanged model' * 10000)
        self.input_hash = digest(self.source)
        save(self.root / 'inputs.json', {'A': {'model.npz': self.input_hash}})
        self.workspace = self.root / 'diagnostics/diagnostic_000/workspace/cases/fixture'
        self.copied = self.workspace / 'inputs/model.npz'
        self.copied.parent.mkdir(parents=True)
        shutil.copy2(self.source, self.copied)
        self.sandbox = self.root / 'diagnostics/diagnostic_000/sandbox'
        self.sandbox.mkdir()
        (self.sandbox / 'program.py').write_text('print("diagnostic method")')
        save(self.sandbox / 'work/diagnosis.json', {'measured': True})
        save(self.workspace / 'diagnosis.json', {'measured': True})
        self.diagnostic = dict(id='diagnostic_000', status='completed', root=str(self.workspace),
            artifact_files=manifest(self.sandbox))
        self.state = SimpleNamespace(directory=self.root, spec={'case_id':'fixture'},
            data={'status':'paused_needs_evidence', 'attempts':[], 'diagnostics':[self.diagnostic]})
        save(self.root / 'state.json', self.state.data)

    def test_only_verified_input_copies_removed_and_pause_remains_resumable(self):
        before = digest(self.root / 'state.json')
        original_artifacts = manifest(self.sandbox)
        result = storage.compact_copies(self.state)
        self.assertGreater(result['released_bytes'], 0)
        self.assertFalse(self.copied.exists())
        self.assertEqual(digest(self.source), self.input_hash)
        self.assertEqual(manifest(self.sandbox), original_artifacts)
        self.assertTrue((self.workspace / 'diagnosis.json').exists())
        self.assertEqual(digest(self.root / 'state.json'), before)
        self.assertFalse((self.root / 'storage_archive.json').exists())
        self.assertEqual(storage.compact_copies(self.state)['removed_files'], 0)

    def test_dry_run_preserves_every_file(self):
        result = storage.compact_copies(self.state, dry_run=True)
        self.assertEqual(result['candidate_files'], 1)
        self.assertEqual(result['removed_files'], 0)
        self.assertTrue(self.copied.exists())
        self.assertFalse((self.root / 'storage_maintenance.json').exists())

    def test_changed_original_or_unique_copy_is_never_deleted(self):
        self.source.write_bytes(b'changed actual source')
        self.assertEqual(storage.compact_copies(self.state)['removed_files'], 0)
        self.assertTrue(self.copied.exists())

    def test_running_diagnostic_is_not_cleaned(self):
        self.diagnostic['status'] = 'running'
        self.assertEqual(storage.compact_copies(self.state)['removed_files'], 0)
        self.assertTrue(self.copied.exists())

    def test_unique_workspace_output_and_attempt_geometry_preserved(self):
        unique = self.workspace / 'outputs/new_candidate.npz'
        unique.parent.mkdir()
        unique.write_bytes(b'unique output')
        storage.compact_copies(self.state)
        self.assertTrue(unique.exists())

    def test_symlink_and_wrong_workspace_are_not_followed(self):
        self.copied.unlink()
        self.copied.symlink_to(self.source)
        self.assertEqual(storage.compact_copies(self.state)['removed_files'], 0)
        self.assertTrue(self.source.exists())
        self.diagnostic['root'] = '/outside/workspace'
        self.assertEqual(storage.compact_copies(self.state)['skipped'][0]['reason'], 'workspace_binding_changed')


class MediaTests(unittest.TestCase):
    setUp = media_fixture.MediaTests.setUp

    def test_images_alias_delivers_real_pixels_without_rewriting_old_findings(self):
        self.diagnostic['findings'] = {'images':['/work/view.png']}
        before = copy.deepcopy(self.diagnostic)
        messages = [{'content':'policy'}, {'content':[]}]
        media.append_images(messages, self.state, 'assembly')
        self.assertEqual(len([row for row in messages[1]['content'] if row['type']=='input_image']), 1)
        self.assertIn('delivered', messages[1]['content'][-1]['text'])
        self.assertEqual(self.diagnostic, before)
        media.append_images(messages, self.state, 'assembly')
        self.assertEqual(len([row for row in messages[1]['content'] if row['type']=='input_image']), 1)

    def test_global_receives_only_explicitly_referenced_current_a_only_trellis_images(self):
        self.diagnostic.update(owner='trellis', B_available=False)
        self.assertEqual(media.collect(self.state,'global')[0], [])
        self.state.data['pending'] = {'evidence_ids':[self.diagnostic['id']]}
        self.assertEqual(len(media.collect(self.state,'global')[0]), 1)
        self.assertEqual(len(media.collect(self.state,'trellis')[0]), 1)
        self.assertEqual(media.collect(self.state,'mm')[0], [])

    def test_hash_or_path_failure_has_an_explicit_delivery_failure_receipt(self):
        self.diagnostic['artifact_files']['work/view.png'] = 'changed'
        images, receipt = media.collect(self.state,'assembly')
        self.assertEqual(images, [])
        self.assertEqual(receipt['status'], 'delivery_failed')
        self.assertEqual(receipt['errors'][0]['reason'], 'artifact_hash_mismatch')

    def test_reference_does_not_authorize_b_for_upstream_roles(self):
        self.state.data['pending'] = {'evidence_ids':[self.diagnostic['id']]}
        self.diagnostic['owner'] = 'trellis'
        self.assertEqual(media.collect(self.state,'trellis')[0], [])
        self.state.data['handoffs'] = {}
        self.assertEqual(media.collect(self.state,'global')[0], [])

    def test_stale_scope_and_symlink_cannot_be_displayed(self):
        self.diagnostic['scope'] = 'old'
        self.assertEqual(media.collect(self.state,'assembly')[0], [])
        self.diagnostic['scope'] = 'current'
        original = self.image.with_name('original.png')
        self.image.rename(original)
        self.image.symlink_to(original)
        self.assertEqual(media.collect(self.state,'assembly')[0], [])


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(directory=HERE, spec={}, commit=Mock(), scope=lambda:'current', next_stage=lambda:'trellis',
            data=dict(current={'mm':'mm_000','trellis':'trellis_000'}, diagnostics=[], pending=None, transactions=[]))
        self.state.role = lambda:'global' if self.state.data['pending'] else 'trellis'

        class Tail:
            def execute(inner, role, action, args):
                if action == 'diagnose':
                    inner.state.data['diagnostics'].append(dict(id='diagnostic_%03d'%len(inner.state.data['diagnostics']),
                        scope='current', owner=role, status='completed'))
                elif action == 'resume_specialist':
                    inner.state.data['pending'] = None
                return {'status':'active','new_evidence':action=='diagnose'}

        class Controller(policy.ResilienceMixin, Tail):
            pass

        self.controller = Controller.__new__(Controller)
        self.controller.state = self.state
        for scope in [patch.object(policy,'verify_binding',return_value={}), patch.object(policy,'compact_copies')]:
            scope.start()
            self.addCleanup(scope.stop)

    def test_three_diagnostics_route_existing_global_coordination_without_acceptance(self):
        for unused in range(3):
            self.controller.execute('trellis','diagnose',{})
        for unused in range(3):
            self.controller.execute('trellis','read_diagnostic',{})
        result = self.controller.execute('trellis','diagnose',{})
        self.assertEqual(result['status'],'global_coordination_required')
        self.assertEqual(len(self.state.data['diagnostics']),3)
        self.assertEqual(self.state.data['pending']['kind'],'diagnostic_progress_review')

    def test_global_extension_is_once_and_specific_then_new_mesh_resets_window(self):
        self.test_three_diagnostics_route_existing_global_coordination_without_acceptance()
        arguments = dict(directive='Measure current supported junction once.', diagnostic_extension={
            'question':'Determine which supported surface bounds this one ambiguous opening.', 'evidence_ids':['trellis_000']})
        self.controller.execute('global','resume_specialist',arguments)
        self.controller.execute('trellis','diagnose',{})
        self.controller.execute('trellis','diagnose',{})
        self.assertEqual(self.controller.execute('trellis','diagnose',{})['status'],'global_coordination_required')
        with self.assertRaises(ValueError):
            self.controller.execute('global','resume_specialist',arguments)
        self.state.data.update(pending=None)
        self.state.data['current']['trellis']='trellis_001'
        self.controller.execute('trellis','diagnose',{})
        self.assertEqual(self.controller.diagnostic_window()[1]['count'],1)

    def test_geometry_hypothesis_keeps_assumptions_explicit_and_cannot_accept(self):
        value=dict(supported_structure='The current visible contours support an open channel body.',
            uncertain_dimensions=['Wall thickness is a trial assumption, not hidden-GT measurement.'],
            preservation='Preserve measured outer faces and material continuity of the original body.',evidence_ids=['trellis_000','mm_000'])
        result=self.controller.hypothesis(value,'trellis')
        self.assertEqual(result,value)
        self.assertNotIn('accepted',str(self.state.data))
        value['evidence_ids']=['unknown_gt']
        with self.assertRaises(ValueError):
            self.controller.hypothesis(value,'trellis')

    def test_acceptance_execution_failure_is_not_a_collision_verdict(self):
        attempt=dict(id='assembly_000',stage='assembly',receipt={'hard_pass':False,
            'checks':{'worker_completed':False},'evidence':{'reason':'Acceptance execution failed without retry: script_failed ValueError'}})
        self.assertEqual(policy.acceptance_execution_failure(attempt)['geometry_verdict'],'not_established')
        attempt['receipt']['checks']['worker_completed']=True
        self.assertIsNone(policy.acceptance_execution_failure(attempt))


class NewRunTests(unittest.TestCase):
    def setUp(self):
        self.fixture = media_fixture.body_fixture.BodyReviewTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_new_initializer_freezes_policy_and_all_four_role_snapshots(self):
        directory = policy.initialize_review(lambda: self.fixture.directory)
        controller = policy.Controller(directory)
        self.assertIsInstance(controller.backend, policy.BackendMixin)
        self.assertEqual(read(directory / 'spec.json')[policy.POLICY], policy.policy_binding())
        release = read(directory / 'release.json')
        for name in policy.FILES:
            self.assertEqual(release['files'][str(HERE / name)], digest(HERE / name))
        for role in ('mm', 'trellis', 'assembly', 'global'):
            messages = controller.snapshot(role)
            self.assertIn('SUPPORTED BODY STRUCTURE', messages[0]['content'])
            self.assertIn('whole-occlusion replacement', messages[0]['content'])
            receipts = [json.loads(row['text'])['diagnostic_media_delivery']
                for row in messages[1]['content'] if row.get('type') == 'input_text'
                and row.get('text', '').startswith('{"diagnostic_media_delivery"')]
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]['status'], 'no_current_authorized_images')


class IntegrationTests(unittest.TestCase):
    setUp = legacy_fixture.RecoveryTests.setUp
    seed = legacy_fixture.RecoveryTests.seed
    prepare_legacy = legacy_fixture.RecoveryTests.prepare_legacy
    register = legacy_fixture.RecoveryTests.register
    assembly = legacy_fixture.RecoveryTests.assembly
    review_assembly = legacy_fixture.RecoveryTests.review_assembly
    acceptance_review = legacy_fixture.RecoveryTests.acceptance_review

    def review_authorization(self):
        destination=policy.review.record_directory(self.directory)
        save(destination/'authorization.json',dict(run=str(self.directory.resolve()),user_authorization='Synthetic explicit migration',
            binding=policy.review.policy_binding(),family='legacy',spec_sha256=digest(self.directory/'spec.json'),
            release_sha256=digest(self.directory/'release.json'),state_sha256_before=digest(self.directory/'state.json')))

    def prepare(self):
        self.prepare_legacy()
        self.state.data.update(status='paused_needs_evidence')
        self.state.commit()
        self.review_authorization()
        allowance=dict(model_requests=40,reported_tokens=2000000,elapsed_seconds=2700)
        entry.authorize(self.directory,'Explicit test continuation',allowance)
        self.controller=entry.activate(self.directory)
        self.state,self.backend=self.controller.state,self.controller.backend

    def test_actual_diagnostic_can_be_read_and_reused_after_copy_cleanup(self):
        self.prepare()
        controls={name:digest(self.directory/name) for name in ('spec.json','release.json')}
        self.controller.execute('assembly','diagnose',dict(reason='Current full B diagnostic without geometry change.',
            code='import json\nfrom pathlib import Path\njson.dump({"B_present":Path("/input/inputs/B_full.ply").exists()},open("/work/diagnosis.json","w"))\n'))
        diagnostic=self.state.data['diagnostics'][-1]
        self.assertEqual(diagnostic['status'],'completed')
        self.assertTrue(diagnostic['findings']['B_present'])
        self.assertTrue((self.directory/'storage_maintenance.json').exists())
        readback=self.backend.read_diagnostic('assembly',diagnostic['id'])
        self.assertTrue(readback['findings']['B_present'])
        self.assertTrue(self.backend.trial_sources('assembly',[diagnostic['id']]))
        self.assertEqual(controls,{name:digest(self.directory/name) for name in controls})
        self.assertEqual(policy.activation(self.directory)['effective_limits'],self.state.spec['resource_limits'])

    def test_actual_assembly_still_requires_independent_inspection_and_final_global_review(self):
        self.prepare()
        self.register()
        self.assertTrue(self.assembly()['hard_pass'])
        self.assertEqual(self.state.latest('assembly')['status'],'awaiting_review')
        self.assertEqual(self.review_assembly()['status'],'accepted')
        self.controller.execute('global','approve_handoff',dict(accepted=True,version_choice='prefer_current',
            reason='Synthetic measured assembly with full independent review.',acceptance_review=self.acceptance_review()))
        self.assertEqual(self.state.data['status'],'complete')

    def test_pending_legacy_cpu_interruption_uses_direct_bound_activation(self):
        self.prepare_legacy(activate=False)
        state=State(self.directory)
        state.data.update(status='active',pending=None)
        state.data['transactions'].append(dict(id=1,status='started',role='assembly',action='execute_stage',
            arguments={'stage':'assembly'},started_at=time.time()-100))
        state.data['attempts'].append(dict(id='assembly_001',stage='assembly',owner='assembly',operation='novel',status='running',files={}))
        state.data['current']['assembly']='assembly_001'
        state.commit()
        save(self.directory/'attempts/assembly_001/workspace/cases'/state.spec['case_id']/'partial.json',{'interrupted':True})
        destination=policy.legacy.record_directory(self.directory)
        authorization=read(destination/'authorization.json')
        authorization.update(interrupted_cpu_assembly=True,state_sha256_before=digest(self.directory/'state.json'))
        save(destination/'authorization.json',authorization)
        self.review_authorization()
        entry.authorize(self.directory,'Explicitly continue previously authorized terminated CPU work',
            dict(model_requests=12,reported_tokens=650000,elapsed_seconds=1200))
        controller=entry.activate(self.directory)
        self.assertEqual(controller.state.latest('assembly')['status'],'rejected')
        self.assertFalse(controller.state.latest('assembly')['receipt']['evidence']['geometry_assessed'])
        self.assertEqual(controller.state.role(),'global')

    def test_entry_uses_resilience_for_all_new_run_modes(self):
        from ops import workflow_resilience_entry_v1 as launcher
        def check(arguments):
            self.assertIs(launcher.original.policy,policy)
            self.assertIs(launcher.original.LiveController,launcher.LiveController)
            self.assertEqual(launcher.original.__file__,launcher.__file__)
            return arguments
        with patch.object(launcher.original,'main',side_effect=check):
            for mode in ('single','confirmed','batch','serial'):
                self.assertEqual(launcher.main([mode]),[mode])

    def test_accepted_upstream_legacy_case_does_not_require_a_missing_mm_authorization(self):
        self.prepare_legacy()
        self.state.data.update(status='paused_needs_evidence')
        self.state.commit()
        record=entry.authorize(self.directory,'Continue an assembly-only legacy case explicitly',
            dict(model_requests=12,reported_tokens=650000,elapsed_seconds=1200))
        self.assertFalse(record['base']['use_mm_review'])
        controller=entry.activate(self.directory)
        self.assertEqual(controller.state.data['status'],'active')


if __name__ == '__main__':
    unittest.main()
