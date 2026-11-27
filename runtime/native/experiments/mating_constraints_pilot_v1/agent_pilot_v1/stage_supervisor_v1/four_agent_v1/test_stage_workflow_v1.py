import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import trimesh

with patch.object(sys, 'path', list(sys.path)):
    import stage_workflow_v1 as workflow
    import run_stage_workflow_v1 as entry
    import efficient_defaults_v1 as previous_entry
    import original_assembly_v1 as original
    import original_assembly_worker_v1 as worker
    import evidence_dependencies_v1 as dependencies
    from common import HERE, OWNERS, ROLES, STAGES, digest, manifest, object_hash, read, save, verify
    from runtime import Controller as FrozenController
    from state import State as FrozenState
    from workflow_efficiency_v1 import unpack
    from joint_interfaces import candidates
    from test_autonomous import relation, pose, protection


class WorkflowFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        for side in ('A', 'B'):
            (self.directory / ('input_' + side)).mkdir()
        for name in ('A_occluded.png', 'A_visible_white.png'):
            Image.new('RGB', (16, 16), 'brown').save(self.directory / 'input_A' / name)
        Image.new('L', (16, 16), 0).save(self.directory / 'input_A/occluder_mask.png')
        self.moving = trimesh.creation.box(extents=[2., 2., 2.])
        self.fixed = self.moving.copy()
        self.fixed.apply_translation([2., 0., 0.])
        self.fixed.export(self.directory / 'input_B/B_full.ply')
        self.state = FrozenState.create(self.directory, dict(case_id='fixture', intent='Rigid original-body contact.',
            attachment_type='unseen_fixture_relation', generation_authorized=False, imports={},
            v1_collaboration=True, autonomous_tools_v1=True, structure_protection_v1=True))
        for role in ROLES:
            save(self.directory / 'memory' / role / 'catalog.json', dict(methods=[]))
        save(self.directory / 'memory/global/cross_role_index.json', [])
        save(self.directory / 'inputs.json', {side: manifest(self.directory / ('input_' + side)) for side in ('A', 'B')})
        save(self.directory / 'release.json', dict(files={str(HERE / 'runtime.py'): digest(HERE / 'runtime.py')},
            role_catalogs={role: digest(self.directory / 'memory' / role / 'catalog.json') for role in ROLES}))
        workflow.initialize_workflow(lambda: self.directory)
        self.controller = workflow.Controller(self.directory)
        self.state, self.backend = self.controller.state, self.controller.backend

    def seed(self):
        for stage in STAGES[:5]:
            row = dict(id=stage + '_000', stage=stage, owner=OWNERS[stage], status='accepted',
                dependencies={}, artifact_hash=stage, files={}, receipt=dict(hard_pass=True, media=[], evidence={}))
            self.state.data['attempts'].append(row)
            self.state.data['current'][stage] = row['id']
        root = self.backend.root(self.state.latest('solid'))
        (root / original.RAW).parent.mkdir(parents=True)
        np.savez_compressed(root / original.RAW, vertices=self.moving.vertices, faces=self.moving.faces)
        save(root / original.SCALE, dict(scale_mm_per_model_unit=1.))
        current = self.state.latest('solid')
        current.update(files=manifest(root), artifact_hash=object_hash(manifest(root)))
        self.state.data['handoffs'] = dict(mm='mm', trellis=current['artifact_hash'])
        self.state.commit()
        attempt = self.state.begin('assembly', 'candidates', 'novel')
        root = self.backend.prepare(attempt)
        candidates(root, self.state.spec['attachment_type'], relation(self.moving, self.fixed))
        attempt['joint_AB_observed'] = True
        self.state.produced(attempt, dict(hard_pass=True, checks=dict(fixture=True), media=[], evidence={}), manifest(root))
        feedback = dict(usability='usable', severity='normal', hypothesis='Measured surfaces support a rigid trial.',
            repair_direction='Try original geometry without cutting.', preservation_risks='Do not alter A or B.',
            evidence_ids=[attempt['id']])
        self.controller.execute('assembly', 'review_stage', dict(stage='candidates', token=attempt['artifact_hash'],
            verdicts=dict(target_identity=True), reason='Current joint evidence supports this trial.', symptoms=[], downstream_feedback=feedback))

    def assembly(self, translation=None):
        self.controller.execute('assembly', 'retrieve_methods', dict(symptoms=['surface_contact'], offset=0))
        code = "import json\nfrom pathlib import Path\nPath('/work/poses.json').write_text(json.dumps(" + repr([pose(translation)]) + '))\n'
        previous = self.state.latest('assembly')
        plan = None if not previous else dict(cause='The prior pose failed a measured fit check.',
            change='Use a different rigid pose without editing geometry.', expected_check='Independent fit and export checks.',
            evidence_ids=[previous['id']])
        return self.controller.execute('assembly', 'execute_stage', dict(stage='assembly', operation='novel', code=code, plan=plan))

    def review_assembly(self, accepted=True, structure='preserved'):
        attempt = self.state.latest('assembly')
        return self.controller.execute('assembly', 'review_stage', dict(stage='assembly', token=attempt['artifact_hash'],
            verdicts=dict(target_fit=accepted), reason='Review the current independent fit result.', symptoms=[],
            comparison=dict(baseline_version=self.state.data.get('preferred_version'), structure=structure, fit='unknown',
                recommendation='prefer_current' if accepted else 'reject', reason='Use measured rigid/export evidence.',
                evidence_ids=[attempt['id']])))


class OriginalAssemblyTests(WorkflowFixture):
    def test_original_path_finishes_without_repair_or_region_and_still_needs_global(self):
        self.seed()
        self.assertEqual(self.state.next_stage(), 'assembly')
        result = self.assembly()
        self.assertTrue(result['hard_pass'])
        attempt = self.state.latest('assembly')
        root = self.backend.root(attempt)
        self.assertEqual(digest(root / original.RAW), digest(root / original.ALIAS))
        self.assertNotIn('repair', attempt['dependencies'])
        self.assertIsNone(self.state.latest('repair'))
        self.assertEqual(self.state.data['regions'], [])
        self.assertEqual(self.review_assembly()['status'], 'accepted')
        self.assertEqual(self.state.role(), 'global')
        self.assertEqual(self.state.data['status'], 'active')
        self.assertTrue(self.state.data['versions'][-1]['eligible'])
        self.assertIsNone(self.state.data['versions'][-1]['repair_assessment'])
        self.controller.execute('global', 'approve_handoff', dict(accepted=True,
            reason='Independent rigid, export and original-body provenance checks passed.', version_choice='prefer_current'))
        self.assertEqual(self.state.data['status'], 'complete')

    def test_collision_cannot_be_overridden_or_authorize_repair(self):
        self.seed()
        self.assertFalse(self.assembly([.5, 0., 0.])['hard_pass'])
        self.assertEqual(self.review_assembly(accepted=True)['status'], 'rejected')
        self.assertFalse(self.state.data['versions'][-1]['eligible'])
        self.assertEqual(self.state.next_stage(), 'assembly')
        with self.assertRaises(ValueError):
            self.controller.execute('assembly', 'propose_region', dict(proposal={}))
        with self.assertRaises(ValueError):
            self.controller.execute('assembly', 'execute_stage', dict(stage='repair'))

    def test_global_repair_routing_retains_plan_and_region_requirements(self):
        self.seed()
        self.state.data['pending'] = dict(kind='escalation', source_role='assembly', reason='Current evidence needs global routing')
        self.state.commit()
        self.controller.execute('global', 'rollback', dict(target='repair', reason='Investigate supported local editing.',
            directive='Develop an explicit preservation contract before any local editing.'))
        self.assertEqual(self.state.next_stage(), 'repair')
        with self.assertRaisesRegex(ValueError, 'combined repair plan'):
            self.controller.execute('assembly', 'execute_stage', dict(stage='repair', operation='default'))
        self.state.data['pending'] = dict(kind='escalation', source_role='assembly', reason='Upstream needed')
        self.state.rollback('global', 'solid', 'Recheck the upstream body.', 'Inspect original source evidence again.')
        self.assertFalse(self.state.data.get('repair_requested', False))
        self.assertEqual(self.state.next_stage(), 'solid')

    def test_original_version_restore_requires_fresh_assembly_not_fake_repair(self):
        self.seed()
        self.assembly()
        self.review_assembly()
        record = self.state.data['versions'][-1]
        result = self.controller.execute('global', 'restore_version', dict(version_id=record['id'],
            reason='Retain original geometry for another measured assembly.', directive='Recheck rigid placement against the unchanged complete B.'))
        self.assertEqual(result['status'], 'original_restore_requires_fresh_assembly')
        self.assertEqual(self.state.next_stage(), 'assembly')
        self.assertIsNone(self.state.latest('repair'))
        self.assertNotEqual(self.state.data['status'], 'complete')

    def test_no_early_B_no_handoff_and_no_imported_assembly_shortcuts(self):
        with self.assertRaises(PermissionError):
            self.backend.diagnostic('assembly', kind='inspect_b')
        self.seed()
        self.state.data['handoffs'].pop('trellis')
        with self.assertRaisesRegex(ValueError, 'handoffs'):
            self.state.begin('assembly', 'assembly', 'novel')
        self.state.data['handoffs']['trellis'] = 'restored fixture handoff'
        with self.assertRaisesRegex(ValueError, 'fresh pose-only'):
            self.backend.execute('assembly', 'assembly', operation='import')

    def test_independent_worker_binds_every_source_and_keeps_failed_checks(self):
        self.seed()
        attempt = self.state.begin('assembly', 'assembly', 'novel')
        root = self.backend.prepare(attempt)
        settings = dict(root=str(root), stage='assembly', phase='inspect', operation='novel', v1_collaboration=True,
            original_geometry_source=attempt['geometry_source'], **{workflow.POLICY: workflow.policy_binding()})
        for path in (original.ALIAS, original.RAW, original.SCALE, original.CANDIDATES, 'inputs/B_full.ply'):
            with self.subTest(path=path):
                target = root / path
                before = target.read_bytes()
                target.write_bytes(before + b'changed')
                with patch.object(worker.stage_worker, 'main') as inspect:
                    with self.assertRaises(ValueError):
                        worker.run(settings)
                    inspect.assert_not_called()
                target.write_bytes(before)
        save(root / 'inspection/receipt.json', dict(hard_pass=False, checks=dict(collision=False)))
        with patch.object(worker.stage_worker, 'main'):
            worker.run(settings)
        self.assertFalse(read(root / 'inspection/receipt.json')['hard_pass'])

    def test_worker_rejects_drift_during_inspection_and_unbound_jobs(self):
        self.seed()
        attempt = self.state.begin('assembly', 'assembly', 'novel')
        root = self.backend.prepare(attempt)
        settings = dict(root=str(root), stage='assembly', phase='inspect', operation='novel', v1_collaboration=True,
            original_geometry_source=attempt['geometry_source'], **{workflow.POLICY: workflow.policy_binding()})
        with patch.object(worker.stage_worker, 'main', side_effect=lambda settings: (root / original.ALIAS).write_bytes(b'changed')):
            with self.assertRaisesRegex(ValueError, 'source changed'):
                worker.run(settings)
        for field, value in (('stage', 'repair'), ('phase', 'other'), ('v1_collaboration', False), (workflow.POLICY, None)):
            with self.subTest(field=field), patch.object(worker.stage_worker, 'main') as inspect:
                with self.assertRaises(ValueError):
                    worker.run(dict(settings, **{field: value}))
                inspect.assert_not_called()

    def test_changed_B_cannot_be_rebound_as_a_new_original_source(self):
        self.seed()
        (self.directory / 'input_B/B_full.ply').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Frozen original B'):
            self.state.begin('assembly', 'assembly', 'novel')
        self.assertIsNone(self.state.latest('assembly'))

    def test_failed_worker_can_be_rejected_without_fabricating_a_comparison(self):
        self.seed()
        attempt = self.state.begin('assembly', 'assembly', 'novel')
        root = self.backend.prepare(attempt)
        self.state.produced(attempt, dict(hard_pass=False, checks=dict(worker_completed=False),
            media=[], evidence=dict(error_type='fixture')), manifest(root))
        result = self.controller.execute('assembly', 'review_stage', dict(stage='assembly', token=attempt['artifact_hash'],
            verdicts=dict(target_fit=False), reason='No valid measured output was produced.', symptoms=['worker_failed']))
        self.assertEqual(result['status'], 'rejected')
        self.assertEqual(self.state.data.get('versions', []), [])
        self.assertEqual(self.state.next_stage(), 'assembly')

    def test_explicit_repair_branch_still_runs_original_protection_and_final_review(self):
        self.seed()
        self.state.data['pending'] = dict(kind='escalation', source_role='assembly', reason='Exercise the approved edit branch.')
        self.controller.execute('global', 'rollback', dict(target='repair', reason='Exercise an explicitly approved baseline.',
            directive='Freeze a preservation plan before allowing any repair execution.'))
        proposal = dict(coordinate_frame='A_native_mm', model_hash=self.backend.model_hash(),
            volumes=[dict(type='box', bounds_mm=[[-2, -2, -2], [2, 2, 2]])],
            reason='Explicitly authorized fixture for the full preservation path.', evidence_ids=['candidates_000'],
            repair_plan=dict(problem='Verify the retained repair route.', cause='No cutting is justified in this fixture.',
                change='Use the explicitly approved identity operation.', preserve=['All original material'],
                expected_benefit='Check the unchanged legacy approval and protection path.', risks='No material removal is permitted.',
                validation=['Preserve original material'], exit_condition='Reject any measured material change.',
                execution=dict(operation='default', parameters=dict(repair_operation='identity')), structure_contract=protection()))
        result = self.controller.execute('assembly', 'propose_region', dict(proposal=proposal))
        self.controller.execute('global', 'review_region', dict(region_id=result['region']['region_id'], accepted=True,
            reason='Preservation and verification remain explicit.',
            plan_checks=dict(cause_supported=True, preservation_addressed=True, verification_executable=True)))
        self.controller.execute('assembly', 'execute_stage', dict(stage='repair', operation='approved'))
        repair = self.state.latest('repair')
        self.assertTrue(repair['receipt']['hard_pass'])
        self.assertTrue(repair['receipt']['repair_comparison']['structure_guard']['passed'])
        region = self.state.data['regions'][-1]
        self.controller.execute('assembly', 'review_stage', dict(stage='repair', token=repair['artifact_hash'],
            verdicts=dict(edit_fidelity=True), reason='Independent preservation checks passed.', symptoms=[],
            repair_assessment=dict(plan_id=region['repair_plan']['plan_id'], preservation='preserved',
                checks={item: 'pass' for item in region['repair_plan']['validation']}, reason='Review current measurements.')))
        self.assertTrue(self.assembly()['hard_pass'])
        self.assertNotIn('geometry_source', self.state.latest('assembly'))
        self.review_assembly()
        self.controller.execute('global', 'approve_handoff', dict(accepted=True,
            reason='Original protection and assembly checks passed.', version_choice='prefer_current'))
        self.assertEqual(self.state.data['status'], 'complete')


class PackageTests(WorkflowFixture):
    def package(self, steps, role='mm'):
        return self.controller.execute(role, 'execute_stage', dict(stage=self.state.next_stage(),
            operation='work_package', parameters=dict(steps=steps)))

    def step(self, action, **arguments):
        return dict(action=action, arguments=arguments)

    def review_fixture(self, stage='cleanup', hard_pass=True):
        self.seed()
        for name in STAGES[STAGES.index(stage) + 1:]:
            self.state.data['current'][name] = None
        attempt = self.state.latest(stage)
        attempt.update(status='awaiting_review', files={}, receipt=dict(hard_pass=hard_pass, media=[], evidence={}))
        self.state.commit()
        rubric = dict(preservation=True) if stage == 'cleanup' else dict(material_structure=True)
        return self.step('review_stage', stage=stage, token=attempt['artifact_hash'], verdicts=rubric,
            reason='Review the already visible fixture evidence.', symptoms=[])

    def test_read_only_package_keeps_each_original_authorization_and_no_progress(self):
        before = self.state.scope()
        result = self.package([self.step('retrieve_methods', symptoms=['unknown'], offset=0),
            self.step('inspect_provenance', stages=['mm'])])
        self.assertEqual(result['status'], 'work_package_completed')
        self.assertEqual(len(result['steps']), 2)
        self.assertEqual(self.state.scope(), before)
        self.assertFalse(result['new_evidence'])

    def test_review_then_next_default_is_one_package_but_fresh_result_is_not_reviewed(self):
        review = self.review_fixture()
        with patch.object(self.backend, 'execute', return_value=dict(status='awaiting_review', new_evidence=True)) as execute:
            result = self.package([review, self.step('execute_stage', stage='scale', operation='default')], 'trellis')
            execute.assert_called_once_with('trellis', stage='scale', operation='default')
        self.assertEqual(result['status'], 'work_package_completed')
        self.assertEqual(self.state.latest('cleanup')['status'], 'accepted')

    def test_rejected_review_and_global_handoff_stop_following_steps(self):
        review = self.review_fixture(hard_pass=False)
        with patch.object(self.backend, 'execute') as execute:
            result = self.package([review, self.step('execute_stage', stage='scale', operation='default')], 'trellis')
            execute.assert_not_called()
        self.assertEqual(result['status'], 'work_package_stopped')
        self.assertEqual(len(result['steps']), 1)

    def test_handoff_is_not_crossed_and_stale_token_never_executes(self):
        review = self.review_fixture(stage='solid')
        with patch.object(self.backend, 'execute') as execute:
            result = self.package([review, self.step('execute_stage', stage='candidates', operation='default')], 'trellis')
            execute.assert_not_called()
        self.assertEqual(result['status'], 'work_package_stopped')
        self.assertEqual(self.state.role(), 'global')

    def test_unseen_review_nested_package_new_code_and_cross_role_are_rejected(self):
        invalid = [
            [self.step('execute_stage', stage='mm'), self.step('review_stage', stage='mm')],
            [self.step('review_stage', stage='mm'), self.step('execute_stage', stage='trellis', operation='work_package')],
            [self.step('review_stage', stage='mm'), self.step('execute_stage', stage='trellis', operation='novel', code='unsafe')],
            [self.step('retrieve_methods', symptoms=[]), self.step('approve_handoff', accepted=True)],
            [self.step('retrieve_methods', symptoms=[])],
        ]
        for steps in invalid:
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                self.package(steps)
        with self.assertRaises(PermissionError):
            self.package([self.step('retrieve_methods', symptoms=[])] * 2, role='global')
        self.assertEqual(self.state.data.get('work_packages', []), [])

    def test_failed_second_step_retains_first_without_retry(self):
        result = self.package([self.step('inspect_provenance', stages=['mm']),
            self.step('inspect_provenance', stages=['assembly'])])
        self.assertEqual(result['status'], 'work_package_stopped')
        self.assertEqual([step['status'] for step in result['steps']], ['completed', 'rejected'])
        self.assertEqual(len(self.state.data['work_packages']), 1)

    def test_stale_review_token_does_not_mutate_or_execute(self):
        review = self.review_fixture()
        review['arguments']['token'] = 'stale'
        with patch.object(self.backend, 'execute') as execute:
            result = self.package([review, self.step('execute_stage', stage='scale', operation='default')], 'trellis')
            execute.assert_not_called()
        self.assertEqual(result['status'], 'work_package_stopped')
        self.assertEqual(self.state.latest('cleanup')['status'], 'awaiting_review')

    def test_original_budget_stops_the_next_execution(self):
        review = self.review_fixture()
        with patch('resource_budget.check', return_value=dict(limit='fixture_budget', allowed=1, observed=1)), patch.object(self.backend, 'execute') as execute:
            result = self.package([review, self.step('execute_stage', stage='scale', operation='default')], 'trellis')
            execute.assert_not_called()
        self.assertEqual(self.state.data['status'], 'paused_resource_budget')
        self.assertEqual(result['status'], 'work_package_stopped')

    def test_process_interruption_retains_started_step_for_original_transaction_guard(self):
        with patch.object(self.backend, 'provenance', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.package([self.step('inspect_provenance', stages=['mm'])] * 2)
        record = read(self.directory / 'state.json')['work_packages'][-1]
        self.assertEqual(record['status'], 'running')
        self.assertEqual(record['steps'][0]['status'], 'started')


class DependencyTests(WorkflowFixture):
    def test_real_trusted_B_job_is_reused_after_review_scope_changes(self):
        self.seed()
        measured = self.backend.diagnostic('assembly', kind='inspect_b')
        self.assertTrue(measured['independently_verified'])
        self.assertIn('dependency_basis', measured)
        self.state.latest('candidates')['status'] = 'awaiting_review'
        with patch.object(original.PreparationBackend, 'diagnostic') as execute:
            reused = self.backend.diagnostic('assembly', kind='inspect_b')
            execute.assert_not_called()
        self.assertEqual(measured['findings'], reused['findings'])
        self.assertFalse(reused['new_evidence'])

    def measured_B(self):
        identity = 'diagnostic_%03d' % len(self.state.data['diagnostics'])
        root = self.directory / 'diagnostics' / identity / 'workspace/cases/fixture'
        (root / 'inputs').mkdir(parents=True)
        (root / 'inputs/B_full.ply').write_bytes((self.directory / 'input_B/B_full.ply').read_bytes())
        Image.new('RGB', (4, 4), 'white').save(root / 'view.png')
        (root / 'B_inspection').mkdir()
        Image.new('RGB', (4, 4), 'white').save(root / 'B_inspection/mesh_views.jpg')
        findings = dict(volume_mm3=8., media=[str(root / 'B_inspection/mesh_views.jpg')])
        save(root / 'B_diagnosis.json', findings)
        record = dict(id=identity, owner='assembly', status='completed', stage=self.state.next_stage(),
            scope=self.state.scope(), root=str(root), signature=identity, B_available=True,
            independently_verified=True, findings=findings, result_hash=object_hash(findings))
        self.state.data['diagnostics'].append(record)
        return dict(record, new_evidence=True)

    def test_unchanged_B_rebinds_across_A_state_changes_without_new_progress(self):
        self.seed()
        original_result = dependencies.inspect_b(self.backend, 'assembly', self.measured_B)
        self.state.latest('solid')['artifact_hash'] = 'different-A'
        with patch.object(self, 'measured_B') as measure:
            result = dependencies.inspect_b(self.backend, 'assembly', measure)
            measure.assert_not_called()
        self.assertEqual(result['scope'], self.state.scope())
        self.assertEqual(result['dependency_reuse_of'], original_result['id'])
        self.assertFalse(result['new_evidence'])
        self.assertFalse(result['new_information'])
        self.assertEqual(result['findings'], original_result['findings'])
        self.state.progress(self.state.scope(), 'inspect_B', result)
        self.assertEqual(self.state.data['stalled_actions'], 1)

    def test_B_type_and_version_changes_miss_and_damaged_evidence_rejects(self):
        self.seed()
        result = dependencies.inspect_b(self.backend, 'assembly', self.measured_B)
        basis = dependencies.b_basis(self.state)
        with patch.object(dependencies, 'b_basis', return_value=dict(basis, B_files={'changed': 'hash'})):
            with patch.object(self, 'measured_B', return_value=dict(status='failed')) as measure:
                dependencies.inspect_b(self.backend, 'assembly', measure)
                measure.assert_called_once()
        for key in ('attachment_type', 'frozen_code'):
            with patch.object(dependencies, 'b_basis', return_value=dict(basis, **{key: 'changed'})):
                with patch.object(self, 'measured_B', return_value=dict(status='failed')) as measure:
                    dependencies.inspect_b(self.backend, 'assembly', measure)
                    measure.assert_called_once()
        save(Path(result['root']) / 'B_diagnosis.json', dict(forged=True))
        with self.assertRaisesRegex(ValueError, 'Frozen artifact changed'):
            dependencies.inspect_b(self.backend, 'assembly', self.measured_B)

    def test_closed_gate_and_other_roles_cannot_read_reusable_B(self):
        self.seed()
        dependencies.inspect_b(self.backend, 'assembly', self.measured_B)
        for role in ('mm', 'trellis', 'global'):
            with self.subTest(role=role), self.assertRaises(PermissionError):
                dependencies.inspect_b(self.backend, role, self.measured_B)
        self.state.data['handoffs'].pop('trellis')
        with self.assertRaises(PermissionError):
            dependencies.inspect_b(self.backend, 'assembly', self.measured_B)


class EntryTests(WorkflowFixture):
    def test_policy_freeze_and_old_controllers_cannot_run_new_entry(self):
        release = read(self.directory / 'release.json')
        for filename, checksum in release['files'].items():
            self.assertEqual(digest(filename), checksum)
        for name in ('original_assembly_v1.py', 'stage_work_package_v1.py', 'evidence_dependencies_v1.py'):
            self.assertIn(str(HERE / name), release['files'])
        with self.assertRaisesRegex(ValueError, 'historical/custom'):
            previous_entry.Controller(self.directory)
        before = manifest(self.directory)
        with self.assertRaises(ValueError):
            workflow.initialize_workflow(lambda: self.directory)
        verify(self.directory, before)

    def test_workflow_binding_drift_rejects_without_writes(self):
        before = manifest(self.directory)
        with patch.object(workflow, 'INSTRUCTIONS', workflow.INSTRUCTIONS + 'changed'):
            with self.assertRaisesRegex(ValueError, 'explicitly bound'):
                workflow.Controller(self.directory)
        verify(self.directory, before)

    def test_snapshots_keep_original_images_and_numeric_fields_and_original_live(self):
        self.assertIs(workflow.Controller.live, FrozenController.live)
        baseline = workflow.GeometryController(self.directory)
        for role in ROLES:
            old = baseline.snapshot(role)
            actual = self.controller.snapshot(role)
            decoded = json.loads(actual[1]['content'][0]['text'])
            if role in ('global', 'assembly'):
                decoded = unpack(decoded)
                decoded.pop('action_readiness')
            decoded.pop('stage_workflow')
            self.assertEqual(decoded, json.loads(old[1]['content'][0]['text']))
            self.assertEqual(actual[1]['content'][1:], old[1]['content'][1:])
            self.assertTrue(actual[0]['content'].startswith(old[0]['content']))

    def test_initializers_and_status_are_model_free(self):
        with patch.object(entry, 'initialize_workflow') as initialize:
            entry.main(['init-new', '--preview', '/fixture', '--gpu', '3', '--run-name', 'example_v1'])
            initialize.assert_called_once_with(entry.initialize_approved, Path('/fixture'), '3', 'example_v1')
        with patch.object(entry, 'HERE', self.directory), patch.object(entry, 'read', return_value={}), \
                patch.object(entry, 'HistoricalState', return_value=Mock(data=dict(status='complete', pending=None))), \
                patch.object(entry, 'Controller') as controller, patch('builtins.print'):
            entry.main(['status', '--run-name', 'example_v1', '--send'])
            controller.assert_not_called()


if __name__ == '__main__':
    unittest.main()
