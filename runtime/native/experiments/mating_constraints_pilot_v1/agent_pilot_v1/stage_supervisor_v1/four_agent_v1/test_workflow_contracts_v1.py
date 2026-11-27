from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from common import HERE, PROJECT, OWNERS, ROLES, RUBRICS, manifest, object_hash, read, save
import workflow_actions_v1 as actions
import workflow_contracts_v1 as contracts
import workflow_recovery_v1 as recovery
import workflow_queue_v1 as queue


def state_for(stage='mm', pending=None, status='awaiting_review'):
    attempt = dict(id=stage + '_000', stage=stage, owner=OWNERS[stage], status=status,
        artifact_hash='current', receipt=dict(hard_pass=True))
    data = dict(status='active', current={stage: attempt['id']}, pending=pending, attempts=[attempt],
        transactions=[], diagnostics=[], handoffs={}, histories={role: [] for role in ROLES})
    return SimpleNamespace(data=data, spec={}, next_stage=lambda: stage,
        role=lambda: 'global' if data.get('pending') else OWNERS[stage],
        latest=lambda name: attempt if name == stage else None, scope=lambda: 'same-evidence', commit=Mock())


def body(regularity=False):
    result = dict(classification='consistent', evidence='The current visible body and principal opening remain coherent.',
        repair_action='none')
    if regularity:
        result['regularity_review'] = dict(applicability='not_applicable',
            visible_basis='Synthetic CPU fixture has no supported hidden symmetry constraint.',
            completion_match='uncertain', comparison='No supported structural discrepancy in this synthetic completion.', decision='keep')
    return result


def review(state):
    stage = state.next_stage()
    result = dict(stage=stage, token=state.latest(stage)['artifact_hash'],
        verdicts={key: True for key in RUBRICS[stage]}, reason='Current synthetic evidence reviewed.', symptoms=[])
    if stage in contracts.BODY_STAGES:
        import mm_regularity_review_v1
        result['body_assessment'] = body(regularity=stage == 'mm' and mm_regularity_review_v1.enabled(state))
    return result


class ContractTests(unittest.TestCase):
    def test_every_body_stage_advertises_and_enforces_exact_nested_fields(self):
        for stage in contracts.BODY_STAGES:
            with self.subTest(stage=stage):
                state = state_for(stage)
                tool = next(item for item in actions.tools(state, OWNERS[stage]) if item['name'].endswith('__review_stage'))
                schema = tool['parameters']
                self.assertIn('body_assessment', schema['required'])
                self.assertEqual(set(schema['properties']['body_assessment']['required']),
                    {'classification', 'evidence', 'repair_action'})
                args = review(state)
                self.assertEqual(actions.validate(state, OWNERS[stage], 'review_stage', args), args)
                args['body_assessment'] = dict(main_body_coherent=True, principal_opening_preserved=True, uncertainties=[])
                with self.assertRaisesRegex(contracts.ContractError, 'body_assessment.*classification') as caught:
                    actions.validate(state, OWNERS[stage], 'review_stage', args)
                rejection = recovery.contract_rejection(state, OWNERS[stage], caught.exception)
                self.assertEqual(rejection['category'], 'action_contract')
                self.assertEqual(rejection['field'], 'review_stage.body_assessment')
                self.assertFalse(rejection['tool_executed'])
                self.assertEqual(state.latest(stage)['status'], 'awaiting_review')

    def test_body_assessment_matches_actual_backend_and_regeneration_reason(self):
        import body_repair_guidance_v1 as body_policy
        self.assertEqual(contracts.BODY_STAGES, body_policy.BODY_STAGES)
        for classification, repair, accepting in [('consistent', 'none', True),
                ('local_detail', 'none', True), ('main_shape_defect', 'mm_geometry_prior', False),
                ('unresolved', 'diagnose_geometry', False)]:
            value = dict(body(), classification=classification, repair_action=repair)
            contracts.validate(value, contracts.BODY_ASSESSMENT, 'body_assessment')
            self.assertEqual(body_policy.assessment(value, 'mm', accepting)['classification'], classification)
        state = state_for()
        args = review(state)
        args['body_assessment']['repair_action'] = 'targeted_regeneration'
        with self.assertRaisesRegex(contracts.ContractError, 'repair_reason'):
            actions.validate(state, 'mm', 'review_stage', args)

    def test_rubrics_types_and_unknown_fields_fail_before_dispatch(self):
        state = state_for()
        for change, fragment in [(dict(verdicts=dict(body_consistency='yes', target_intent=True)), 'body_consistency'),
                (dict(verdicts=dict(body_consistency=True)), 'target_intent'),
                (dict(body_review={}), 'body_review')]:
            with self.subTest(change=change), self.assertRaisesRegex(contracts.ContractError, fragment):
                actions.validate(state, 'mm', 'review_stage', dict(review(state), **change))
        with self.assertRaisesRegex(contracts.ContractError, 'repair_action'):
            actions.validate(state, 'mm', 'review_stage', dict(review(state), body_assessment=dict(body(), repair_action='mesh_geometry')))

    def test_escalation_never_advertises_handoff_or_region_approval(self):
        state = state_for(pending=dict(kind='no_progress', reason='Bad review fields'))
        self.assertNotIn('approve_handoff', actions.available(state, 'global'))
        self.assertNotIn('review_region', actions.available(state, 'global'))
        self.assertIn('resume_specialist', actions.available(state, 'global'))
        with self.assertRaisesRegex(PermissionError, 'current role/state'):
            actions.validate(state, 'global', 'approve_handoff', dict(accepted=True, reason='Not a handoff', body_assessment=body()))

    def test_handoff_schema_requires_partner_review_and_excludes_host_arguments(self):
        state = state_for(pending=dict(kind='handoff', stage='mm'))
        schema = actions.schema(state, 'global', 'approve_handoff')
        self.assertIn('partner_review', schema['required'])
        self.assertEqual(set(schema['properties']['partner_review']['properties']),
            {'token', 'observations', 'constraints', 'uncertainties'})
        args = dict(accepted=True, reason='Current images inspected.', body_assessment=body(),
            partner_review=dict(token='current-B', observations=['Fixed B has a planar mounting surface.'], constraints=[], uncertainties=[]))
        actions.validate(state, 'global', 'approve_handoff', args)
        args['partner_review']['B_sha256'] = 'not-an-agent-input-field'
        with self.assertRaisesRegex(contracts.ContractError, 'B_sha256'):
            actions.validate(state, 'global', 'approve_handoff', args)

    def test_specialist_pause_cannot_offer_global_plan_and_cannot_regenerate_unreviewed_artifact(self):
        state = state_for()
        schema = actions.schema(state, 'mm', 'pause_task')
        self.assertNotIn('resume_plan', schema['properties'])
        self.assertNotIn('repair_disposition', schema['properties'])
        self.assertNotIn('execute_stage', actions.available(state, 'mm'))
        self.assertNotIn('work_bundle', actions.available(state, 'mm'))
        self.assertIn('escalate', actions.available(state, 'mm'))

    def test_auxiliary_card_remains_advisory(self):
        state = state_for(pending=dict(kind='escalation'))
        arguments = dict(directive='Correct the current review fields without regenerating.', task_card='malformed advisory card')
        self.assertEqual(actions.validate(state, 'global', 'resume_specialist', arguments), arguments)

    def test_major_body_defect_cannot_be_accepted_through_a_format_correction(self):
        state = state_for()
        args = review(state)
        args['body_assessment'].update(classification='main_shape_defect', repair_action='mm_geometry_prior')
        with self.assertRaisesRegex(contracts.ContractError, 'Reject the current body'):
            actions.validate(state, 'mm', 'review_stage', args)
        args['verdicts']['body_consistency'] = False
        self.assertEqual(actions.validate(state, 'mm', 'review_stage', args), args)

    def test_retry_extension_is_global_mm_only_and_mm_has_no_mesh_hypothesis(self):
        state = state_for(status='rejected')
        schema = actions.schema(state, 'mm', 'execute_stage')
        self.assertNotIn('mm_retry_extension', schema['properties'])
        self.assertNotIn('geometry_hypothesis', schema['properties'])
        state.data['pending'] = dict(kind='escalation')
        self.assertIn('mm_retry_extension', actions.schema(state, 'global', 'resume_specialist')['properties'])
        other = state_for('trellis', pending=dict(kind='escalation'))
        self.assertNotIn('mm_retry_extension', actions.schema(other, 'global', 'resume_specialist')['properties'])

    def test_bundle_nested_actions_are_checked_before_any_mechanical_work(self):
        state = state_for('assembly', status='rejected')
        with self.assertRaisesRegex(contracts.ContractError, 'registration.operation'):
            actions.validate(state, 'assembly', 'work_bundle', dict(template='register_and_execute',
                registration=dict(stage='assembly', operation='review_stage'), execution=dict(stage='assembly', operation='novel')))
        with self.assertRaisesRegex(contracts.ContractError, 'registration and already specified'):
            actions.validate(state, 'assembly', 'work_bundle', dict(template='register_and_execute'))

    def test_other_advertised_fields_match_real_consumers_and_consultation_tags(self):
        state = state_for(status='rejected')
        self.assertNotIn('deferred_validation', actions.schema(state, 'mm', 'execute_stage')['properties'])
        self.assertNotIn('deferred_validation', actions.schema(state, 'mm', 'return_advice')['properties'])
        self.assertIn('deferred_validation', actions.schema(state, 'assembly', 'return_advice')['properties'])
        state.data['pending'] = dict(kind='escalation')
        self.assertNotIn('directive', actions.schema(state, 'global', 'consult_role')['properties'])
        args = dict(role='mm', symptoms=['main_shape_defect'], evidence_ids=['mm_000'])
        self.assertEqual(actions.validate(state, 'global', 'consult_role', args), args)
        with self.assertRaisesRegex(contracts.ContractError, 'symptoms.*pattern'):
            actions.validate(state, 'global', 'consult_role', dict(args, symptoms=['arbitrary raw B information']))

    def test_fixed_nested_contracts_validate_arrays_enums_and_required_keys(self):
        with self.assertRaisesRegex(contracts.ContractError, 'question'):
            contracts.validate(dict(route='different', next_step='not the contract'), contracts.RESUME_PLAN, 'pause_task.resume_plan')
        with self.assertRaisesRegex(contracts.ContractError, 'distinct'):
            contracts.validate(['mm_000', 'mm_000'], contracts.IDS, 'evidence_ids')
        with self.assertRaisesRegex(contracts.ContractError, 'array length'):
            contracts.validate(dict(token='current', observations=['fact'] * 5, constraints=[], uncertainties=[]),
                contracts.PARTNER_REVIEW, 'partner_review')
        with self.assertRaisesRegex(contracts.ContractError, 'preservation'):
            contracts.validate(dict(plan_id='id', checks={}, preservation='perfect', reason='review'),
                contracts.REPAIR_ASSESSMENT, 'repair_assessment')

    def test_changed_wording_does_not_restart_format_correction_budget(self):
        state = state_for()
        for index in range(3):
            error = contracts.ContractError('review_stage.body_assessment', 'different message ' + str(index), contracts.BODY_ASSESSMENT)
            result = recovery.contract_rejection(state, 'mm', error)
            recovery.record_contract_failure(state, 'mm', result, 2)
        self.assertEqual(state.role(), 'global')
        self.assertEqual(len(state.data['workflow']['contract_failures']), 1)
        self.assertNotIn('approve_handoff', actions.available(state, 'global'))
        self.assertIsNone(recovery.program_failure(state, result))
        state.data['pending'] = None
        recovery.record_contract_failure(state, 'mm', result, 2)
        self.assertEqual(state.data['status'], 'paused_action_contract')

    def test_deferred_global_route_retains_owner_pending_and_usage(self):
        pending = dict(kind='escalation', source_role='mm', from_stage='mm', reason='Supported review question')
        state = state_for(pending=pending)
        state.data['usage'] = 123
        with patch.object(recovery.task_card, 'references', return_value=['mm_000']), \
                patch.object(recovery.task_card, 'evidence', return_value={'mm_000': {}}):
            plan = recovery.resume_plan(state, dict(route='inspect-current',
                question='Reassess the supported alternative using the current image.', evidence_ids=['mm_000']))
            recovery.defer(state, 'alternate', plan)
            self.assertTrue(recovery.resume(state))
        self.assertEqual(state.role(), 'global')
        self.assertEqual(state.data['pending'], pending)
        self.assertEqual(state.data['usage'], 123)
        self.assertEqual(state.data['workflow']['used_deferred_routes'], ['inspect-current'])

    def test_stale_deferred_route_is_not_consumed(self):
        state = state_for(pending=dict(kind='escalation'))
        plan = dict(route='supported', question='Reassess the current supported question.', evidence_ids=['mm_000'],
            input_scope='stale', owner='global')
        recovery.defer(state, 'alternate', plan)
        with patch.object(recovery.task_card, 'references'), patch.object(recovery.task_card, 'evidence', return_value={}), \
                self.assertRaisesRegex(ValueError, 'stale'):
            recovery.resume(state)
        self.assertEqual(state.data['workflow']['queued_strategy'], plan)

    def test_controller_fault_is_batch_infrastructure_not_specialist_program(self):
        state = state_for()
        result = recovery.controller_failure(state, TypeError('unexpected keyword argument'))
        self.assertEqual(state.data['status'], 'paused_workflow_infrastructure')
        self.assertEqual(result['scope'], 'batch')
        self.assertFalse(result['retryable'])
        self.assertIsNone(recovery.program_failure(state, result))
        with tempfile.TemporaryDirectory(dir=HERE / 'reports') as directory:
            save(Path(directory) / 'state.json', state.data)
            outcome = queue.outcome(directory)
        self.assertEqual(outcome['category'], 'controller_infrastructure')
        self.assertFalse(outcome['completion'])


class RuntimeContractTests(unittest.TestCase):
    def setUp(self):
        import test_workflow_runtime_v1 as fixture
        self.base = fixture.RuntimeTests(methodName='runTest')
        self.addCleanup(self.base.doCleanups)
        self.base.setUp()
        self.controller, self.state, self.directory = self.base.controller, self.base.state, self.base.directory

    def test_live_mm_review_recovers_format_error_without_regeneration_then_hands_off(self):
        from body_repair_guidance_v1 import partner_evidence
        from PIL import Image
        requests = []

        def generate(role, stage, **arguments):
            self.assertEqual((role, stage), ('mm', 'mm'))
            attempt = self.state.begin(role, stage, 'default')
            root = self.controller.backend.root(attempt)
            path = root / 'outputs/mm/A_completed.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (16, 16), 'blue').save(path)
            self.state.produced(attempt, dict(hard_pass=True, checks=dict(synthetic_cpu=True),
                media=[str(path)], evidence=dict(synthetic_cpu=True)), manifest(root))
            return dict(attempt=attempt['id'], status='awaiting_review', hard_pass=True, new_evidence=True)

        def request(messages, tools):
            role = self.state.role()
            position = len(requests)
            if position == 0:
                action, arguments = 'execute_stage', dict(stage='mm', operation='default', parameters=dict(prompt='Synthetic CPU completion.'))
            elif position in (1, 2):
                action, arguments = 'review_stage', review(self.state)
                if position == 1:
                    arguments['body_assessment'] = dict(main_body_coherent=True, principal_opening_preserved=True, uncertainties=[])
                else:
                    result = self.state.data['transactions'][-2]['result']
                    self.assertEqual(result['field'], 'review_stage.body_assessment')
                    self.assertIn('classification', result['expected_contract']['required'])
                    self.assertIn('action_contract_feedback', json.dumps(messages))
                    arguments['method_feedback'] = []
            elif position == 3:
                self.assertEqual(role, 'global')
                evidence = partner_evidence(self.state)
                action, arguments = 'approve_handoff', dict(accepted=True, reason='Synthetic body and fixed partner inspected.',
                    body_assessment=body(regularity=True), partner_review=dict(token=evidence['token'],
                        observations=['The synthetic B is a fixed box with planar faces.'],
                        constraints=['Planar contact is a candidate; fit is not established yet.'], uncertainties=[]),
                    task_card=dict(obstacle=''))
            else:
                self.fail('Repeated protocol request after the verified transition')
            self.assertIn('act_' + role + '__' + action, [tool['name'] for tool in tools])
            ledger = self.directory / 'agents' / role / 'api_ledger.json'
            rows = read(ledger) if ledger.exists() else []
            rows.append(dict(status='completed', started_at=time.time(), finished_at=time.time(), usage=dict(total_tokens=10)))
            save(ledger, rows)
            requests.append((role, action))
            return dict(output=[dict(type='function_call', name='act_' + role + '__' + action, arguments=json.dumps(arguments))])

        transport = SimpleNamespace(request=request)
        with patch.object(self.controller, 'transports', return_value={role: transport for role in ROLES}), \
                patch.object(self.controller.backend, 'execute', side_effect=generate) as generation, \
                patch.object(self.controller.services, 'elapsed', side_effect=[0.] * 5 + [
                    self.controller.workflow_binding['settings']['first_slice_seconds'] + 1.]):
            self.controller.live()
        self.assertEqual(generation.call_count, 1)
        self.assertEqual(len(self.state.data['attempts']), 1)
        self.assertEqual(self.state.latest('mm')['status'], 'accepted')
        self.assertTrue(self.state.data['handoffs']['mm'])
        self.assertEqual(self.state.next_stage(), 'trellis')
        self.assertEqual(len(requests), 4)
        self.assertEqual(sum(row['status'] == 'completed' for row in self.state.data['transactions']), 4)
        self.assertEqual(self.state.data['status'], 'paused_workflow_slice')

    def test_root_cpu_pipeline_reviews_all_stages_and_finishes_real_assembly(self):
        import numpy as np
        from PIL import Image
        import artifact_retention_v1 as retention
        from body_repair_guidance_v1 import partner_evidence
        from joint_interfaces import candidates
        import original_assembly_v1 as original
        import resident_pool_v1 as pool
        import resident_pool_queue_v1 as resident_queue
        import test_authored_acceptance_v1 as authored
        from test_autonomous import relation, pose
        import workflow_runtime_v1 as runtime
        from authored_acceptance_contract_v1 import basis
        fixture = self.base.fixture
        executed, requests, searched, handoffs = [], [], set(), []
        original_execute = self.controller.backend.execute

        def synthetic_upstream(role, stage, **arguments):
            if stage == 'assembly':
                return original_execute(role, stage, **arguments)
            self.assertIn(stage, ('mm', 'trellis', 'cleanup', 'scale', 'solid', 'candidates'))
            attempt = self.state.begin(role, stage, 'default')
            root = self.controller.backend.prepare(attempt) if stage == 'candidates' else self.controller.backend.root(attempt)
            root.mkdir(parents=True, exist_ok=True)
            preview = root / 'inspection/synthetic_cpu.jpg'
            preview.parent.mkdir(exist_ok=True)
            Image.new('RGB', (16, 16), 'blue').save(preview)
            if stage == 'mm':
                output = root / 'outputs/mm/A_completed.png'
                output.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (16, 16), 'blue').save(output)
            else:
                for output in (root / original.RAW, root / 'outputs/G4/raw.npz'):
                    output.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(output, vertices=fixture.moving.vertices, faces=fixture.moving.faces)
                save(root / original.SCALE, dict(scale_mm_per_model_unit=1.))
            if stage == 'candidates':
                candidates(root, self.state.spec['attachment_type'], relation(fixture.moving, fixture.fixed))
                attempt['joint_AB_observed'] = True
            self.state.produced(attempt, dict(hard_pass=True, checks=dict(synthetic_cpu=True),
                media=[str(preview)], evidence=dict(synthetic_cpu=True)), manifest(root))
            executed.append(stage)
            return dict(attempt=attempt['id'], status='awaiting_review', hard_pass=True, new_evidence=True)

        def request(messages, tools):
            role, stage = self.state.role(), self.state.next_stage()
            pending = self.state.data.get('pending') or {}
            current = self.state.latest(stage) if stage else None
            if role == 'global':
                self.assertEqual(pending.get('kind'), 'handoff', self.state.data['transactions'][-3:])
                stage = pending['stage']
                action, arguments = 'approve_handoff', dict(accepted=True, reason='Current synthetic image and measured relation reviewed.')
                if stage in ('mm', 'solid'):
                    evidence = partner_evidence(self.state)
                    arguments.update(body_assessment=body(regularity=stage == 'mm'), partner_review=dict(token=evidence['token'],
                        observations=['The fixed synthetic partner has planar faces.'],
                        constraints=['A planar mounting relationship is supported as a candidate.'], uncertainties=[]))
                else:
                    arguments.update(version_choice='prefer_current', acceptance_review=fixture.acceptance_review())
                handoffs.append(stage)
            elif current and current['status'] == 'awaiting_review':
                action, arguments = 'review_stage', review(self.state)
                self.assertTrue(any(item.get('type') == 'input_image' for item in messages[1]['content']))
                if stage == 'candidates':
                    arguments.update(downstream_feedback=dict(usability='usable', severity='normal',
                        hypothesis='Current synthetic pair supports a rigid planar contact trial.',
                        repair_direction='Use rigid placement without editing either mesh.',
                        preservation_risks='Keep both synthetic bodies unchanged.', evidence_ids=[current['id']]),
                        connection_plan=dict(evidence_ids=[current['id']], relations=[dict(id='paired_contact',
                            description='Planar contact with corresponding feature centers.', measurements=['center_distance'])]))
                if stage == 'assembly':
                    self.assertTrue(current['receipt']['hard_pass'])
                    arguments['comparison'] = dict(baseline_version=None, structure='preserved', fit='unknown',
                        recommendation='prefer_current', reason='Current independent CPU checks and image agree.', evidence_ids=[current['id']])
            elif stage == 'assembly' and self.state.scope() not in searched:
                action, arguments = 'retrieve_methods', dict(symptoms=['surface_contact'])
                searched.add(self.state.scope())
            elif stage == 'assembly':
                code = "import json\nfrom pathlib import Path\nPath('/work/poses.json').write_text(json.dumps(" + repr([pose()]) + '))\n'
                action, arguments = 'work_bundle', dict(template='register_and_execute', registration=dict(
                    stage='assembly', operation='register_acceptance', code=authored.BOX_CODE,
                    parameters=dict(definition=authored.definition(), evidence_token=object_hash(basis(self.state)))),
                    execution=dict(stage='assembly', operation='novel', code=code))
            else:
                action, arguments = 'execute_stage', dict(stage=stage, operation='default')
                if stage == 'mm':
                    arguments['parameters'] = dict(prompt='Synthetic CPU completion, no image model is invoked.')
            self.assertLess(len(requests), 24, self.state.data['transactions'][-3:])
            self.assertIn('act_' + role + '__' + action, [tool['name'] for tool in tools])
            ledger = self.directory / 'agents' / role / 'api_ledger.json'
            rows = read(ledger) if ledger.exists() else []
            rows.append(dict(status='completed', started_at=time.time(), finished_at=time.time(), usage=dict(total_tokens=10)))
            save(ledger, rows)
            requests.append((role, action, stage))
            return dict(output=[dict(type='function_call', name='act_' + role + '__' + action, arguments=json.dumps(arguments))])

        transport = SimpleNamespace(request=request)
        with tempfile.TemporaryDirectory(prefix='cpu_contract_entry_', dir=HERE / 'batches') as temporary:
            batch = Path(temporary)
            plan = {runtime.policy.POLICY: runtime.policy.binding(), 'user_statement': 'Synthetic CPU full entry regression only',
                'cases': [dict(run_name=self.directory.name)]}
            save(batch / 'plan.json', plan)
            save(batch / 'queue.json', dict(status='prepared'))
            with patch.object(self.controller, 'transports', return_value={role: transport for role in ROLES}), \
                    patch.object(self.controller.backend, 'execute', side_effect=synthetic_upstream), \
                    patch.object(runtime, 'verify_batch', return_value=plan), \
                    patch.object(runtime.fresh.scheduler, 'case', side_effect=lambda batch, name: self.controller.live()), \
                    patch.object(retention, 'checked_run', return_value=self.directory), \
                    patch.object(pool, 'POOL', batch / 'cpu_pool'), \
                    patch.object(resident_queue.os, 'getppid', return_value=os.getpid()), resident_queue.turn(batch), \
                    patch.object(sys, 'argv', [str(PROJECT / 'run_v1.py'), 'case', '--batch', str(batch),
                        '--run-name', self.directory.name, '--send']):
                runpy.run_path(str(PROJECT / 'run_v1.py'), run_name='__main__')
        self.assertEqual(self.state.data['status'], 'complete')
        self.assertEqual(executed, ['mm', 'trellis', 'cleanup', 'scale', 'solid', 'candidates'])
        self.assertEqual(handoffs, ['mm', 'solid', 'assembly'])
        self.assertFalse(any(row['result'].get('status', '').startswith('rejected') for row in self.state.data['transactions']))
        self.assertEqual(read(self.directory / 'workflow/delivery.json')['status'], 'complete')
        delivery = read(self.directory / 'delivery/manifest.json')
        self.assertGreater(retention.verify_delivery(self.directory, delivery), 0)
        self.assertFalse((self.directory / 'memory').exists())
        self.assertFalse((self.directory / 'attempts').exists())

    def test_live_controller_bug_stops_without_requesting_geometry_repair(self):
        response = dict(output=[dict(type='function_call', name='act_mm__retrieve_methods', arguments='{}')])
        transport = SimpleNamespace(request=Mock(return_value=response))
        with patch.object(self.controller, 'transports', return_value={role: transport for role in ROLES}), \
                patch.object(self.controller, 'execute', side_effect=TypeError('unexpected keyword argument body_assessment')):
            self.controller.live()
        transport.request.assert_called_once()
        self.assertEqual(self.state.data['status'], 'paused_workflow_infrastructure')
        self.assertEqual(self.state.data['attempts'], [])
        self.assertEqual(len(self.state.data['transactions']), 1)
        self.assertEqual(queue.outcome(self.directory)['scope'], 'batch')
        self.assertNotIn('queued_strategy', self.state.data.get('workflow', {}))


if __name__ == '__main__':
    unittest.main()
