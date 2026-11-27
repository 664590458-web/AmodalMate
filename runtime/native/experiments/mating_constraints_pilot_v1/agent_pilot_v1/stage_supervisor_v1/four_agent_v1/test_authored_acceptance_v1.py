import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

from common import HERE, ROLES, digest, manifest, object_hash, read, save, verify
from state import State as FrozenState
import authored_acceptance_contract_v1 as contract
import authored_acceptance_executor_v1 as executor
import authored_acceptance_v1 as policy
import completion_uncertainty_v1 as previous
import test_geometry_consistency_v1 as initialization_fixtures
import test_stage_workflow_v1 as workflow_fixtures


BOX_CODE = '''import json
from pathlib import Path
import numpy as np
request = json.loads(Path('/input/request.json').read_text())
rows = []
for case in request['cases']:
    moving = np.load('/input/' + case['A'], allow_pickle=False)
    fixed = np.load('/input/' + case['B'], allow_pickle=False)
    value = float(np.linalg.norm(moving['vertices'].mean(axis=0) - fixed['vertices'].mean(axis=0)))
    rows.append(dict(case_id=case['id'], values=dict(center_distance=dict(value=value, A_faces=[0, 1], B_faces=[0, 1]))))
Path('/work/measurements.json').write_text(json.dumps(dict(measurements=rows), allow_nan=False))
'''

HOLE_CODE = '''import json
from pathlib import Path
import numpy as np
request = json.loads(Path('/input/request.json').read_text())
rows = []
for case in request['cases']:
    points = {}
    for side in ('A', 'B'):
        arrays = np.load('/input/' + case[side], allow_pickle=False)
        faces = arrays['faces'][request['parameters'][side + '_faces']]
        points[side] = arrays['vertices'][np.unique(faces)]
    center_a = points['A'].mean(axis=0)
    center_b = points['B'].mean(axis=0)
    left, singular, basis = np.linalg.svd(points['B'] - center_b, full_matrices=False)
    axis = basis[-1]
    delta = center_a - center_b
    offset = float(np.linalg.norm(delta - np.dot(delta, axis) * axis))
    measurement = dict(value=offset, A_faces=request['parameters']['A_faces'], B_faces=request['parameters']['B_faces'])
    rows.append(dict(case_id=case['id'], values=dict(hole_offset=measurement)))
Path('/work/measurements.json').write_text(json.dumps(dict(measurements=rows), allow_nan=False))
'''


def definition():
    return dict(schema=contract.SCHEMA, name='coincident_connection',
        goal='The current connection must preserve the declared geometric relation.',
        conditions='Two supported geometric features can be measured from the actual meshes.',
        exclusions='Does not certify hidden GT, strength, or an insertion trajectory.', parameters={},
        requirements=[dict(id='center_distance', description='The intended feature center distance, not contact alone.',
            unit='mm', min=1.9999, max=2.0001)],
        counterexamples=[dict(id='tangential_mismatch', reason='Slide A while preserving planar contact but misaligning the interface.',
            violates=['center_distance'], rotation=np.eye(3).tolist(), translation_mm=[0., .5, 0.])])


class DefinitionTests(unittest.TestCase):
    def test_valid_definition_is_copied(self):
        value = definition()
        self.assertEqual(contract.definition(value), value)
        self.assertIsNot(contract.definition(value), value)

    def test_undeclared_thresholds_duplicate_ids_missing_controls_and_nonrigid_transform_rejected(self):
        variants = []
        value = definition()
        value['passed'] = True
        variants.append(value)
        value = definition()
        value['requirements'] *= 2
        variants.append(value)
        value = definition()
        value['counterexamples'] = []
        variants.append(value)
        value = definition()
        value['counterexamples'][0]['violates'] = ['unknown']
        variants.append(value)
        value = definition()
        value['counterexamples'][0]['rotation'][0][0] = 2
        variants.append(value)
        value = definition()
        value['counterexamples'][0]['id'] = 'selected'
        variants.append(value)
        value = definition()
        value['requirements'][0]['max'] = float('inf')
        variants.append(value)
        value = definition()
        value['requirements'][0]['max'] = True
        variants.append(value)
        for value in variants:
            with self.subTest(value=value), self.assertRaises(ValueError):
                contract.definition(value)


class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.moving = trimesh.creation.box(extents=[2., 2., 2.])
        self.fixed = self.moving.copy()
        self.fixed.apply_translation([2., 0., 0.])

    def evaluate(self, code=BOX_CODE, value=None, moving=None, exported=None, runner=executor.sandbox):
        moving = moving if moving is not None else self.moving
        return executor.evaluate(code, value or definition(), moving, self.fixed,
            exported or dict(A=moving.copy(), B=self.fixed.copy()), self.root / 'evaluation', runner)

    def test_real_sandbox_executes_selected_exported_and_blind_controls_twice(self):
        result = self.evaluate()
        self.assertTrue(result['passed'])
        self.assertEqual(result['execution_count'], 2)
        self.assertFalse(result['algorithm_independently_proven'])
        for batch in range(2):
            directory = self.root / 'evaluation' / ('batch_%d' % batch)
            status = read(directory / 'sandbox/execution.json')
            self.assertEqual(status['network'], 'isolated')
            self.assertTrue(status['B_mounted'])
            self.assertFalse(status['GT_mounted'])
            self.assertFalse(status['expected_outcomes_mounted'])
            request = read(directory / 'input/request.json')
            self.assertNotIn('counterexamples', request)
            self.assertNotIn('max', json.dumps(request))

    def test_hole_misalignment_rejected_despite_plane_contact_and_no_penetration(self):
        from autonomous import Evaluator, candidates
        from test_autonomous import source_mesh
        moving = trimesh.creation.annulus(r_min=.4, r_max=1., height=.2, sections=24)
        fixed = moving.copy()
        fixed.apply_translation([0., 0., .2])
        inner = np.flatnonzero(np.linalg.norm(moving.triangles_center[:, :2], axis=1) < .5).tolist()
        value = definition()
        value['parameters'] = dict(A_faces=inner, B_faces=inner)
        value['requirements'] = [dict(id='hole_offset', description='Actual inner-ring axes must be coaxial for the intended connection.', unit='mm', min=0., max=.02)]
        value['counterexamples'][0].update(violates=['hole_offset'], translation_mm=[.15, 0., 0.])
        self.fixed = fixed
        proposal = dict(schema='agent_relation_v1', reason='The rings have opposed contact surfaces but holes need separate checks.',
            candidates=[dict(id='contact', hypothesis='The rings meet on their opposing planar faces.',
                A_features=dict(wall=np.flatnonzero(moving.face_normals[:, 2] > .99).tolist()),
                B_features=dict(wall=np.flatnonzero(fixed.face_normals[:, 2] < -.99).tolist()),
                constraints=[dict(kind='surface_contact', a='wall', b='wall'),
                    dict(kind='normal_alignment', a='wall', b='wall', relation='opposed', max_degrees=1.)])])
        source_mesh(self.root, moving)
        (self.root / 'inputs').mkdir()
        fixed.export(self.root / 'inputs/B_full.ply')
        frozen = candidates(self.root, proposal)
        weak = Evaluator(moving, fixed, frozen['candidates'][0]).evaluate(np.eye(3), np.array([.15, 0., 0.]))
        self.assertTrue(weak['static_pass'], weak)
        result = self.evaluate(HOLE_CODE, value, moving=moving, exported=dict(A=moving.copy(), B=fixed.copy()))
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(result['measurements']['tangential_mismatch']['hole_offset']['value'], .15)
        self.assertFalse(result['measurements']['tangential_mismatch']['hole_offset']['passed'])

    def test_constant_pass_does_not_reject_counterexamples(self):
        code = BOX_CODE.replace("float(np.linalg.norm(moving['vertices'].mean(axis=0) - fixed['vertices'].mean(axis=0)))", '2.0')
        result = self.evaluate(code)
        self.assertTrue(result['current_and_exported_pass'])
        self.assertFalse(result['passed'])
        self.assertFalse(result['targeted_controls']['tangential_mismatch'])

    def test_exported_mesh_is_not_trusted_as_identical_to_selected(self):
        exported = self.moving.copy()
        exported.apply_translation([0., .5, 0.])
        result = self.evaluate(exported=dict(A=exported, B=self.fixed))
        self.assertFalse(result['passed'])
        self.assertTrue(result['measurements']['selected']['center_distance']['passed'])
        self.assertFalse(result['measurements']['exported']['center_distance']['passed'])

    def test_input_is_readonly(self):
        with self.assertRaisesRegex(ValueError, 'sandbox failed'):
            self.evaluate("from pathlib import Path\nPath('/input/request.json').write_text('{}')")

    def test_gt_and_host_files_are_not_mounted(self):
        secret = self.root / 'hidden_gt.json'
        secret.write_text('not-an-agent-input')
        with self.assertRaisesRegex(ValueError, 'sandbox failed'):
            self.evaluate("from pathlib import Path\nPath(" + repr(str(secret)) + ').read_text()')

    def test_symlink_output_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'invalid_artifact'):
            self.evaluate("import os\nos.symlink('/input/request.json','/work/measurements.json')")

    def test_agent_pass_flag_cannot_replace_measurements(self):
        with self.assertRaisesRegex(ValueError, 'Output measurements only'):
            self.evaluate("from pathlib import Path\nPath('/work/measurements.json').write_text('{\"passed\":true}')")

    def test_malformed_measurements_rejected(self):
        examples = executor.cases(self.moving, self.fixed, dict(A=self.moving, B=self.fixed), definition())
        lookup = {'opaque': examples[0]}
        row = dict(case_id='opaque', values=dict(center_distance=dict(value=2., A_faces=[0], B_faces=[0])))
        variants = [dict(measurements=[]), dict(measurements=[row, row])]
        for key, invalid in [('value', float('nan')), ('value', float('inf')), ('value', True),
                             ('A_faces', [-1]), ('B_faces', [999]), ('A_faces', [0, 0])]:
            broken = copy.deepcopy(row)
            broken['values']['center_distance'][key] = invalid
            variants.append(dict(measurements=[broken]))
        broken = copy.deepcopy(row)
        broken['values'] = {}
        variants.append(dict(measurements=[broken]))
        for output in variants:
            with self.subTest(output=output), self.assertRaises(ValueError):
                executor.measurements(output, lookup, definition())

    def test_nondeterministic_measurements_do_not_pass(self):
        calls = []

        def runner(code, inputs, directory):
            calls.append(True)
            request = read(inputs / 'request.json')
            rows = []
            for case in request['cases']:
                moving = np.load(inputs / case['A'])['vertices']
                fixed = np.load(inputs / case['B'])['vertices']
                value = float(np.linalg.norm(moving.mean(axis=0) - fixed.mean(axis=0)))
                value += 5e-5 if len(calls) == 2 else 0
                rows.append(dict(case_id=case['id'], values=dict(center_distance=dict(value=value, A_faces=[0], B_faces=[0]))))
            return dict(measurements=rows)

        result = self.evaluate(runner=runner)
        self.assertTrue(result['current_and_exported_pass'])
        self.assertFalse(result['deterministic_and_frame_invariant'])
        self.assertFalse(result['passed'])


class InitializationTests(unittest.TestCase):
    def setUp(self):
        initialization_fixtures.PolicyTests.setUp(self)
        self.state.spec.update(v1_collaboration=True,
            resource_limits=dict(model_requests=120, reported_tokens=4000000, elapsed_seconds=10800,
                                 mm_attempts=2, trellis_attempts=2))
        self.state.data['spec_hash'] = object_hash(self.state.spec)
        save(self.directory / 'spec.json', self.state.spec)
        self.state.commit()

    def test_new_policy_preserves_v1_thresholds_and_previous_policies(self):
        before = copy.deepcopy(self.state.spec)
        policy.initialize_authored(lambda: self.directory)
        state = policy.State(self.directory)
        self.assertEqual(state.spec['numerical'], before['numerical'])
        self.assertEqual(state.spec['resource_limits'], before['resource_limits'])
        self.assertFalse(state.spec['structure_protection_v1'])
        self.assertEqual(state.spec[previous.POLICY], previous.policy_binding())
        release = read(self.directory / 'release.json')
        for name in policy.FILES:
            self.assertEqual(release['files'][str(HERE / name)], digest(HERE / name))

    def test_old_run_is_not_silently_upgraded(self):
        previous.initialize_uncertainty(lambda: self.directory)
        original = manifest(self.directory)
        with self.assertRaisesRegex(ValueError, 'explicitly frozen'):
            policy.Controller(self.directory)
        with self.assertRaises(ValueError):
            policy.initialize_authored(lambda: self.directory)
        verify(self.directory, original)

    def test_upstream_roles_do_not_receive_acceptance_code_or_B_evidence(self):
        policy.initialize_authored(lambda: self.directory)
        controller = policy.Controller(self.directory)
        baseline = previous.Controller(self.directory)
        for role in ('mm', 'trellis'):
            self.assertEqual(controller.snapshot(role), baseline.snapshot(role))
        self.assertIn('execute_stage', controller.snapshot('assembly')[0]['content'])

    def test_new_cli_temporarily_binds_new_controller_and_initializer(self):
        import run_authored_acceptance_v1 as entry
        old = entry.original_entry.Controller, entry.original_entry.initialize_fit_review

        def main(argv):
            self.assertIs(entry.original_entry.Controller, policy.Controller)
            self.assertIs(entry.original_entry.initialize_fit_review, policy.initialize_authored)
            return argv

        with patch.object(entry.original_entry, 'main', side_effect=main):
            self.assertEqual(entry.main(['--help']), ['--help'])
        self.assertEqual((entry.original_entry.Controller, entry.original_entry.initialize_fit_review), old)


class IntegrationTests(workflow_fixtures.WorkflowFixture):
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
        self.state = FrozenState.create(self.directory, dict(case_id='fixture', intent='Contact AND intended connection alignment.',
            attachment_type='unseen_fixture_relation', generation_authorized=False, imports={},
            v1_collaboration=True, autonomous_tools_v1=True, structure_protection_v1=True))
        for role in ROLES:
            save(self.directory / 'memory' / role / 'catalog.json', dict(methods=[]))
        save(self.directory / 'memory/global/cross_role_index.json', [])
        save(self.directory / 'inputs.json', {side: manifest(self.directory / ('input_' + side)) for side in ('A', 'B')})
        save(self.directory / 'release.json', dict(files={str(HERE / 'runtime.py'): digest(HERE / 'runtime.py')},
            role_catalogs={role: digest(self.directory / 'memory' / role / 'catalog.json') for role in ROLES}))
        policy.initialize_authored(lambda: self.directory)
        self.controller = policy.Controller(self.directory)
        self.state, self.backend = self.controller.state, self.controller.backend

    def register(self, code=BOX_CODE, value=None, reason=None):
        return self.controller.execute('assembly', 'execute_stage', dict(stage='assembly', operation='register_acceptance',
            parameters=dict(definition=value or definition(), evidence_token=object_hash(contract.basis(self.state)), change_reason=reason), code=code))

    def acceptance_review(self):
        attempt = self.state.latest('assembly')
        return dict(method_id=attempt['acceptance_method_id'],
            report_sha256=attempt['receipt']['authored_acceptance']['report_sha256'],
            covered_requirements=['center_distance'], goal_coverage=True, unresolved_critical=[],
            reason='The synthetic task requires planar contact and feature center alignment, both measured with wrong-offset controls.')

    def test_no_registration_blocks_execution(self):
        self.seed()
        with self.assertRaisesRegex(ValueError, 'Register an agent-authored'):
            self.assembly()
        self.assertIsNone(self.state.latest('assembly'))

    def test_full_cpu_pipeline_keeps_original_A_and_requires_global_coverage(self):
        from knowledge.store import initialize, Library
        initialize(self.directory / 'memory')
        self.seed()
        registered = self.register()
        self.assertFalse(registered['executed'])
        self.assertFalse(registered['new_evidence'])
        self.assertTrue(self.assembly()['hard_pass'])
        attempt = self.state.latest('assembly')
        self.assertIsNone(self.state.latest('repair'))
        self.assertEqual(digest(self.backend.root(attempt) / contract.RAW), digest(self.backend.root(attempt) / contract.REPAIRED))
        policy.validate_current(self.state, attempt)
        self.assertEqual(self.review_assembly()['status'], 'accepted')
        library = Library(self.directory / 'memory')
        record = self.controller.memory('assembly').lookup(attempt['acceptance_experience'])
        self.assertEqual(record['record_kind'], 'diagnostic')
        self.assertFalse(record['executable'])
        self.assertEqual(record['maturity'], 'stage_validated')
        self.assertEqual(len(record['case_ids']), 1)
        with self.assertRaisesRegex(ValueError, 'explicitly review'):
            self.controller.execute('global', 'approve_handoff', dict(accepted=True, reason='Static fit passed.', version_choice='prefer_current'))
        self.assertEqual(self.state.data['status'], 'active')
        bad = self.acceptance_review()
        bad['unresolved_critical'] = ['Functional alignment not verified']
        with self.assertRaisesRegex(ValueError, 'Unresolved'):
            self.state.approve_handoff('global', True, 'Not enough evidence.', 'prefer_current', bad)
        bad = self.acceptance_review()
        bad['covered_requirements'] = []
        with self.assertRaises(ValueError):
            self.state.approve_handoff('global', True, 'Missing goal coverage.', 'prefer_current', bad)
        review = self.acceptance_review()
        self.controller.execute('global', 'approve_handoff', dict(accepted=True, reason='Actual interface alignment is checked.',
            version_choice='prefer_current', acceptance_review=review))
        self.assertEqual(self.state.data['status'], 'complete')
        self.assertEqual(self.state.data['events'][-1]['acceptance_review'], review)
        case = read(library.path(library.index()['cases'][record['case_ids'][0]]))
        self.assertEqual(case['evidence']['report_sha256'], review['report_sha256'])

    def test_old_collision_failure_cannot_be_overridden(self):
        self.seed()
        self.register()
        with patch.object(executor, 'run', side_effect=AssertionError('Must not run after base failure')):
            result = self.assembly([.5, 0., 0.])
        self.assertFalse(result['hard_pass'])
        self.assertFalse(result['authored_acceptance']['base_hard_pass'])
        self.assertEqual(self.review_assembly()['status'], 'rejected')

    def test_wrong_interface_alignment_overrides_only_the_weak_static_success(self):
        self.seed()
        self.register()
        result = self.assembly([0., .5, 0.])
        self.assertTrue(result['authored_acceptance']['base_hard_pass'])
        self.assertFalse(result['hard_pass'])
        results = read(self.backend.root(self.state.latest('assembly')) / 'outputs/stage_assembly/results.json')
        self.assertTrue(results['base_static_pass'])
        self.assertFalse(results['passed'])
        self.assertEqual(self.review_assembly()['status'], 'rejected')

    def test_constant_program_failed_evidence_saved_and_can_be_adapted_via_read_method(self):
        from knowledge.store import initialize
        initialize(self.directory / 'memory')
        self.seed()
        code = BOX_CODE.replace("float(np.linalg.norm(moving['vertices'].mean(axis=0) - fixed['vertices'].mean(axis=0)))", '2.0')
        self.register(code=code)
        result = self.assembly()
        self.assertFalse(result['hard_pass'])
        self.assertTrue(result['authored_acceptance']['base_hard_pass'])
        self.assertEqual(self.review_assembly()['status'], 'rejected')
        attempt = self.state.latest('assembly')
        record = self.controller.memory('assembly').lookup(attempt['acceptance_experience'])
        self.assertEqual(record['maturity'], 'provisional')
        self.assertTrue(record['failures'])
        detail = self.controller.execute('assembly', 'read_method', dict(id=record['id']))
        self.assertEqual(detail['code'], code)
        self.assertEqual(detail['acceptance_definition'], definition())
        self.assertIn('Adaptation example', detail['code_usage'])
        package = self.controller.execute('assembly', 'execute_stage', dict(stage='assembly', operation='work_package',
            parameters=dict(steps=[dict(action='read_method', arguments=dict(id=record['id'])),
                                  dict(action='retrieve_methods', arguments=dict(symptoms=['authored_acceptance']))])))
        self.assertEqual(package['status'], 'work_package_completed')
        self.assertEqual(package['steps'][0]['result']['code'], code)
        from knowledge.routing import retrieved_current
        self.assertTrue(retrieved_current(self.state, 'assembly'))
        with self.assertRaises(PermissionError):
            self.controller.execute('assembly', 'execute_known', dict(id=record['id']))
        before = len(self.state.data['attempts'])
        with self.assertRaises(ValueError):
            self.register()
        self.register(reason='Replace the constant with actual geometric measurements; retain thresholds.')
        self.assertEqual(len(self.state.data['attempts']), before)
        self.assertEqual(len(contract.registry(self.state)['methods']), 2)

    def test_new_diagnostic_invalidates_binding_without_changing_geometry(self):
        self.seed()
        old = self.register()
        old_token = object_hash(contract.basis(self.state))
        self.state.data['diagnostics'].append(dict(id='diagnostic_extra', owner='assembly', status='completed', result_hash='new-evidence'))
        self.state.commit()
        with self.assertRaisesRegex(ValueError, 'binding is stale'):
            self.assembly()
        with self.assertRaisesRegex(ValueError, 'evidence_token'):
            self.controller.execute('assembly', 'execute_stage', dict(stage='assembly', operation='register_acceptance',
                parameters=dict(definition=definition(), evidence_token=old_token), code=BOX_CODE))
        new = self.register()
        self.assertNotEqual(new['method_id'], old['method_id'])
        self.assertEqual(new['method_version'], old['method_version'])

    def test_changed_contract_or_current_mesh_invalidates_registration(self):
        self.seed()
        self.register()
        record, unused, program = contract.method(self.state)
        path = self.directory / 'acceptance_methods' / record['id'] / 'validator.py'
        path.write_text(program + '\n')
        with self.assertRaisesRegex(ValueError, 'Frozen artifact changed'):
            contract.method(self.state)

    def test_current_mesh_candidate_scale_and_B_changes_invalidate_binding(self):
        self.seed()
        self.register()
        source, mesh = contract.source(self.state)
        paths = [source / mesh, source / contract.SCALE, source / contract.CANDIDATES,
                 self.directory / 'input_B/B_full.ply']
        for path in paths:
            original = path.read_bytes()
            path.write_bytes(original + b' ')
            try:
                with self.subTest(path=path), self.assertRaises(ValueError):
                    contract.method(self.state)
            finally:
                path.write_bytes(original)

    def test_stale_acceptance_can_be_rejected_instead_of_trapping_reviewer(self):
        self.seed()
        self.register()
        self.assembly()
        self.state.data['diagnostics'].append(dict(id='diagnostic_extra', owner='assembly', status='completed',
            scope=self.state.scope(), stage='assembly', findings={'change': True}, result_hash=object_hash({'change': True})))
        self.state.commit()
        with self.assertRaisesRegex(ValueError, 'binding is stale'):
            self.review_assembly()
        self.assertEqual(self.review_assembly(accepted=False)['status'], 'rejected')
        self.register()
        self.assertEqual(self.state.next_stage(), 'assembly')

    def test_missing_evaluation_cannot_be_reviewed_as_success(self):
        self.seed()
        self.register()
        self.assembly()
        attempt = self.state.latest('assembly')
        attempt.pop('acceptance_method_id')
        with self.assertRaisesRegex(ValueError, 'not evaluated'):
            self.review_assembly()

    def test_builtin_route_does_not_require_unnecessary_authored_program(self):
        self.state.spec['attachment_type'] = 'spherical_socket_ball'
        self.assertFalse(contract.required(self.state))

    def test_frontend_wrapper_binds_new_policy_and_restores_previous_entry(self):
        import sys
        with patch.object(sys, 'path', list(sys.path)):
            from ops import confirmed_authored_acceptance_v1 as entry
        old = entry.confirmed.initialize_schema, entry.confirmed.LiveController

        def main():
            self.assertIs(entry.confirmed.initialize_schema, policy.initialize_authored)
            self.assertTrue(issubclass(entry.confirmed.LiveController, policy.Controller))

        with patch.object(entry.confirmed, 'main', side_effect=main):
            entry.main()
        self.assertEqual((entry.confirmed.initialize_schema, entry.confirmed.LiveController), old)

    def test_report_export_and_role_tampering_cannot_complete(self):
        self.seed()
        self.register()
        self.assembly()
        attempt = self.state.latest('assembly')
        report = self.backend.root(attempt) / policy.REPORT
        original = report.read_bytes()
        save(report, dict(passed=True))
        with self.assertRaises(ValueError):
            self.review_assembly()
        report.write_bytes(original)
        self.review_assembly()
        with self.assertRaises(PermissionError):
            self.state.approve_handoff('assembly', True, 'Not the global role.', 'prefer_current', self.acceptance_review())
        export = self.backend.root(attempt) / 'outputs/stage_assembly/assembly.glb'
        with export.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaises(ValueError):
            self.state.approve_handoff('global', True, 'Changed output must be rechecked.', 'prefer_current', self.acceptance_review())

    def test_registration_does_not_grant_upstream_or_consultation_execution(self):
        self.seed()
        for role in ('mm', 'trellis', 'global'):
            with self.subTest(role=role), self.assertRaises((ValueError, PermissionError)):
                self.backend.execute(role, 'assembly', 'register_acceptance', dict(definition=definition()), code=BOX_CODE)
        self.state.data['consultation'] = dict(role='assembly', stage='assembly')
        with self.assertRaises(PermissionError):
            self.backend.execute('assembly', 'assembly', 'register_acceptance', dict(definition=definition()), code=BOX_CODE)

    def test_snapshot_exposes_current_contract_and_no_extra_approval(self):
        self.seed()
        self.register()
        messages = self.controller.snapshot('assembly')
        snapshot = json.loads(messages[1]['content'][-1]['text'])['authored_acceptance']
        self.assertEqual(snapshot['registered']['code'], BOX_CODE)
        self.assertTrue(snapshot['registered']['current_binding'])
        self.assertEqual(snapshot['evidence_token'], object_hash(contract.basis(self.state)))
        self.assertIsNone(self.state.data['pending'])
        for role in ('mm', 'trellis'):
            messages = self.controller.snapshot(role)
            self.assertNotIn('agent_acceptance_measurements_v1', str(messages))
            self.assertNotIn(BOX_CODE, str(messages))


if __name__ == '__main__':
    unittest.main()
