import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from common import HERE, digest, object_hash, save
with patch.object(sys, 'path', list(sys.path)):
    import deferred_validation_recovery_v1 as recovery
    from ops import resume_deferred_validation_v1 as entry


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.basis = {'fixed': 'current'}
        self.repair = dict(id='repair_000', status='accepted', artifact_hash='repair_hash', region_id='region',
            receipt={'hard_pass': True}, files={})
        self.assembly = dict(id='assembly_003', status='accepted', artifact_hash='assembly_hash',
            receipt={'hard_pass': True}, dependencies={'repair': 'repair_000'}, version_id='version_000')
        proposal = dict(baseline_version=None, structure='preserved', fit='unknown',
            recommendation='prefer_current', reason='Actual geometry and static assembly reviewed.', evidence_ids=['assembly_003'])
        plan = dict(basis=self.basis, validation=['mesh validity', 'future static assembly'])
        plan['plan_id'] = object_hash(plan)
        self.region = dict(region_id='region', status='approved', coordinate_frame='native', model_hash='repair_hash',
            volumes=[], evidence_ids=[], repair_plan=plan)
        self.region['approved_contract_hash'] = recovery.collaboration.contract_hash(self.region)
        self.repair['repair_assessment'] = dict(plan_id=plan['plan_id'],
            checks={'mesh validity': 'pass', 'future static assembly': 'unknown'}, preservation='preserved',
            reason='Assembly will be verified at the next stage.', agent_assessment_not_numeric_certification=True)
        version = dict(id='version_000', basis=self.basis, repair_attempt='repair_000', repair_hash='repair_hash',
            assembly_attempt='assembly_003', assembly_hash='assembly_hash', eligible=False,
            comparison=proposal, repair_assessment=copy.deepcopy(self.repair['repair_assessment']))
        self.state = SimpleNamespace(directory=self.root, spec={}, commit=Mock(), data=dict(status='active',
            consultation={'role': 'assembly'}, pending={'kind': 'handoff', 'stage': 'assembly', 'attempt': 'assembly_003'},
            versions=[version], regions=[self.region], preferred_version=None))
        self.state.latest = lambda stage: self.repair if stage == 'repair' else self.assembly if stage == 'assembly' else None
        self.state.role = lambda: (self.state.data.get('consultation') or {}).get('role', 'global')
        save(self.root / recovery.REPORT, {'passed': True})
        patches = [patch.object(recovery.collaboration, 'basis', return_value=self.basis),
            patch.object(recovery.contract, 'root_for', return_value=self.root),
            patch.object(recovery, 'validate_current', return_value=({'id': 'method'}, {'requirements': [{'id': 'seating'}]}, {'passed': True})),
            patch.object(recovery.collaboration, 'comparison', side_effect=lambda state, attempt, value: value)]
        for patched in patches:
            patched.start()
            self.addCleanup(patched.stop)

    def payload(self):
        evidence = recovery.current_evidence(self.state)
        return dict(token=evidence['token'], checks={'future static assembly': 'pass'},
            evidence_ids=['repair_000', 'assembly_003'], method_id='method',
            report_sha256=evidence['report_sha256'], covered_requirements=['seating'],
            reason='The accepted current assembly and measured seating resolve the deferred static validation only.')

    def test_supplement_retains_history_and_uses_original_eligibility(self):
        previous = copy.deepcopy(self.state.data['versions'][0])
        result = recovery.resolve(self.state, self.payload())
        self.assertTrue(result['eligible'])
        self.assertTrue(result['global_approval_required'])
        self.assertFalse(result['new_geometric_evidence'])
        self.assertEqual(self.state.data['versions'][0], previous)
        self.assertEqual(self.state.data['status'], 'active')
        self.assertIsNone(self.state.data['preferred_version'])
        self.assertEqual(self.repair['repair_assessment_updates'][0]['before']['checks']['future static assembly'], 'unknown')
        self.assertEqual(self.assembly['artifact_hash'], 'assembly_hash')
        self.assertEqual(self.assembly['version_id'], 'version_001')

    def test_only_consulted_assembly_can_resolve(self):
        payload = self.payload()
        for status, consultation in [('paused_needs_evidence', {'role': 'assembly'}), ('active', None), ('active', {'role': 'mm'})]:
            self.state.data.update(status=status, consultation=consultation)
            with self.assertRaises(PermissionError):
                recovery.resolve(self.state, payload)

    def test_failed_unaccepted_or_changed_assembly_is_rejected(self):
        for field, value in [('status', 'rejected'), ('receipt', {'hard_pass': False}), ('artifact_hash', 'changed'),
                ('dependencies', {'repair': 'repair_old'})]:
            before = copy.deepcopy(self.assembly[field])
            self.assembly[field] = value
            with self.assertRaises(ValueError):
                recovery.current_evidence(self.state)
            self.assembly[field] = before

    def test_failed_or_degraded_repair_cannot_be_upgraded(self):
        assessment = self.repair['repair_assessment']
        assessment['checks']['mesh validity'] = 'fail'
        with self.assertRaises(ValueError):
            recovery.current_evidence(self.state)
        assessment['checks']['mesh validity'] = 'pass'
        assessment['preservation'] = 'degraded'
        with self.assertRaises(ValueError):
            recovery.current_evidence(self.state)

    def test_current_authored_acceptance_is_required(self):
        with patch.object(recovery, 'validate_current', side_effect=ValueError('stale or failed acceptance')):
            with self.assertRaisesRegex(ValueError, 'stale'):
                recovery.current_evidence(self.state)

    def test_stale_or_incomplete_payload_cannot_update_state(self):
        payload = self.payload()
        variants = [dict(payload, token='stale'), dict(payload, checks={}),
            dict(payload, checks={'mesh validity': 'pass', 'future static assembly': 'pass'}),
            dict(payload, checks={'future static assembly': 'unknown'}), dict(payload, method_id='old'),
            dict(payload, report_sha256='old'), dict(payload, evidence_ids=['repair_old', 'assembly_003']),
            dict(payload, covered_requirements=[])]
        for value in variants:
            with self.subTest(value=value), self.assertRaises(ValueError):
                recovery.resolve(self.state, value)
        self.assertEqual(len(self.state.data['versions']), 1)
        self.state.commit.assert_not_called()

    def test_changed_plan_still_fails_original_repair_review(self):
        payload = self.payload()
        self.region['repair_plan']['validation'].append('unapproved condition')
        with self.assertRaisesRegex(ValueError, 'modified'):
            recovery.resolve(self.state, payload)
        self.assertEqual(self.repair['repair_assessment']['checks']['future static assembly'], 'unknown')

    def test_original_structure_guard_cannot_be_bypassed(self):
        self.state.spec['structure_protection_v1'] = True
        with self.assertRaises(ValueError):
            recovery.resolve(self.state, self.payload())

    def test_no_second_resolution_after_unknown_is_settled(self):
        payload = self.payload()
        recovery.resolve(self.state, payload)
        with self.assertRaisesRegex(ValueError, 'unresolved'):
            recovery.resolve(self.state, payload)
        self.assertEqual(len(self.state.data['versions']), 2)

    def test_resume_requires_reconciled_pause_and_preserves_budget(self):
        self.state.data['transactions'] = [{'status': 'completed', 'started_at': 1000}]
        self.state.spec['resource_limits'] = {'elapsed_seconds': 7200}
        with self.assertRaises(ValueError):
            entry.eligible(SimpleNamespace(state=self.state))
        self.state.data.update(status='paused_needs_evidence', consultation=None)
        self.assertTrue(entry.eligible(SimpleNamespace(state=self.state))['unknown_checks'])
        with patch.object(entry, 'check', return_value=None):
            self.assertEqual(entry.remaining_seconds(self.state, 2200), 6000)
        self.state.data['transactions'][0]['status'] = 'started'
        with self.assertRaises(ValueError):
            entry.eligible(SimpleNamespace(state=self.state))


if __name__ == '__main__':
    unittest.main()
