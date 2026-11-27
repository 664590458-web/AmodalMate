from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import copy
from pathlib import Path
import shutil
import time
import unittest
from unittest.mock import patch

from common import ROLES, digest, object_hash, read, save
from resource_budget import check
from state import State
import legacy_runtime_recovery_v1 as legacy
import stability_reliability_v1 as stability
import stability_runtime_v1 as runtime
from test_stability_runtime_v1 import AssemblyTests as AssemblyFixture


class RecoveryTests(unittest.TestCase):
    setUp = AssemblyFixture.setUp
    seed = AssemblyFixture.seed
    register = AssemblyFixture.register
    assembly = AssemblyFixture.assembly
    review_assembly = AssemblyFixture.review_assembly
    acceptance_review = AssemblyFixture.acceptance_review

    def prepare_legacy(self, activate=True):
        self.seed()
        spec = read(self.directory / 'spec.json')
        spec.pop(stability.POLICY)
        spec.pop(runtime.POLICY)
        batch = self.directory / 'batch'
        save(batch / 'plan.json', dict(cases=[]))
        spec['serial_resident_v1'] = dict(batch=str(batch), plan_sha256=digest(batch / 'plan.json'))
        spec['resource_limits'] = dict(model_requests=120, reported_tokens=4000000, elapsed_seconds=10800,
            mm_attempts=2, trellis_attempts=2)
        save(self.directory / 'spec.json', spec)
        state = read(self.directory / 'state.json')
        state.update(spec_hash=object_hash(spec), status='paused_needs_evidence', pending=None,
            transactions=[dict(id=0, role='global', status='completed', action='pause_task', started_at=time.time() - 20000)])
        save(self.directory / 'state.json', state)
        self.addCleanup(shutil.rmtree, legacy.record_directory(self.directory).parent, True)
        with patch.object(legacy, 'cold_probe', return_value=dict(passed=True)):
            legacy.authorize(self.directory, 'User explicitly continues earlier unfinished cases', dict(status='paused_needs_evidence'))
        if activate:
            legacy.activate(self.directory)
            self.controller = legacy.Controller(self.directory)
            self.state, self.backend = self.controller.state, self.controller.backend

    def test_activation_keeps_original_spec_release_usage_and_budget_history(self):
        self.prepare_legacy(activate=False)
        controls = {name: digest(self.directory / name) for name in ('spec.json', 'release.json')}
        original = State(self.directory)
        self.assertEqual(check(original)['limit'], 'elapsed_seconds')
        legacy.activate(self.directory)
        controller = legacy.Controller(self.directory)
        self.assertIsNone(check(controller.state))
        self.assertEqual(len(controller.state.data['transactions']), len(original.data['transactions']))
        self.assertEqual(controls, {name: digest(self.directory / name) for name in controls})
        self.assertNotIn(stability.POLICY, read(self.directory / 'spec.json'))
        self.assertIn(stability.POLICY, controller.state.spec)
        with self.assertRaises(ValueError):
            legacy.activate(self.directory)

    def test_no_counter_reset_after_token_budget_exhausted(self):
        self.prepare_legacy(activate=False)
        save(self.directory / 'agents/assembly/api_ledger.json', [dict(usage=dict(total_tokens=4000500))])
        activated = legacy.activate(self.directory)
        self.assertEqual(activated['effective_limits']['reported_tokens'], 8000500)
        self.assertEqual(activated['effective_limits']['model_requests'], 121)
        self.assertEqual(read(self.directory / 'agents/assembly/api_ledger.json')[0]['usage']['total_tokens'], 4000500)
        self.assertFalse(activated['counters_reset'])

    def test_changed_authorization_or_budget_is_rejected(self):
        self.prepare_legacy()
        path = legacy.record_directory(self.directory) / 'activation.json'
        record = read(path)
        record['effective_limits']['reported_tokens'] += 1
        save(path, record)
        with self.assertRaises(ValueError):
            legacy.Controller(self.directory)
        spec = read(self.directory / 'spec.json')
        save(self.directory / 'spec.json', dict(spec, changed=True))
        with self.assertRaises(ValueError):
            legacy.verify_binding(self.directory)

    def test_actual_legacy_controller_diagnostic_uses_new_worker(self):
        self.prepare_legacy()
        controls = {name: digest(self.directory / name) for name in ('spec.json', 'release.json')}
        result = self.controller.execute('assembly', 'diagnose', dict(reason='Measure current evidence after explicit migration.',
            code='import json\nfrom pathlib import Path\njson.dump({"B_present":Path("/input/inputs/B_full.ply").exists()},open("/work/diagnosis.json","w"))\n'))
        diagnostic = self.state.data['diagnostics'][-1]
        self.assertEqual(diagnostic['status'], 'completed', result)
        self.assertTrue(diagnostic['findings']['B_present'])
        job = read(self.directory / 'diagnostics' / diagnostic['id'] / 'diagnostic_job.json')
        self.assertEqual(job[runtime.POLICY], legacy.binding())
        self.assertEqual(controls, {name: digest(self.directory / name) for name in controls})

    def test_actual_legacy_assembly_independent_inspection_and_global_review(self):
        self.prepare_legacy()
        self.register()
        self.assertTrue(self.assembly()['hard_pass'])
        current = self.state.latest('assembly')
        job = read(self.directory / 'attempts' / current['id'] / 'worker_job.json')
        self.assertEqual(job[runtime.POLICY], legacy.binding())
        self.assertEqual(current['status'], 'awaiting_review')
        self.assertNotEqual(self.state.data['status'], 'complete')
        self.assertEqual(self.review_assembly()['status'], 'accepted')
        self.controller.execute('global', 'approve_handoff', dict(accepted=True, reason='Synthetic contact and alignment verified.',
            version_choice='prefer_current', acceptance_review=self.acceptance_review()))
        self.assertEqual(self.state.data['status'], 'complete')

    def test_unknown_generation_cannot_be_reconciled_as_cpu_interruption(self):
        self.prepare_legacy(activate=False)
        path = self.directory / 'state.json'
        state = read(path)
        state['transactions'].append(dict(status='started', role='mm', action='execute_stage', arguments=dict(stage='mm')))
        state['status'] = 'active'
        save(path, state)
        with self.assertRaises(ValueError):
            legacy.authorize(self.directory, 'Continue without automatic generation replay', dict(status='execution_interrupted'))

    def test_confirmed_cpu_interruption_preserves_evidence_and_goes_to_global(self):
        self.prepare_legacy(activate=False)
        destination = legacy.record_directory(self.directory)
        shutil.rmtree(destination)
        state = State(self.directory)
        state.data.update(status='active', pending=None)
        state.data['transactions'].append(dict(id=1, status='started', role='assembly', action='execute_stage',
            arguments=dict(stage='assembly'), started_at=time.time() - 100))
        attempt = dict(id='assembly_001', stage='assembly', owner='assembly', operation='novel',
            status='running', dependencies={}, files={})
        state.data['attempts'].append(attempt)
        state.data['current']['assembly'] = attempt['id']
        root = self.directory / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id']
        save(root / 'partial.json', dict(execution_incomplete=True))
        state.commit()
        checksum = digest(root / 'partial.json')
        with patch.object(legacy, 'cold_probe', return_value=dict(passed=True)):
            legacy.authorize(self.directory, 'Resume confirmed terminated CPU attempt', dict(status='execution_interrupted'))
        legacy.activate(self.directory)
        resumed = State(self.directory)
        self.assertEqual(resumed.role(), 'global')
        self.assertEqual(resumed.latest('assembly')['status'], 'rejected')
        self.assertFalse(resumed.latest('assembly')['receipt']['evidence']['geometry_assessed'])
        self.assertEqual(resumed.data['transactions'][-1]['status'], 'infrastructure_failure_reconciled')
        self.assertEqual(digest(root / 'partial.json'), checksum)


if __name__ == '__main__':
    unittest.main()
