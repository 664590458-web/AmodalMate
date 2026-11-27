from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import time
import unittest
from unittest.mock import patch

from common import digest, read, save
from state import State
import workflow_resilience_v1 as policy
import test_workflow_resilience_v1 as fixture
from ops import continue_unstarted_resilience_v1 as entry


class TailTests(unittest.TestCase):
    setUp = fixture.IntegrationTests.setUp
    seed = fixture.IntegrationTests.seed
    prepare_legacy = fixture.IntegrationTests.prepare_legacy
    review_authorization = fixture.IntegrationTests.review_authorization

    def prepare(self, interrupted=True):
        self.prepare_legacy(activate=not interrupted)
        state = State(self.directory)
        if interrupted:
            state.data.update(status='active', pending=None)
            state.data['transactions'].append(dict(id=1, status='started', role='assembly', action='execute_stage',
                arguments={'stage':'assembly'}, started_at=time.time()-100))
            state.data['attempts'].append(dict(id='assembly_001', stage='assembly', owner='assembly',
                operation='novel', status='running', files={}))
            state.data['current']['assembly'] = 'assembly_001'
            state.commit()
            save(self.directory/'attempts/assembly_001/workspace/cases'/state.spec['case_id']/'partial.json', {'interrupted':True})
            destination = policy.legacy.record_directory(self.directory)
            authorization = read(destination/'authorization.json')
            authorization.update(interrupted_cpu_assembly=True, state_sha256_before=digest(self.directory/'state.json'))
            save(destination/'authorization.json', authorization)
        else:
            state.data.update(status='paused_needs_evidence')
            state.commit()
        self.review_authorization()
        self.authorization = entry.previous.authorize(self.directory, 'Complete the unfinished examples with existing allowance',
            dict(model_requests=12, reported_tokens=650000, elapsed_seconds=1200))
        self.row = dict(run_name=self.directory.name, allowance=self.authorization['allowance'],
            authorization_sha256=digest(policy.record_directory(self.directory)/'authorization.json'))
        self.batch = self.directory/'batch'
        save(self.batch/'progress.json', dict(status='prepared', cases=[]))

    def test_missing_original_result_activates_real_interrupted_controller_without_fabricating_time(self):
        self.prepare()
        controls = {name:digest(self.directory/name) for name in ('spec.json','release.json')}
        original_result = self.batch/(self.directory.name+'_result.json')
        self.assertFalse(original_result.exists())
        observed = []

        def stop(controller):
            observed.append(dict(role=controller.state.role(), attempt=controller.state.latest('assembly')))
            controller.state.data.update(status='paused_needs_evidence', stop_reason='Synthetic no-API test ends here')
            controller.state.commit()

        with patch.object(entry.previous, 'no_other_process'), patch.object(entry.previous, 'publish'), \
                patch.object(policy.ResilienceMixin, 'live', stop):
            entry.execute_case(self.batch, self.directory, self.row)
        self.assertEqual(observed[0]['role'], 'global')
        self.assertEqual(observed[0]['attempt']['status'], 'rejected')
        self.assertFalse(observed[0]['attempt']['receipt']['evidence']['geometry_assessed'])
        destination = policy.record_directory(self.directory)
        before, result = read(destination/'result_before.json'), read(destination/'result.json')
        self.assertTrue(before['original_result_missing'])
        self.assertIsNone(before['seconds'])
        self.assertIsNone(result['seconds'])
        self.assertGreater(result['continuation_seconds'], 0)
        self.assertFalse(result['historical_timing_available'])
        self.assertEqual(result['status'], 'paused_needs_evidence')
        self.assertEqual(controls, {name:digest(self.directory/name) for name in controls})
        self.assertEqual(read(destination/'authorization.json')['allowance'], self.row['allowance'])
        with self.assertRaises(ValueError):
            entry.verify_unstarted(self.directory, self.row)

    def test_missing_result_without_interrupted_execution_authority_is_rejected(self):
        self.prepare(interrupted=False)
        with self.assertRaises(ValueError):
            entry.prior_result(self.batch, self.directory, self.authorization)

    def test_existing_result_remains_authoritative(self):
        self.prepare()
        old_result = dict(status='execution_interrupted', seconds=73.5, evidence='original')
        save(self.batch/(self.directory.name+'_result.json'), old_result)
        self.assertEqual(entry.prior_result(self.batch, self.directory, self.authorization), old_result)

    def test_changed_state_is_rejected_before_any_activation(self):
        self.prepare()
        state = read(self.directory/'state.json')
        state['directive'] = 'Changed after authorization'
        save(self.directory/'state.json', state)
        with self.assertRaises(ValueError):
            entry.verify_unstarted(self.directory, self.row)
        self.assertFalse((policy.record_directory(self.directory)/'activation.json').exists())

    def test_started_tail_cannot_be_replayed(self):
        self.prepare()
        save(self.batch/entry.POLICY/'queue.json', dict(status='running'))
        with patch.object(entry, 'verify_plan', return_value={}), patch.object(entry.previous, 'require_holder') as holder:
            with self.assertRaises(ValueError):
                entry.run(self.batch, 1)
        holder.assert_not_called()


if __name__ == '__main__':
    unittest.main()
