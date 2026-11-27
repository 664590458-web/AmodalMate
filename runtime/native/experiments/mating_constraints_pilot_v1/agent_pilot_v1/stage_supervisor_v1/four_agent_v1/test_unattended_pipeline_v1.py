from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import json
import base64
import io
import shutil
import time
import unittest
from unittest.mock import Mock, patch

from common import HERE, digest, object_hash, read, save
import authored_acceptance_executor_v1 as acceptance_executor
import test_authored_acceptance_v1 as acceptance_fixture
from test_stage_workflow_v1 import WorkflowFixture
import unattended_policy_v1 as policy
from unattended_controller_v1 import Controller, verify_run
from unattended_execution_v1 import worker_scope
from test_unattended_execution_v1 import LIMITS


def decision(role, action, arguments):
    return dict(output=[dict(type='function_call', name='act_' + role,
        arguments=json.dumps(dict(action=action, arguments_json=json.dumps(arguments))))])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        def initialize(initializer):
            from knowledge.store import initialize as initialize_legacy
            from method_memory_migration_v1 import migrate
            directory = initializer()
            spec = read(directory / 'spec.json')
            spec['resource_limits'] = LIMITS
            save(directory / 'spec.json', spec)
            state = read(directory / 'state.json')
            state['spec_hash'] = object_hash(spec)
            save(directory / 'state.json', state)
            initialize_legacy(directory / 'memory')
            migrate(directory / 'memory', directory / 'method_snapshot')
            shutil.rmtree(directory / 'memory')
            shutil.move(directory / 'method_snapshot', directory / 'memory')
            release = read(directory / 'release.json')
            release['role_catalogs'] = {role: digest(directory / 'memory' / role / 'catalog.json')
                for role in release['role_catalogs']}
            save(directory / 'release.json', release)
            return policy.initialize(lambda: directory)
        with patch.object(acceptance_fixture.policy, 'initialize_authored', initialize):
            acceptance_fixture.IntegrationTests.setUp(self)
        self.controller = Controller(self.directory)
        self.state, self.backend = self.controller.state, self.controller.backend

    seed = WorkflowFixture.seed
    assembly = WorkflowFixture.assembly
    review_assembly = WorkflowFixture.review_assembly
    register = acceptance_fixture.IntegrationTests.register
    acceptance_review = acceptance_fixture.IntegrationTests.acceptance_review

    def test_fresh_runtime_snapshot_and_no_legacy_case_dependency(self):
        verify_run(self.directory)
        for role in ('mm', 'trellis', 'assembly', 'global'):
            messages = self.controller.snapshot(role)
            self.assertIn('Unattended execution', messages[0]['content'])
            self.assertIn('Method-only experience', messages[0]['content'])
        self.assertEqual(self.state.spec['resource_limits'], LIMITS)
        self.assertFalse(self.state.spec[policy.POLICY]['geometry_thresholds_changed'])

    def test_real_controller_diagnostic_worker_and_independent_media_delivery(self):
        code = ('import json\nfrom pathlib import Path\nfrom PIL import Image\n'
            'Image.new("RGB",(12,12),(50,100,150)).save("/work/view.png")\n'
            'Path("/work/diagnosis.json").write_text(json.dumps({"measured":True,"images":["/work/view.png"]}))\n')
        with worker_scope(self.directory):
            result = self.controller.execute('mm', 'diagnose', dict(code=code))
        self.assertEqual(result['status'], 'completed', result)
        self.assertTrue(result['findings']['measured'])
        messages = self.controller.snapshot('mm')
        self.assertIn('view.png', json.dumps(messages))
        from PIL import Image
        images = [item for message in messages if isinstance(message.get('content'), list)
            for item in message['content'] if item.get('type') == 'input_image']
        sizes = [Image.open(io.BytesIO(base64.b64decode(item['image_url'].split(',', 1)[1]))).size for item in images]
        self.assertIn((12, 12), sizes)
        records = [read(path) for path in (self.directory / 'unattended/workers').glob('*.json')]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['state'], 'completed')
        self.assertFalse((self.backend.run / 'input_A/B_full.ply').exists())

    def test_real_assembly_keeps_independent_checks_and_global_review(self):
        with worker_scope(self.directory):
            self.seed()
        self.state.data['transactions'] = [dict(id=0, role='assembly', status='started', started_at=time.time())]
        self.state.commit()
        code = acceptance_fixture.BOX_CODE.replace('import numpy as np',
            'import numpy as np\nimport sys\nsys.path.insert(0,"/input")\nfrom v1_measurements import paired_distances')
        code = code.replace("np.linalg.norm(moving['vertices'].mean(axis=0) - fixed['vertices'].mean(axis=0))",
            "paired_distances([moving['vertices'].mean(axis=0)], [fixed['vertices'].mean(axis=0)])[0]")
        self.register(code=code)
        with worker_scope(self.directory):
            result = self.assembly()
        self.assertTrue(result['hard_pass'], self.state.latest('assembly')['receipt'])
        self.assertEqual(self.state.latest('assembly')['status'], 'awaiting_review')
        self.assertNotEqual(self.state.data['status'], 'complete')
        self.assertEqual(self.review_assembly()['status'], 'accepted')
        self.controller.execute('global', 'approve_handoff', dict(accepted=True,
            reason='Synthetic independent contact and interface checks both passed.', version_choice='prefer_current',
            acceptance_review=self.acceptance_review()))
        self.assertEqual(self.state.data['status'], 'complete')

    def test_actual_live_loop_needs_no_external_model_for_contract_replay(self):
        code = 'from pathlib import Path\nPath("/work/diagnosis.json").write_text("{\\"measured\\":true}")\n'
        sender = Mock(request=Mock(side_effect=[decision('mm', 'diagnose', {'code': code}),
            decision('mm', 'pause_task', {'reason': 'Synthetic diagnostic only; no generated geometry'})]))
        global_sender = Mock(request=Mock(return_value=decision('global', 'pause_task',
            {'reason': 'End this CPU-only synthetic contract test, not an assembly success'})))
        with patch.object(self.controller, 'transports', return_value={'mm': sender, 'global': global_sender}), \
                patch.object(self.controller, 'publish_experience'), patch.object(self.controller, 'certify_experience'):
            status = self.controller.live()
        self.assertEqual(status, 'paused_needs_evidence')
        self.assertTrue(all(row['status'] == 'completed' for row in self.state.data['transactions']))
        self.assertEqual(read(self.directory / 'unattended/decision.json')['phase'], 'committed')


if __name__ == '__main__':
    unittest.main()
