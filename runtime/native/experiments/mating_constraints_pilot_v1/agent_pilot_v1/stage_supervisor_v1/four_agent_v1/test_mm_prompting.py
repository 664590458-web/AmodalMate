import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from common import HERE, ROLES, manifest, read, save
from mm_prompting import INSTRUCTIONS, prompt_context, require_prompt
from parameter_contract import stage_parameters, validate_parameters
from runtime import Backend, Controller
from stage_worker import main as worker_main
from state import State


class PromptContractTests(unittest.TestCase):
    def test_new_generation_requires_nonempty_explicit_prompt(self):
        for value in (None, '', ' \n\t', 42, ['complete']):
            with self.subTest(value=value), self.assertRaises(ValueError):
                require_prompt(dict(prompt=value))
        with self.assertRaises(ValueError):
            require_prompt({})
        for prompt in ('补全这个长方体。', 'Complete the occluded block.', 'A detailed prompt. ' * 100):
            require_prompt(dict(prompt=prompt))
            validate_parameters('mm', 'default', dict(prompt=prompt))

    def test_contract_has_no_preset_prompt_or_hard_length_cap(self):
        contract = stage_parameters('mm')
        self.assertNotIn('prompt', contract['defaults'])
        self.assertEqual(contract['required_for_new_generation'], ['prompt'])
        self.assertIn('no hard word limit', contract['types']['prompt'])
        self.assertIn('No separate planning tool', INSTRUCTIONS)
        validate_parameters('mm', 'import', {})
        validate_parameters('mm', 'reinspect', {})

    def test_historical_comparison_matches_frozen_records(self):
        comparison = prompt_context()['historical_comparison']
        protocol = read(HERE / comparison['sources'][0])
        checks = read(HERE / comparison['sources'][1])
        self.assertEqual(comparison['original_prompt'], protocol['baseline_prompt'])
        self.assertEqual(comparison['short_prompt'], protocol['prompt'])
        self.assertTrue(all(checks['preprocessing_identical'].values()))
        for name in ('seed', 'steps'):
            self.assertEqual(comparison['recorded_controls'][name], protocol[name])
            self.assertEqual(comparison['recorded_controls'][name], checks[name])
        self.assertEqual(comparison['status'], 'historical_failure_lesson_not_a_prompt_recommendation')
        self.assertIn('global RNG', comparison['reproducibility_caveat'])


class PromptControllerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=HERE)
        self.root = Path(self.temporary.name)
        self.run = self.root / 'run'
        inputs = self.run / 'input_A'
        inputs.mkdir(parents=True)
        (self.run / 'input_B').mkdir()
        for name in ('A_occluded.png', 'A_visible_white.png'):
            Image.new('RGB', (16, 16), 'brown').save(inputs / name)
        Image.new('L', (16, 16), 0).save(inputs / 'occluder_mask.png')
        (inputs / 'prompt.txt').write_text('Legacy selection-script prompt that must not be a default.')
        self.state = State.create(self.run, dict(case_id='fixture',
            intent=(inputs / 'prompt.txt').read_text(), attachment_type='rectangular_block_in_fixed_recess',
            imports={}, generation_authorized=True))
        save(self.run / 'inputs.json', dict(A=manifest(inputs), B={}))
        for role in ROLES:
            save(self.run / 'memory' / role / 'catalog.json', dict(methods=[]))
        save(self.run / 'memory/global/cross_role_index.json', [])

    def tearDown(self):
        self.temporary.cleanup()

    def test_missing_prompt_rejected_before_attempt_or_worker(self):
        backend = Backend(self.state)
        with patch.object(backend, 'run_worker') as worker:
            for parameters in ({}, {'prompt': ''}, {'prompt': ' \n'}):
                with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                    backend.execute('mm', 'mm', parameters=parameters)
            worker.assert_not_called()
        self.assertEqual(self.state.data['attempts'], [])
        self.assertFalse((self.run / 'attempts').exists())

    def test_explicit_prompt_reaches_worker_without_rewrite(self):
        backend = Backend(self.state)
        prompt = '补全这个长方体。'
        with patch.object(backend, 'run_worker', side_effect=RuntimeError('Offline test: no generator')) as worker:
            result = backend.execute('mm', 'mm', parameters=dict(prompt=prompt))
        self.assertEqual(worker.call_count, 1)
        self.assertEqual(worker.call_args.args[1]['parameters'], dict(prompt=prompt))
        self.assertFalse(result['hard_pass'])
        self.assertEqual(self.state.latest('mm')['status'], 'awaiting_review')

    def test_explicit_prompt_does_not_grant_generation_authorization(self):
        state = State.create(self.run, dict(self.state.spec, generation_authorized=False))
        backend = Backend(state)
        with patch.object(backend, 'run_worker') as worker:
            with self.assertRaisesRegex(ValueError, 'new generation requires approved input preview'):
                backend.execute('mm', 'mm', parameters=dict(prompt='Complete the occluded block.'))
            worker.assert_not_called()
        self.assertEqual(state.data['attempts'], [])

    def test_snapshot_shows_images_policy_and_history_not_preset_intent(self):
        snapshot = Controller(self.run).snapshot('mm')
        body = json.loads(snapshot[1]['content'][0]['text'])
        self.assertNotEqual(body['intent'], self.state.spec['intent'])
        self.assertEqual(body['mm_prompt_context'], prompt_context())
        self.assertIn(INSTRUCTIONS, snapshot[0]['content'])
        self.assertEqual(sum(item['type'] == 'input_image' for item in snapshot[1]['content']), 2)
        self.assertNotIn('prompt', body['executor_parameter_contract']['defaults'])
        global_snapshot = Controller(self.run).snapshot('global')
        global_body = json.loads(global_snapshot[1]['content'][0]['text'])
        self.assertNotIn('mm_prompt_context', global_body)
        self.assertNotIn(INSTRUCTIONS, global_snapshot[0]['content'])

    def test_review_snapshot_keeps_observed_image_and_mask_with_result(self):
        result_image = self.run / 'result.png'
        Image.new('RGB', (16, 16), 'white').save(result_image)
        attempt = self.state.begin('mm', 'mm', 'default')
        self.state.produced(attempt, dict(hard_pass=True, media=[str(result_image)]), {})
        snapshot = Controller(self.run).snapshot('mm')
        images = [item for item in snapshot[1]['content'] if item['type'] == 'input_image']
        self.assertEqual(len(images), 3)

    def test_worker_rejects_missing_prompt_before_creating_workspace(self):
        workspace = self.root / 'worker'
        with self.assertRaisesRegex(ValueError, 'no input-file fallback'):
            worker_main(dict(root=str(workspace), stage='mm', operation='default', parameters={}))
        self.assertFalse(workspace.exists())

    def test_inspection_does_not_require_new_prompt(self):
        workspace = self.root / 'worker'
        workspace.mkdir()
        settings = dict(root=str(workspace), stage='mm', operation='default', phase='inspect', parameters={})
        with patch('stage_worker.inspect_outputs') as inspect:
            worker_main(settings)
        inspect.assert_called_once_with(settings)

    def test_frozen_import_still_accepts_empty_parameters(self):
        source = self.root / 'source'
        (source / 'outputs/mm').mkdir(parents=True)
        Image.new('RGB', (16, 16), 'brown').save(source / 'outputs/mm/A_completed.png')
        (source / 'outputs/mm/prompt.txt').write_text('Historical prompt retained verbatim.')
        self.state = State.create(self.run, dict(self.state.spec,
            imports=dict(mm=dict(root=str(source), files=manifest(source))), generation_authorized=False))
        backend = Backend(self.state)
        with patch.object(backend, 'run_worker', side_effect=RuntimeError('Offline import inspection')) as worker:
            backend.execute('mm', 'mm')
        self.assertEqual(worker.call_args.args[1]['operation'], 'import')
        self.assertEqual(worker.call_args.args[1]['parameters'], {})
        imported = backend.root(self.state.latest('mm')) / 'outputs/mm/prompt.txt'
        self.assertEqual(imported.read_text(), 'Historical prompt retained verbatim.')


if __name__ == '__main__':
    unittest.main()
