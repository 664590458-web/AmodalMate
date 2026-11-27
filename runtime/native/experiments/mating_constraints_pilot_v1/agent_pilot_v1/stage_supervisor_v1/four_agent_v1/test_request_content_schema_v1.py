import copy
import unittest
from unittest.mock import patch

from request_content_schema_v1 import AssemblyController, Controller, normalize_input_content


class SchemaTests(unittest.TestCase):
    def test_corrects_only_input_text_discriminator(self):
        messages = [dict(role='system', content='unchanged instructions'), dict(role='user', content=[
            dict(type='input_text', text='unchanged facts'),
            dict(type='input_image', image_url='data:image/png;base64,eA=='),
            dict(type='text', text='{"assembly_efficiency":{"optional":true}}')])]
        before = copy.deepcopy(messages)
        expected = copy.deepcopy(messages)
        expected[1]['content'][2]['type'] = 'input_text'
        self.assertEqual(normalize_input_content(messages), expected)
        self.assertEqual(messages, before)

    def test_valid_snapshot_is_unchanged(self):
        messages = [dict(role='user', content=[dict(type='input_text', text='ok')]),
                    dict(role='assistant', content=[dict(type='output_text', text='done')])]
        self.assertEqual(normalize_input_content(messages), messages)

    def test_does_not_rewrite_embedded_json_or_tool_items(self):
        messages = [dict(role='user', content=[dict(type='input_text', text='{"type":"text"}')]),
                    dict(type='function_call', name='read_method', arguments='{"type":"text"}')]
        self.assertEqual(normalize_input_content(messages), messages)

    def test_controller_normalizes_parent_snapshot(self):
        snapshot = [dict(role='user', content=[dict(type='text', text='payload')])]
        controller = Controller.__new__(Controller)
        with patch.object(AssemblyController, 'snapshot', return_value=snapshot):
            self.assertEqual(controller.snapshot('assembly')[0]['content'][0]['type'], 'input_text')
        self.assertEqual(snapshot[0]['content'][0]['type'], 'text')

    def test_non_string_text_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_input_content([dict(role='user', content=[dict(type='text', text=None)])])


if __name__ == '__main__':
    unittest.main()
