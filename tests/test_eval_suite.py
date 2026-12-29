"""Unit tests for tool parsing and report formatting in glimmer.eval_suite."""

import unittest

from glimmer.eval_suite import extract_python_code, format_eval_report, parse_tool_calls


class EvalSuiteTests(unittest.TestCase):
    def test_parse_tool_calls_handles_duplicate_names_deterministically(self) -> None:
        message = {
            'tool_calls': [
                {'function': {'name': 'read_file', 'arguments': '{"path":"units.py"}'}},
                {'function': {'name': 'read_file', 'arguments': '{"path":"display.py"}'}},
            ]
        }
        parsed = parse_tool_calls(message)
        self.assertEqual(
            parsed,
            [('read_file', {'path': 'display.py'}), ('read_file', {'path': 'units.py'})],
        )

    def test_parse_tool_calls_returns_none_on_invalid_json(self) -> None:
        message = {'tool_calls': [{'function': {'name': 'read_file', 'arguments': '{bad'}}]}
        self.assertIsNone(parse_tool_calls(message))

    def test_extract_python_code_unwraps_fenced_block(self) -> None:
        message = {'content': 'Here is the code:\n```python\ndef f(x):\n    return x + 1\n```\n'}
        self.assertEqual(extract_python_code(message), 'def f(x):\n    return x + 1\n')

    def test_format_eval_report_summarizes_groups(self) -> None:
        report = {
            'server': {'url': 'http://127.0.0.1:8080', 'model': 'glimmer'},
            'tools': [
                {'test': 'single', 'passed': True, 'elapsed_s': 1.0, 'completion_tokens': 20},
                {'test': 'arguments', 'passed': False, 'elapsed_s': 2.0, 'completion_tokens': 40},
            ],
            'agent': {'test': 'agent', 'passed': True, 'turns': 4, 'calls': 6,
                      'elapsed_s': 8.5, 'completion_tokens': 200},
        }
        text = format_eval_report(report)
        self.assertIn('tools: 1/2 passed', text)
        self.assertIn("failures=['arguments']", text)
        self.assertIn('agent: 1/1 passed in 4 turns (6 calls)', text)


if __name__ == '__main__':
    unittest.main()
