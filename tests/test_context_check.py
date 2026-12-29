"""Unit tests for the four-turn context recall check."""

from contextlib import redirect_stdout
from io import StringIO
import unittest

from glimmer.context_check import TRACKING_ID, context_check


class FakeServer:
    def __init__(self, context: int, answers: list[tuple[str, int, str]]):
        self.context = context
        self.answers = list(answers)
        self.requests: list[tuple[list[dict], int, dict]] = []

    def get(self, path: str) -> dict:
        assert path == '/props'
        return {'default_generation_settings': {'n_ctx': self.context}}

    def chat(self, messages: list[dict], max_tokens: int, **options) -> dict:
        self.requests.append(([dict(message) for message in messages], max_tokens, options))
        content, prompt_tokens, finish_reason = self.answers.pop(0)
        return {
            'seconds': 0.5,
            'response': {
                'choices': [{'message': {'content': content}, 'finish_reason': finish_reason}],
                'usage': {
                    'prompt_tokens': prompt_tokens,
                    'completion_tokens': 12,
                    'prompt_tokens_details': {'cached_tokens': max(0, prompt_tokens - 100)},
                },
            },
        }


def answers(
    final: str = f'{TRACKING_ID}: check row counts.',
    final_tokens: int = 6100,
    finish: str = 'stop',
) -> list[tuple[str, int, str]]:
    return [('ACK', 90, 'stop'), ('ACK', 2100, 'stop'), ('ACK', 4130, 'stop'), (final, final_tokens, finish)]


class ContextCheckTests(unittest.TestCase):
    def run_check(self, server: FakeServer) -> tuple[dict, str]:
        output = StringIO()
        with redirect_stdout(output):
            result = context_check(server)
        return result, output.getvalue()

    def test_passes_when_final_answer_recalls_tracking_id(self) -> None:
        server = FakeServer(16384, answers())
        result, output = self.run_check(server)
        self.assertTrue(result['passed'])
        self.assertIn('Server context: 16,384 tokens', output)
        self.assertIn(TRACKING_ID, output)
        self.assertEqual([request[1] for request in server.requests], [192, 192, 192, 768])

    def test_fails_when_tracking_id_is_missing(self) -> None:
        with self.assertRaisesRegex(ValueError, 'did not demonstrate recall'):
            self.run_check(FakeServer(16384, answers(final='Not remembered.')))

    def test_rejects_small_server_context(self) -> None:
        with self.assertRaisesRegex(ValueError, 'at least 8,192 tokens'):
            self.run_check(FakeServer(4096, answers()))


if __name__ == '__main__':
    unittest.main()
