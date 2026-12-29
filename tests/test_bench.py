"""Unit tests for serving metrics, VRAM sampling, and tool-calling checks."""

from io import BytesIO
import json
import unittest
from unittest.mock import patch

from glimmer.bench import (
    VramSnapshot,
    check_tool_calling,
    extract_run_metrics,
    format_report,
    query_vram,
    run_benchmark,
    summarize_runs,
)
from glimmer.server import LocalServer


class FakeHTTPResponse:
    def __init__(self, lines: list[bytes]):
        self._stream = BytesIO(b''.join(lines))

    def __enter__(self):
        return self._stream

    def __exit__(self, *_):
        self._stream.close()


class BenchTests(unittest.TestCase):
    def test_extract_run_metrics_reads_per_second_and_draft_stats(self) -> None:
        result = {
            'seconds': 6.0,
            'ttft_seconds': 1.2,
            'usage': {'prompt_tokens': 518, 'completion_tokens': 128},
            'timings': {
                'prompt_n': 518,
                'prompt_per_second': 431.67,
                'predicted_n': 128,
                'predicted_per_second': 26.67,
                'draft_n': 100,
                'draft_n_accepted': 65,
            },
            'finish_reason': 'length',
        }
        metrics = extract_run_metrics(result)
        self.assertEqual(metrics['prefill_tok_s'], 431.67)
        self.assertEqual(metrics['decode_tok_s'], 26.67)
        self.assertEqual(metrics['draft_accept_rate'], 0.65)

    def test_summarize_runs_computes_medians_including_draft(self) -> None:
        runs = [
            {'prompt_tokens': 500, 'completion_tokens': 128, 'ttft_s': 1.5, 'total_s': 5.0,
             'prefill_tok_s': 333.0, 'decode_tok_s': 36.0, 'draft_accept_rate': 0.60},
            {'prompt_tokens': 500, 'completion_tokens': 128, 'ttft_s': 1.2, 'total_s': 4.4,
             'prefill_tok_s': 416.0, 'decode_tok_s': 40.0, 'draft_accept_rate': 0.70},
            {'prompt_tokens': 500, 'completion_tokens': 128, 'ttft_s': 1.3, 'total_s': 4.6,
             'prefill_tok_s': 384.0, 'decode_tok_s': 38.0, 'draft_accept_rate': 0.65},
        ]
        summary = summarize_runs(runs)
        self.assertEqual(summary['ttft_s'], 1.3)
        self.assertEqual(summary['decode_tok_s'], 38.0)
        self.assertEqual(summary['draft_accept_rate'], 0.65)

    def test_query_vram_parses_nvidia_smi_csv(self) -> None:
        csv_output = 'NVIDIA GeForce RTX 3060 Ti, 8192, 6810, 1382\n'
        with patch('glimmer.bench.subprocess.check_output', return_value=csv_output):
            snap = query_vram()
        self.assertEqual(snap, VramSnapshot('NVIDIA GeForce RTX 3060 Ti', 8192, 6810, 1382))

    def test_chat_stream_separates_reasoning_and_content(self) -> None:
        sse_lines = [
            b'data: {"choices":[{"delta":{"reasoning_content":"Think"},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"Answer"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":42,"completion_tokens":2},'
            b'"timings":{"prompt_per_second":150.0,"predicted_per_second":32.5}}\n\n',
            b'data: [DONE]\n\n',
        ]
        server = LocalServer(8080, 'glimmer')
        with patch.object(server.opener, 'open', return_value=FakeHTTPResponse(sse_lines)):
            result = server.chat_stream([{'role': 'user', 'content': 'hi'}], max_tokens=16)
        self.assertEqual(result['reasoning_content'], 'Think')
        self.assertEqual(result['content'], 'Answer')
        self.assertEqual(result['timings']['predicted_per_second'], 32.5)

    def test_check_tool_calling_accepts_glimmer_server_path(self) -> None:
        server = LocalServer(8080, 'glimmer')
        fake_exchange = {
            'seconds': 1.1,
            'response': {
                'choices': [{
                    'message': {
                        'tool_calls': [{
                            'type': 'function',
                            'function': {
                                'name': 'read_file',
                                'arguments': json.dumps({'path': 'glimmer/server.py'}),
                            },
                        }]
                    }
                }]
            },
        }
        with patch.object(server, 'chat', return_value=fake_exchange) as chat:
            result = check_tool_calling(server)
        self.assertEqual(chat.call_args.kwargs['tool_choice'], 'required')
        self.assertTrue(result['passed'])

    def test_run_benchmark_and_format_report(self) -> None:
        server = LocalServer(8080, 'glimmer')
        fake_stream = {
            'seconds': 5.0,
            'ttft_seconds': 1.0,
            'content': 'review',
            'reasoning_content': '',
            'usage': {'prompt_tokens': 518, 'completion_tokens': 128},
            'timings': {'prompt_per_second': 518.0, 'predicted_per_second': 32.0},
            'finish_reason': 'length',
        }
        fake_tool = {
            'seconds': 0.8,
            'response': {
                'choices': [{
                    'message': {
                        'tool_calls': [{
                            'function': {
                                'name': 'read_file',
                                'arguments': '{"path":"glimmer/server.py"}',
                            }
                        }]
                    }
                }]
            },
        }
        snap = VramSnapshot('RTX 3060 Ti', 8192, 7100, 1092)
        with (
            patch.object(server, 'get', return_value={'default_generation_settings': {'n_ctx': 16384}}),
            patch.object(server, 'chat_stream', return_value=fake_stream),
            patch.object(server, 'chat', return_value=fake_tool),
            patch('glimmer.bench.query_vram', return_value=snap),
        ):
            report = run_benchmark(server, runs=2, warmup=1, max_tokens=128)
        text = format_report(report)
        self.assertEqual(report['median']['decode_tok_s'], 32.0)
        self.assertIn('Tool calling check: PASS', text)


if __name__ == '__main__':
    unittest.main()
