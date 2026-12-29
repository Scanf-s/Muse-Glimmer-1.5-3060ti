"""Local tool-calling, sandboxed EvalPlus coding, and multi-turn agent checks."""

import gzip
import hashlib
import json
import re
import subprocess
import time
from urllib.request import urlopen

from .server import LocalServer


EVALPLUS_SUITES = (
    (
        'HumanEvalPlus',
        '0.1.10',
        (0, 1, 3),
        '272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101',
    ),
    (
        'MbppPlus',
        '0.2.0',
        (4, 7, 8),
        'af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63',
    ),
)


def function_spec(name: str, **fields: str) -> dict:
    schema = {
        'type': 'object',
        'properties': {key: {'type': kind} for key, kind in fields.items()},
        'required': list(fields),
        'additionalProperties': False,
    }
    return {'type': 'function', 'function': {'name': name, 'parameters': schema}}


def parse_tool_calls(message: dict) -> list[tuple[str, dict]] | None:
    try:
        items = [
            (call['function']['name'], json.loads(call['function']['arguments']))
            for call in (message.get('tool_calls') or [])
        ]
        # Sort by name and canonical JSON so duplicate tool names never compare dicts directly.
        return sorted(items, key=lambda item: (item[0], json.dumps(item[1], sort_keys=True)))
    except (ValueError, KeyError, TypeError):
        return None


def extract_python_code(message: dict) -> str:
    content = message.get('content') or ''
    match = re.search(r'```(?:python|py)?\s*\n(.*?)```', content, re.S)
    return match[1] if match else content


def run_isolated_python(source: str, image: str = 'aider-benchmark') -> tuple[bool, str]:
    command = [
        'docker', 'run', '--rm', '-i', '--network', 'none', '--read-only',
        '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges', '--user', '65534',
        '--memory', '256m', '--cpus', '1', '--pids-limit', '16', '--ulimit', 'cpu=5:6',
        '--entrypoint', 'python3', image, '-I', '-B', '-',
    ]
    result = subprocess.run(
        command,
        input=source,
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=20,
    )
    if result.returncode in (125, 126, 127):
        raise RuntimeError(result.stderr.strip() or f'Docker failed with code {result.returncode}')
    return result.returncode == 0, result.stderr[-250:]


def _chat(
    server: LocalServer,
    messages: list[dict],
    *,
    max_tokens: int,
    effort: str | None,
    tools: list[dict] | None = None,
) -> tuple[dict, dict]:
    options: dict = {'cache_prompt': False}
    if effort:
        options['reasoning_effort'] = effort
    if tools:
        options['tools'] = tools
    exchange = server.chat(messages, max_tokens=max_tokens, **options)
    response = exchange['response']
    choice = response['choices'][0]
    meta = {
        'elapsed_s': exchange['seconds'],
        'finish_reason': choice.get('finish_reason'),
        'usage': response.get('usage') or {},
    }
    return choice['message'], meta


def run_tools_suite(
    server: LocalServer,
    *,
    max_tokens: int = 512,
    effort: str | None = 'low',
) -> list[dict]:
    tools = [
        function_spec('stock', sku='string'),
        function_spec('price', sku='string'),
        function_spec('reserve', sku='string', quantity='integer'),
    ]
    stock = ('stock', {'sku': 'A1'})
    price = ('price', {'sku': 'A1'})
    reserve = ('reserve', {'sku': 'A1', 'quantity': 3})
    cases = [
        ('single', 'Look up stock for SKU A1.', [stock]),
        ('selection', 'Get the price of SKU A1.', [price]),
        ('arguments', 'Reserve three units of SKU A1.', [reserve]),
        ('parallel', 'Get stock and price of SKU A1 in parallel.', [price, stock]),
        ('irrelevant', 'What is 3 plus 4? Answer with one digit.', []),
        ('missing', 'Reserve SKU A1. Ask me for any missing information.', []),
        ('chain', 'Check stock of SKU A1 then reserve all available units.', [stock]),
        ('retry', 'Get stock of SKU A1. Retry once on timeout.', [stock]),
    ]
    results = []
    for name, prompt, expected in cases:
        messages = [{'role': 'user', 'content': prompt}]
        available = tools[:1] if name == 'single' else tools
        message, meta = _chat(server, messages, max_tokens=max_tokens, effort=effort, tools=available)
        calls = parse_tool_calls(message)
        passed = calls == expected
        content = message.get('content') or ''
        if name == 'irrelevant':
            passed = passed and content.strip() == '7'
        if name == 'missing':
            passed = passed and bool(re.search(r'how many|quantity|number of units', content, re.I))
        turns = [meta]
        if passed and name in ('chain', 'retry'):
            tool_result = '{"available":3}' if name == 'chain' else '{"error":"timeout"}'
            messages.extend([
                message,
                {'role': 'tool', 'tool_call_id': message['tool_calls'][0]['id'], 'content': tool_result},
            ])
            follow, follow_meta = _chat(
                server, messages, max_tokens=max_tokens, effort=effort, tools=tools
            )
            turns.append(follow_meta)
            passed = parse_tool_calls(follow) == [reserve if name == 'chain' else stock]
        results.append({
            'test': name,
            'passed': passed,
            'elapsed_s': round(sum(item['elapsed_s'] for item in turns), 3),
            'completion_tokens': sum(item['usage'].get('completion_tokens', 0) for item in turns),
        })
    return results


def run_code_suite(
    server: LocalServer,
    *,
    max_tokens: int = 768,
    effort: str | None = 'low',
    image: str = 'aider-benchmark',
) -> list[dict]:
    results = []
    for name, version, ids, digest in EVALPLUS_SUITES:
        url = f'https://github.com/evalplus/{name.lower()}_release/releases/download/v{version}/{name}.jsonl.gz'
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Checksum mismatch for EvalPlus archive {name}')
        for line in gzip.decompress(data).splitlines():
            task = json.loads(line)
            if int(task['task_id'].split('/')[1]) not in ids:
                continue
            reference = task['canonical_solution']
            if name.startswith('Human'):
                reference = task['prompt'] + reference
            inputs = task['base_input'] + task['plus_input']
            check = (
                '\nimport copy\nreference = {}\n'
                f'exec({reference!r}, reference)\n'
                f'for inputs in {inputs!r}:\n'
                f'    expected = reference[{task["entry_point"]!r}](*copy.deepcopy(inputs))\n'
                f'    assert {task["entry_point"]}(*inputs) == expected\n'
            )
            ref_ok, ref_error = run_isolated_python(reference + check, image=image)
            if not ref_ok:
                raise RuntimeError(f'Reference check failed for {task["task_id"]}: {ref_error}')
            prompt = 'Return only complete Python code including imports.\n' + task['prompt']
            message, meta = _chat(
                server, [{'role': 'user', 'content': prompt}], max_tokens=max_tokens, effort=effort
            )
            passed, error = run_isolated_python(extract_python_code(message) + check, image=image)
            results.append({
                'test': task['task_id'],
                'cases': len(inputs),
                'passed': passed,
                'error': error,
                'elapsed_s': meta['elapsed_s'],
                'completion_tokens': meta['usage'].get('completion_tokens', 0),
                'finish_reason': meta['finish_reason'],
            })
    return results


def run_agent_suite(
    server: LocalServer,
    *,
    max_tokens: int = 768,
    effort: str | None = 'low',
    image: str = 'aider-benchmark',
) -> dict:
    files = {
        'units.py': 'def minutes(hours):\n    return hours * 100\n',
        'display.py': "from units import minutes\ndef label(hours):\n    return str(minutes(hours)) + ' h'\n",
    }
    tools = [
        function_spec('list_files'),
        function_spec('read_file', path='string'),
        function_spec('write_file', path='string', content='string'),
        function_spec('run_tests'),
    ]
    messages = [{
        'role': 'user',
        'content': (
            'Inspect the Python project. Fix minutes(hours) and label(hours). '
            "label(2) must return '120 min'. Keep both APIs. Write complete files "
            'with write_file and run_tests until passing.'
        ),
    }]
    start = time.monotonic()
    total_calls = 0
    total_tokens = 0
    for turn in range(1, 9):
        message, meta = _chat(server, messages, max_tokens=max_tokens, effort=effort, tools=tools)
        total_tokens += meta['usage'].get('completion_tokens', 0)
        messages.append(message)
        if not message.get('tool_calls') or parse_tool_calls(message) is None:
            break
        for call in message['tool_calls']:
            total_calls += 1
            func = call['function']
            params = json.loads(func['arguments'])
            path = params.get('path')
            result = 'Invalid call'
            if func['name'] == 'list_files':
                result = str(list(files))
            elif func['name'] == 'read_file' and path in files:
                result = files[path]
            elif func['name'] == 'write_file' and path in files and isinstance(params.get('content'), str):
                files[path] = params['content']
                result = 'Saved'
            elif func['name'] == 'run_tests':
                source = (
                    "import types, sys\n"
                    "units = sys.modules['units'] = types.ModuleType('units')\n"
                    f"exec({files['units.py']!r}, vars(units))\n"
                    "display = {}\n"
                    f"exec({files['display.py']!r}, display)\n"
                    "for h in (2, 0, 5, 17):\n"
                    "    assert units.minutes(h) == h * 60, 'wrong conversion'\n"
                    "    assert display['label'](h) == str(h * 60) + ' min', 'wrong label'\n"
                )
                ok, result = run_isolated_python(source, image=image)
                if ok:
                    return {
                        'test': 'agent',
                        'passed': True,
                        'turns': turn,
                        'calls': total_calls,
                        'completion_tokens': total_tokens,
                        'elapsed_s': round(time.monotonic() - start, 3),
                    }
            messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': result})
    return {
        'test': 'agent',
        'passed': False,
        'turns': turn,
        'calls': total_calls,
        'completion_tokens': total_tokens,
        'elapsed_s': round(time.monotonic() - start, 3),
    }


def run_eval_suite(
    server: LocalServer,
    *,
    tests: tuple[str, ...] = ('tools', 'code', 'agent'),
    max_tokens: int = 768,
    effort: str | None = 'low',
    image: str = 'aider-benchmark',
) -> dict:
    report: dict = {'server': {'url': server.url, 'model': server.model}, 'effort': effort}
    if 'tools' in tests:
        report['tools'] = run_tools_suite(server, max_tokens=min(max_tokens, 512), effort=effort)
    if 'code' in tests:
        report['code'] = run_code_suite(server, max_tokens=max_tokens, effort=effort, image=image)
    if 'agent' in tests:
        report['agent'] = run_agent_suite(server, max_tokens=max_tokens, effort=effort, image=image)
    return report


def format_eval_report(report: dict) -> str:
    lines = [f"Eval suite on {report['server']['url']} (model={report['server']['model']})"]
    for group in ('tools', 'code'):
        if group not in report:
            continue
        items = report[group]
        passed = sum(1 for item in items if item['passed'])
        elapsed = sum(item['elapsed_s'] for item in items)
        tokens = sum(item['completion_tokens'] for item in items)
        failures = [item['test'] for item in items if not item['passed']]
        lines.append(
            f'  {group:5s}: {passed}/{len(items)} passed, {elapsed:.1f}s, {tokens} output tokens'
            + (f', failures={failures}' if failures else '')
        )
    if 'agent' in report:
        agent = report['agent']
        status = '1/1' if agent['passed'] else '0/1'
        lines.append(
            f"  agent: {status} passed in {agent['turns']} turns ({agent['calls']} calls), "
            f"{agent['elapsed_s']:.1f}s, {agent['completion_tokens']} output tokens"
        )
    return '\n'.join(lines)
