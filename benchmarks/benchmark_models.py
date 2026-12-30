#!/usr/bin/env python3
"""NetAssist: small, offline Ollama model smoke test (Python standard library)."""
import argparse
import json
import statistics
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

URL = 'http://127.0.0.1:11434'
OPTIONS = {'temperature': 0, 'num_ctx': 4096, 'num_predict': 128, 'num_gpu': 0, 'seed': 42}
MODELS = ['qwen3:4b-instruct', 'gemma4:e4b']


def api(path, data=None):
    request = Request(URL + path, data=None if data is None else json.dumps(data).encode(),
                      headers={'Content-Type': 'application/json'})
    try:
        with urlopen(request, timeout=180) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f'HTTP {exc.code}: {exc.read().decode()}') from exc


def tool(name, description, properties):
    return {'type': 'function', 'function': {'name': name, 'description': description,
            'parameters': {'type': 'object', 'properties': properties,
                           'required': list(properties)}}}

HOST = {'type': 'string', 'description': 'Hostname or IP address'}
PING = tool('ping_host', 'Check IP reachability using ICMP.', {'host': HOST})
DNS = tool('resolve_hostname', 'Resolve a DNS hostname to an IP address.', {'host': HOST})
PORT = tool('check_tcp_port', 'Check if a TCP port accepts a connection.',
            {'host': HOST, 'port': {'type': 'integer', 'description': 'TCP port number'}})
SCHEMA = {'type': 'object', 'properties': {'host': {'type': 'string'}, 'port': {'type': 'integer'}},
          'required': ['host', 'port'], 'additionalProperties': False}


def content(message):
    return message.get('content', '').strip()


def json_matches(message, expected):
    try:
        value = json.loads(content(message))
        return value == expected and type(value['port']) is int
    except (ValueError, KeyError, TypeError):
        return False


def tool_matches(message, name, args):
    calls = message.get('tool_calls') or []
    if len(calls) != 1:
        return False
    f = calls[0].get('function', {})
    actual = f.get('arguments')
    return f.get('name') == name and actual == args


TESTS = [
    ('instruction', 'Which protocol resolves hostnames to IP addresses? Answer with exactly one uppercase acronym.', {},
     lambda m: content(m) == 'DNS'),
    ('structured_json', 'Extract host and integer port from: test.example.com:8443. Return only the JSON object.',
     {'format': SCHEMA}, lambda m: json_matches(m, {'host': 'test.example.com', 'port': 8443})),
    ('single_tool', 'Use the available tool to test ICMP reachability of 192.0.2.10. Do not invent a result.',
     {'tools': [PING]}, lambda m: tool_matches(m, 'ping_host', {'host': '192.0.2.10'})),
    ('tool_selection', 'Use the appropriate tool to resolve example.com to an IP address. Do not invent a result.',
     {'tools': [PING, PORT, DNS]}, lambda m: tool_matches(m, 'resolve_hostname', {'host': 'example.com'})),
    ('grounded_answer', 'Use only this fictional troubleshooting excerpt: [KB-07] A service on port 8088 is reachable only on loopback. '
     'The documented remedy for remote access in this lab is to change the bind address to 192.0.2.25. '
     'What address is prescribed? Answer with the address and source ID only.', {},
     lambda m: '192.0.2.25' in content(m) and 'KB-07' in content(m)),
]


def ram_snapshot():
    try:
        values = {}
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, value = line.split(':', 1)
            if key in ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree'):
                values[key] = round(int(value.split()[0]) / 1024**2, 3)
        return values
    except (OSError, ValueError):
        return {}


def chat(model, prompt, extra):
    body = {'model': model, 'messages': [{'role': 'user', 'content': prompt}],
            'stream': False, 'options': OPTIONS, 'keep_alive': '10m', **extra}
    # This Qwen variant is non-thinking by design; explicitly disable Gemma thinking.
    if model.startswith('gemma4:'):
        body['think'] = False
    start = time.monotonic()
    reply = api('/api/chat', body)
    elapsed = time.monotonic() - start
    return reply, elapsed


def benchmark(model):
    print(f'\n=== {model} ===', flush=True)
    results = {'model': model, 'before_ram_GiB': ram_snapshot(), 'tests': []}
    try:
        info = api('/api/show', {'model': model})
        results['details'] = info.get('details', {})
        results['capabilities'] = info.get('capabilities', [])
        # First request is separate, so ordinary test latency excludes model loading where possible.
        reply, elapsed = chat(model, 'Reply with OK only.', {})
        results['warmup_seconds'] = round(elapsed, 2)
        print(f'Warm-up: {elapsed:.1f} s', flush=True)
        for name, prompt, extra, check in TESTS:
            try:
                reply, elapsed = chat(model, prompt, extra)
                msg = reply.get('message', {})
                duration = reply.get('eval_duration', 0) / 1e9
                rate = reply.get('eval_count', 0) / duration if duration else None
                row = {'name': name, 'pass': bool(check(msg)), 'seconds': round(elapsed, 2),
                       'tokens_per_second': round(rate, 2) if rate is not None else None,
                       'output_tokens': reply.get('eval_count'), 'load_seconds': reply.get('load_duration', 0)/1e9,
                       'done_reason': reply.get('done_reason'), 'response': msg}
                speed = f'{rate:.2f} tok/s' if rate is not None else 'n/a tok/s'
                print(f"{name:20} {'PASS' if row['pass'] else 'FAIL'}  {elapsed:6.1f} s  {speed}", flush=True)
            except Exception as exc:
                row = {'name': name, 'pass': False, 'error': str(exc)}
                print(f'{name:20} ERROR {exc}', flush=True)
                if isinstance(exc, (TimeoutError, ConnectionError)):
                    results['tests'].append(row)
                    break
            results['tests'].append(row)
        results['loaded_models'] = api('/api/ps').get('models', [])
        results['loaded_ram_GiB'] = ram_snapshot()
    except Exception as exc:
        results['error'] = str(exc)
        print(f'Model error: {exc}', flush=True)
    finally:
        try:
            api('/api/generate', {'model': model, 'keep_alive': 0, 'stream': False})
        except Exception as exc:
            print(f'Unload warning: {exc}', flush=True)
    results['passed'] = sum(t['pass'] for t in results['tests'])
    times = [t['seconds'] for t in results['tests'] if 'seconds' in t]
    rates = [t['tokens_per_second'] for t in results['tests'] if t.get('tokens_per_second') is not None]
    results['mean_seconds'] = round(statistics.mean(times), 2) if times else None
    results['median_tokens_per_second'] = round(statistics.median(rates), 2) if rates else None
    print(f"Score: {results['passed']}/{len(TESTS)}; mean latency: {results['mean_seconds']} s; median tok/s: {results['median_tokens_per_second']}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='*', default=MODELS)
    parser.add_argument('--output', default='benchmark_results.json')
    args = parser.parse_args()
    try:
        version = api('/api/version')
    except Exception as exc:
        parser.exit(1, f'Cannot reach Ollama at {URL}: {exc}\n')
    report = {'ollama_version': version, 'options': OPTIONS, 'results': []}
    for model in args.models:
        report['results'].append(benchmark(model))
        Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(f'\nSaved {args.output}')


if __name__ == '__main__':
    main()
