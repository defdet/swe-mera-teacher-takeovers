"""One synthetic multi-turn vLLM prefix-retention check, not a capacity sweep.

Inputs are a frozen DAgger plan, a synthetic context text file and a separately
measured engine-capacity JSON. The supplied window and concurrency are checked
once. Calls use real tool-shaped chat histories, but tool results are synthetic
and no command is executed. The generation cap applies only to this fixture.

Example (after preparing the files and selecting an isolated replica):
  python tools/dagger_cache_probe.py --api-base http://127.0.0.1:18020/v1 \
    --metrics-url http://127.0.0.1:18020/metrics --model local \
    --plan /shared/plan/plan.json --capacity-report /shared/capacity.json \
    --context-file /shared/synthetic-context.txt --output /shared/cache-check \
    --admission 2 --window-min-tokens 200000 --window-max-tokens 260000 \
    --min-distinct-tokens 190000 --alignment-allowance 1024 --tool-gap-seconds 15

Capacity JSON must contain model, variant, capacity_report, context_tokens and
measured_full_context_slots. The number is independent measured evidence, not
max_num_seqs. Full native context and actual artifact/engine identity remain
separate preflight checks. One-slot mode cannot test a live idle trajectory
against a concurrently admitted replacement; that limitation is reported.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlsplit
import urllib.request
import uuid


class ProbeError(RuntimeError):
    pass


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')


def post(url, body, timeout):
    request = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode('utf-8'),
                                     headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def get_text(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode('utf-8')


def metrics(text):
    """Keep per-label counters: summing can hide a counter reset on one engine."""
    result = {}
    pattern = re.compile(r'^(vllm:(?:num_preemptions(?:_total)?|spec_decode_[a-zA-Z0-9_:]+))(\{[^}]*\})?\s+([^\s]+)')
    for line in text.splitlines():
        match = pattern.match(line)
        if match:
            value = float(match[3])
            if not math.isfinite(value) or value < 0:
                raise ProbeError('invalid metric value: ' + match[1])
            key = match[1] + (match[2] or '')
            if key in result:
                raise ProbeError('duplicate metric series: ' + key)
            result[key] = value
    return result


def no_preemption(before, after):
    prior = {k: v for k, v in before.items() if k.startswith(('vllm:num_preemptions{', 'vllm:num_preemptions_total{'))
             or k in ('vllm:num_preemptions', 'vllm:num_preemptions_total')}
    current = {k: v for k, v in after.items() if k.startswith(('vllm:num_preemptions{', 'vllm:num_preemptions_total{'))
               or k in ('vllm:num_preemptions', 'vllm:num_preemptions_total')}
    if not prior or prior.keys() != current.keys():
        raise ProbeError('preemption counters absent or engine label set changed')
    if any(current[k] != prior[k] for k in prior):
        raise ProbeError('preemption occurred or a counter reset during the check')


def checked_response(response, phase):
    try:
        usage = response['usage']
        prompt = usage['prompt_tokens']
        cached = usage['prompt_tokens_details']['cached_tokens']
        tokens = response['prompt_token_ids']
        choices = response['choices']
        message = choices[0]['message']
    except (KeyError, IndexError, TypeError) as exc:
        raise ProbeError(phase + ': missing token IDs, cache usage or assistant message') from exc
    if (type(prompt) is not int or type(cached) is not int or not isinstance(tokens, list)
            or len(tokens) != prompt or not all(type(t) is int for t in tokens) or not 0 <= cached <= prompt):
        raise ProbeError(phase + ': inconsistent prompt token evidence')
    if len(choices) != 1 or message.get('role') != 'assistant':
        raise ProbeError(phase + ': unexpected assistant response')
    return prompt, cached, tokens, message


def continuation(messages, message):
    calls = message.get('tool_calls')
    if not isinstance(calls, list) or not calls:
        raise ProbeError('warm request produced no tool call; retention check not established')
    allowed = ('role', 'content', 'reasoning', 'reasoning_content', 'tool_calls')
    assistant = {key: message[key] for key in allowed if key in message}
    tools = []
    seen = set()
    for call in calls:
        fn = call.get('function') or {}
        call_id = call.get('id')
        if (not isinstance(call_id, str) or not call_id or call_id in seen or call.get('type') != 'function'
                or not isinstance(fn.get('name'), str) or not isinstance(fn.get('arguments'), str)):
            raise ProbeError('malformed tool call in fixture')
        seen.add(call_id)
        tools.append({'role': 'tool', 'tool_call_id': call_id,
                      'content': 'Synthetic tool observation: command finished; no command was executed.'})
    return messages + [assistant] + tools


def run(args):
    plan_path, context_path, capacity_path = map(Path, (args.plan, args.context_file, args.capacity_report))
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    capacity = json.loads(capacity_path.read_text(encoding='utf-8'))
    context = context_path.read_text(encoding='utf-8')
    if not context or sha(plan['prompt'].encode('utf-8')) != plan['prompt_sha256'] or sha(canonical(plan['tools'])) != plan['tools_sha256']:
        raise ProbeError('synthetic context empty or frozen prompt/tool hash mismatch')
    if (capacity.get('model') != args.model or not capacity.get('variant') or not capacity.get('capacity_report')
            or not capacity.get('engine_id')
            or type(capacity.get('context_tokens')) is not int or capacity['context_tokens'] < 262144
            or type(capacity.get('measured_full_context_slots')) is not int
            or args.admission > capacity['measured_full_context_slots']):
        raise ProbeError('missing or insufficient measured full-context capacity evidence')
    if (args.admission < 1 or args.window_min_tokens < 1 or args.window_max_tokens < args.window_min_tokens
            or args.window_max_tokens + args.synthetic_max_tokens > capacity['context_tokens']
            or args.min_distinct_tokens < 1 or args.min_distinct_tokens > args.window_min_tokens
            or args.alignment_allowance < 0 or args.alignment_allowance >= args.window_min_tokens
            or args.synthetic_max_tokens < 1 or args.tool_gap_seconds < 0 or args.http_timeout <= 0):
        raise ProbeError('invalid selected fixture window, allowance or timeout')
    for endpoint in (args.api_base, args.metrics_url):
        parsed = urlsplit(endpoint)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ProbeError('fixture endpoints must not contain credentials, query strings or fragments')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    run_id = uuid.uuid4().hex
    lock = threading.Lock()
    log = output / 'calls.jsonl'
    meta = {'run_id': run_id, 'synthetic_only': True, 'admission': args.admission, 'model': args.model,
            'api_base': args.api_base, 'metrics_url': args.metrics_url,
            'capacity_report_path': str(capacity_path.resolve()), 'plan_path': str(plan_path.resolve()),
            'capacity_report_sha256': sha(capacity_path.read_bytes()), 'plan_sha256': sha(plan_path.read_bytes()),
            'prompt_sha256': plan['prompt_sha256'], 'tools_sha256': plan['tools_sha256'],
            'context_sha256': sha(context.encode('utf-8')), 'window_min_tokens': args.window_min_tokens,
            'window_max_tokens': args.window_max_tokens, 'alignment_allowance': args.alignment_allowance,
            'min_distinct_tokens': args.min_distinct_tokens, 'engine_id': capacity['engine_id'],
            'synthetic_max_tokens': args.synthetic_max_tokens, 'tool_gap_seconds': args.tool_gap_seconds,
            'variant': capacity['variant'], 'context_tokens': capacity['context_tokens'],
            'measured_full_context_slots': capacity['measured_full_context_slots']}
    (output / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    def call(label, messages, previous=None):
        request = {'model': args.model, 'messages': messages, 'tools': plan['tools'], 'tool_choice': 'auto',
                   'temperature': 0, 'max_tokens': args.synthetic_max_tokens, 'return_token_ids': True}
        started = time.time()
        response = post(args.api_base.rstrip('/') + '/chat/completions', request, args.http_timeout)
        ended = time.time()
        prompt, cached, tokens, message = checked_response(response, label)
        prefix_equal = None if previous is None else tokens[:len(previous)] == previous
        row = {'label': label, 'started': started, 'finished': ended, 'prompt_tokens': prompt, 'cached_tokens': cached,
               'prompt_token_sha256': sha(canonical(tokens)), 'previous_prompt_is_exact_prefix': prefix_equal,
               'finish_reason': response['choices'][0].get('finish_reason'), 'message': message}
        with lock:
            with log.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
                f.flush()
                os.fsync(f.fileno())
        if not args.window_min_tokens <= prompt <= args.window_max_tokens and previous is None:
            raise ProbeError(label + ': actual prompt length outside selected window')
        if previous is not None:
            if not prefix_equal:
                raise ProbeError(label + ': chat template changed the exact prefix; result is inconclusive')
            if cached < max(0, len(previous) - args.alignment_allowance):
                raise ProbeError(label + ': cached tokens below prior prefix minus alignment allowance')
        return {'tokens': tokens, 'message': message, 'started': started, 'finished': ended, 'cached': cached}

    def first_messages(i):
        return [{'role': 'system', 'content': plan['prompt']},
                {'role': 'user', 'content': 'Synthetic cache fixture ' + run_id + '/' + str(i) + '\n' + context
                 + '\nCall an available tool now. The tool output is simulated; do not submit a patch.'}]

    def parallel(requests):
        barrier = threading.Barrier(len(requests))
        def invoke(entry):
            label, messages, prior = entry
            barrier.wait(timeout=30)
            return call(label, messages, prior)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(requests)) as pool:
            return list(pool.map(invoke, requests))

    def require_distinct(items):
        for i in range(len(items)):
            for j in range(i):
                a, b = items[i]['tokens'], items[j]['tokens']
                common = next((k for k, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))
                if min(len(a), len(b)) - common < args.min_distinct_tokens:
                    raise ProbeError('fixture contexts do not have enough distinct token suffix')

    result = {'status': 'blocked', 'multi_live_replacement_exercised': False,
              'limitations': ['A synthetic check does not establish physical full-context capacity.',
                              'Request overlap does not establish simultaneous engine scheduling; endpoints must identify the same isolated replica.',
                              'Cached-token reports and zero preemptions do not separately prove GDN state correctness.',
                              'MTP correctness, KV-scale quality and engine identity require separate evidence.']}
    if args.admission == 1:
        result['limitations'].append('One-slot mode did not test an idle live prefix under a concurrent replacement.')
    try:
        before = metrics(get_text(args.metrics_url, args.http_timeout))
        first = [first_messages(i) for i in range(args.admission)]
        warmed = parallel([('warm-' + str(i), msgs, None) for i, msgs in enumerate(first)])
        if args.admission > 1 and max(r['started'] for r in warmed) >= min(r['finished'] for r in warmed):
            raise ProbeError('warm HTTP requests did not overlap')
        require_distinct(warmed)
        histories = [continuation(msgs, item['message']) for msgs, item in zip(first, warmed)]
        time.sleep(args.tool_gap_seconds)
        if args.admission >= 2:
            replacement = call('replacement', first_messages(args.admission), None)
            require_distinct(warmed + [replacement])
            survivors = range(args.admission - 1)
        else:
            survivors = range(1)
        retained = parallel([('retained-' + str(i), histories[i], warmed[i]['tokens']) for i in survivors])
        if args.admission >= 2:
            result['multi_live_replacement_exercised'] = True
        if args.admission == 1:
            replacement = call('sequential-replacement', first_messages(1), None)
            require_distinct(warmed + [replacement])
        after = metrics(get_text(args.metrics_url, args.http_timeout))
        no_preemption(before, after)
        result.update(status='passed', before_metrics=before, after_metrics=after,
                      retained=[{'prior_tokens': len(warmed[i]['tokens']), 'cached_tokens': retained[n]['cached']}
                                for n, i in enumerate(survivors)])
    except Exception as exc:
        result['error'] = type(exc).__name__ + ': ' + str(exc)
    (output / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    if result['status'] != 'passed':
        raise ProbeError(result.get('error', 'cache check failed'))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('api-base', 'metrics-url', 'model', 'plan', 'capacity-report', 'context-file', 'output'):
        p.add_argument('--' + name, required=True)
    for name in ('admission', 'window-min-tokens', 'window-max-tokens', 'min-distinct-tokens', 'alignment-allowance'):
        p.add_argument('--' + name, type=int, required=True)
    p.add_argument('--tool-gap-seconds', type=float, required=True)
    p.add_argument('--synthetic-max-tokens', type=int, default=256)
    p.add_argument('--http-timeout', type=float, default=7200)
    args = p.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == '__main__':
    main()
