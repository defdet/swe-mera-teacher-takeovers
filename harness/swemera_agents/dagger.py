import asyncio
import hashlib
import json
import os
import time

import httpx
from openai import AsyncOpenAI
from .gated import GatedAgent, SYSTEM_PROMPT, TOOLS
from .dagger_wire import VERSION, digest, encode
from .basic import now


class DaggerAgent(GatedAgent):
    """One student trajectory and at most one permanent teacher continuation."""
    def __init__(self, *args, teacher_api_base=None, teacher_model=None,
                 switch_seed=None, switch_min_turn=None, switch_max_turn=None, **kwargs):
        if not teacher_api_base or not teacher_model or switch_seed is None or switch_min_turn is None or switch_max_turn is None:
            raise ValueError('teacher endpoint, model, seed and switch window are required')
        if kwargs.get('max_tokens') is not None:
            raise ValueError('DAgger must not cap generation tokens')
        lo, hi = int(switch_min_turn), int(switch_max_turn)
        if lo < 1 or hi < lo:
            raise ValueError('invalid switch window')
        super().__init__(*args, **kwargs)
        if str(self.client.base_url).rstrip('/') == str(teacher_api_base).rstrip('/'):
            raise ValueError('student and teacher must use distinct logging proxies')
        # SDK defaults retry ambiguous POSTs, which would create extra attempts.
        self.client = self.client.with_options(max_retries=0)
        self.teacher_model = str(teacher_model)
        self.teacher_client = AsyncOpenAI(base_url=teacher_api_base, api_key='dummy', max_retries=0,
                                          timeout=self.vclock_real_timeout_s + 60 if self.vclock else 1800)
        self.dagger_base_tag = self.tag + '~' + hashlib.sha256(str(switch_seed).encode()).hexdigest()
        self.switch_seed = str(switch_seed)
        self.switch_window = (lo, hi)
        h = hashlib.sha256(self.switch_seed.encode('utf-8')).digest()
        self.student_turns = lo + int.from_bytes(h, 'big') % (hi - lo + 1)
        self.dagger_role = 'student'
        self.tag = self.dagger_base_tag + '/student/' + hashlib.sha256(self.switch_seed.encode()).hexdigest()
        self.dagger_started = False
        self._released = False

    @staticmethod
    def name():
        return 'swemera-dagger'

    def version(self):
        return '0.2'

    def durable(self, path, record):
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps({'t': now(), **record}, ensure_ascii=False) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def coord(self, phase):
        path = os.environ.get('DAGGER_COORD_EVENTS')
        if path:
            sample = os.environ.get('DAGGER_SAMPLE_ID')
            if not sample:
                raise ValueError('DAGGER_SAMPLE_ID required with DAGGER_COORD_EVENTS')
            self.durable(path, {'sample_id': sample, 'phase': phase})

    async def signal_done(self):
        # Idempotent per backend; failure is durable evidence for reconciliation.
        base = str(self.client.base_url).rstrip('/')
        root = base[:-3] if base.endswith('/v1') else base
        try:
            async with httpx.AsyncClient(timeout=5) as http:
                reply = await http.post(root + '/proxy/done', headers={'X-Swemera-Tag': self.tag})
            if not 200 <= reply.status_code < 300:
                raise RuntimeError('proxy returned ' + str(reply.status_code))
            self.event('proxy_done', status=reply.status_code, role=self.dagger_role)
            if self.dagger_role == 'student' and not self._released:
                self._released = True
                self.coord('student_release')
        except Exception as e:
            self.event('proxy_done_failed', error=repr(e)[:300], role=self.dagger_role)
            raise

    async def call_llm_retrying(self, messages, step):
        # A transport failure or timeout can follow a paid generation; never retry.
        wire = encode(messages, self.dagger_role)
        audit = self.logs_dir / 'dagger-wire.jsonl'
        request = {'model': self.served_model, 'messages': wire, 'tools': TOOLS,
                   'tool_choice': 'auto', **self.sampling, 'extra_body': self.extra_body}
        record = {'version': VERSION, 'step': step, 'role': self.dagger_role,
                  'canonical': messages, 'canonical_sha256': digest(messages), 'wire': request,
                  'wire_sha256': digest(request), 'prompt_sha256': hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
                  'tools_sha256': digest(TOOLS)}
        self.durable(audit, {'event': 'request', **record})
        started = time.monotonic()
        try:
            response = await asyncio.wait_for(self.client.chat.completions.create(
                **request, extra_headers={'X-Swemera-Tag': f'{self.tag}/step-{step}'}),
                timeout=self.call_timeout() if self.dagger_role == 'student' else max(self.left(), 0.01))
            raw = response.model_dump(mode='json')
            if not response.choices or response.choices[0].finish_reason not in ('stop', 'tool_calls') or response.usage is None:
                raise ValueError('incomplete response; sample fenced')
            self.durable(audit, {'event': 'response', 'step': step, 'role': self.dagger_role,
                                 'wire_sha256': record['wire_sha256'], 'response': raw,
                                 'response_sha256': digest(raw), 'wall_s': time.monotonic() - started})
            return response
        except BaseException as e:
            self.durable(audit, {'event': 'ambiguous', 'step': step, 'role': self.dagger_role,
                                 'wire_sha256': record['wire_sha256'], 'wall_s': time.monotonic() - started,
                                 'error': type(e).__name__})
            raise

    async def call_llm(self, messages, step):
        if not self.dagger_started:
            self.event('dagger_plan', seed=self.switch_seed, switch_window=self.switch_window,
                       student_turns=self.student_turns, student_model=self.served_model,
                       teacher_model=self.teacher_model, student_proxy=str(self.client.base_url),
                       teacher_proxy=str(self.teacher_client.base_url), prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
                       tools_sha256=digest(TOOLS), wire_version=VERSION)
            self.coord('student')
            self.dagger_started = True
        if self.dagger_role == 'student' and step > self.student_turns:
            # The preceding iteration has completed all tools and flushed messages.
            await self.signal_done()
            self.client = self.teacher_client
            self.served_model = self.teacher_model
            self.tag = self.dagger_base_tag + '/teacher/' + hashlib.sha256(self.switch_seed.encode()).hexdigest()
            self.dagger_role = 'teacher'
            self.prev_prompt = None
            self.event('dagger_switch', step=step, student_turns=self.student_turns,
                       prefix_messages=len(messages), prefix_sha256=digest(messages))
            self.coord('teacher')
        self.event('dagger_call', step=step, role=self.dagger_role, model=self.served_model)
        if self.dagger_role == 'student':
            return await super().call_llm(messages, step)
        # Teacher wall time is already part of elapsed(); do not subtract it via vclock.
        sampling, extra = self.sampling, self.extra_body
        self.sampling, self.extra_body = {'temperature': 1.0, 'top_p': 1.0}, {}
        self.last_charge = {}
        try:
            return await self.call_llm_retrying(messages, step)
        finally:
            self.sampling, self.extra_body = sampling, extra

    async def run(self, *args, **kwargs):
        try:
            return await super().run(*args, **kwargs)
        finally:
            self.coord('grading')
