"""Opt-in vLLM attention observer and static scale injector.

Installed via sitecustomize in each vLLM worker. This targets the Attention API
in the pinned runtime; unexpected APIs, scales, and layer names fail closed.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import torch

MODE = os.environ.get('SWEMERA_KV_MODE', '')
DIR = Path(os.environ.get('SWEMERA_KV_DIR', '.'))
MAX_FP8 = 448.0
_state = {}
_scales = None


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.kv-', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(obj, f, sort_keys=True, allow_nan=False)
            f.write('\n')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def layer_file(name, kind):
    digest = hashlib.sha256(name.encode()).hexdigest()[:16]
    return DIR / kind / (str(os.getpid()) + '-' + digest + '.json')


def probe_values(name):
    bits = int.from_bytes(hashlib.sha256(name.encode()).digest()[:3], 'big')
    return {key: (16 + ((bits >> (i * 5)) & 31)) / 1024. for i, key in enumerate('qkv')}


def install_scales(layer, name):
    global _scales
    if MODE != 'probe' and _scales is None:
        with open(os.environ['SWEMERA_KV_SCALES'], encoding='utf-8') as f:
            doc = json.load(f)
        if doc.get('format') != 'swemera-kv-scales-v1':
            raise ValueError('invalid KV scales format')
        _scales = doc['layers']
    if MODE == 'probe':
        values = probe_values(name)
    else:
        if name not in _scales:
            raise ValueError('missing KV scales for ' + name)
        values = _scales[name]
    result = {}
    for key in ('q', 'k', 'v'):
        val = float(values[key])
        if not math.isfinite(val) or val <= 0:
            raise ValueError('invalid ' + key + ' scale for ' + name)
        tensor = getattr(layer, '_' + key + '_scale')
        if tensor.numel() != 1:
            raise ValueError('expected scalar ' + key + ' scale for ' + name)
        tensor.fill_(val)
        setattr(layer, '_' + key + '_scale_float', float(tensor.item()))
        cpu_name = '_' + key + '_scale_cpu'
        if hasattr(layer, cpu_name):
            getattr(layer, cpu_name).fill_(val)
        result[key] = {'device': float(tensor.item()),
                       'float': getattr(layer, '_' + key + '_scale_float'),
                       'cpu': float(getattr(layer, cpu_name).item()) if hasattr(layer, cpu_name) else None}
    result.update(layer=name, backend=type(layer.impl).__module__ + '.' + type(layer.impl).__name__,
                  cache_dtype=str(layer.kv_cache_dtype), pid=os.getpid())
    if not str(layer.kv_cache_dtype).startswith('fp8'):
        raise ValueError('scales requested but KV cache is not FP8: ' + name)
    atomic_json(layer_file(name, 'readback'), result)


def observe(layer, name, query, key, value):
    # A sentinel enables observation only after warmup/health checks. Eager is
    # mandatory: Python hooks cannot count cudagraph replays or compiled graphs.
    if not (DIR / 'OBSERVE').is_file():
        return
    from vllm.model_executor.layers.attention.attention import get_attention_context
    metadata, _, _, slots = get_attention_context(name)
    if metadata is None or slots is None:
        return
    if query is None or key is None or value is None:
        raise RuntimeError('missing Q/K/V in ' + name)
    if not all(x.dtype in (torch.float16, torch.bfloat16, torch.float32) for x in (query, key, value)):
        raise RuntimeError('expected floating pre-quantization Q/K/V in ' + name)
    slots = slots.reshape(-1)
    n = slots.numel()
    if any(x.shape[0] < n for x in (query, key, value)):
        raise RuntimeError('slot mapping exceeds Q/K/V rows for ' + name)
    if n == 0:
        return
    # Slot -1 denotes padded/unwritten rows, including padded graph rows.
    mask = slots[:n] >= 0
    # Transfer one small reduction per layer, rather than synchronizing once
    # for each of Q, K, V and the row count.
    reductions = torch.stack([mask.sum().to(torch.float32)] + [
        x[:n].reshape(n, -1).abs().amax(dim=1).masked_fill(~mask, 0).amax().to(torch.float32)
        for x in (query, key, value)])
    count, *maxima = reductions.tolist()
    count = int(count)
    if not count:
        return
    old = _state.setdefault(name, {'layer': name, 'calls': 0, 'tokens': 0,
                                    'amax': {'q': 0., 'k': 0., 'v': 0.}, 'pid': os.getpid()})
    for label, maximum in zip(('q', 'k', 'v'), maxima):
        maximum = float(maximum)
        if not math.isfinite(maximum):
            raise RuntimeError('nonfinite activation ' + name + '/' + label)
        old['amax'][label] = max(old['amax'][label], maximum)
    old['calls'] += 1
    old['tokens'] += count
    if old['calls'] % 32 == 0 or (DIR / 'FLUSH').is_file():
        atomic_json(layer_file(name, 'stats'), old)


def install():
    if MODE not in ('observe', 'load', 'probe'):
        raise ValueError('SWEMERA_KV_MODE must be observe or load')
    from vllm.model_executor.layers.attention.attention import Attention
    if MODE in ('load', 'probe'):
        original = Attention.process_weights_after_loading
        def loaded(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            install_scales(self, self.layer_name)
            if MODE == 'probe':
                backend_forward = self.impl.forward
                layer = self
                def probe_forward(*a, **kw):
                    result = backend_forward(*a, **kw)
                    # args are layer, query, key, value, cache, metadata.
                    if (DIR / 'PROBE_FORWARD').is_file() and len(a) >= 6 and a[5] is not None:
                        path = layer_file(layer.layer_name, 'forward')
                        if not path.exists():
                            atomic_json(path, {
                                'layer': layer.layer_name, 'pid': os.getpid(),
                                'backend': type(layer.impl).__module__ + '.' + type(layer.impl).__name__,
                                'q': layer._q_scale_float, 'k': layer._k_scale_float,
                                'v': layer._v_scale_float,
                                'attention_scale': getattr(layer.impl, 'scale', None),
                                'bmm1_scale': getattr(layer.impl, 'bmm1_scale', None),
                                'bmm2_scale': getattr(layer.impl, 'bmm2_scale', None),
                            })
                    return result
                self.impl.forward = probe_forward
            return result
        Attention.process_weights_after_loading = loaded
    else:
        original = Attention.forward
        def wrapped(self, query, key, value, *args, **kwargs):
            observe(self, self.layer_name, query, key, value)
            return original(self, query, key, value, *args, **kwargs)
        Attention.forward = wrapped
