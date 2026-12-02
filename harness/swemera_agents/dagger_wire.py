import copy
import hashlib
import json

VERSION = 'dagger-wire-v1'

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()

def encode(messages, provider):
    """Return provider wire history, retaining canonical history separately for exact audit."""
    wire = copy.deepcopy(messages)
    if provider not in ('student', 'teacher'):
        raise ValueError('unknown provider')
    if provider == 'teacher':
        for msg in wire:
            if msg.get('role') == 'assistant':
                if 'reasoning_content' not in msg and 'reasoning' in msg:
                    msg['reasoning_content'] = msg['reasoning']
                msg.pop('reasoning', None)
    return wire
