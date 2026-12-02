"""Bounded parallel verification of immutable checkpoint files."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import time
import json
from quantization.prepare import sha


def json_safe(value):
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(set,frozenset)):return sorted((json_safe(v) for v in value),key=lambda v:json.dumps(v,sort_keys=True))
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    return value


def verify_files(directory,expected,workers=4):
    directory=Path(directory)
    started=time.monotonic()
    def check(item):
        name,digest=item
        if sha(directory/name)!=digest:raise ValueError('Checkpoint file hash mismatch: '+name)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending=[pool.submit(check,item) for item in expected.items()]
        for count,future in enumerate(as_completed(pending),1):
            future.result()
            if count==1 or count%64==0 or count==len(pending):
                print(f'verified_checkpoint_files={count}/{len(pending)} elapsed_s={time.monotonic()-started:.1f}',flush=True)
