"""Bounded disk activation banks for the audited ModelOpt 0.48.0 wheel.

Only scheduling/storage glue is replaced. Quantization numerical code is unchanged.
Committed resume banks are durable. Only owned, unreferenced transient UUID
banks are removed; checkpoint files are never deleted.
"""
from contextlib import contextmanager
import hashlib
import inspect
import os
from pathlib import Path
import uuid
import json
import shutil
import weakref
import sys

import torch

FORMAT = "swemera.activation-bank.v1"
HASHES = {
    "layerwise_calib": "a239bdbe5b9d065c9dc5c6683b8b43a4ecf4afd41a45926c667b6f849f0992e8",
    "model_calib": "30a55f25ecce882c2d69adbaf9a337ef99e513b4aa924ddc8470bed816ce543a",
}


def _evict(path):
    # filesystem/cache pages count against the container memory limit too. Flush each
    # completed sample and advise eviction rather than retaining a whole bank.
    with open(path, "rb") as stream:
        os.fsync(stream.fileno())
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


class DiskBank:
    def __init__(self, path, count=0):
        self.path = Path(path).resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        self.count = count

    def append(self, batch):
        dest = self.path / f"{self.count:08d}.pt"
        if dest.exists():
            raise FileExistsError(dest)
        temp = dest.with_suffix(".tmp")
        # torch's storage serializer preserves dtype, stride and intra-batch
        # aliases, unlike recursive tensor.to('cpu') transformations.
        torch.save(batch, temp)
        _evict(temp)
        os.replace(temp, dest)
        self.count += 1

    def __len__(self):
        return self.count

    def __iter__(self):
        for i in range(self.count):
            yield self.load(i)

    def load(self, i):
        path = self.path / f"{i:08d}.pt"
        # Original location tags preserve CPU masks and GPU hidden states.
        batch = torch.load(path, weights_only=True)
        _evict(path)
        return batch

    def descriptor(self):
        return {"format": FORMAT, "path": str(self.path), "count": self.count}


class DiskCursor:
    def __init__(self, bank):
        self.bank = bank
        self.index = 0
        self.remaining = len(bank)

    def __bool__(self):
        return self.remaining > 0

    def popleft(self):
        batch = self.bank.load(self.index)
        self.index += 1
        self.remaining -= 1
        return batch

    def clear(self):
        self.remaining = 0
        # Skipped layers retain their state inside _SkipLayer until cleanup.
        # Match deque.clear(): release the bank, not just its readable count.
        self.bank = None


@contextmanager
def install_activation_store(root):
    """Patch audited wheel storage glue for one single-threaded quantize call.

    Keep root and its banks for checkpoint resume. Source hashes fail closed
    before any patch. Checkpoints contain versioned plain-dict bank references.
    """
    import modelopt.torch.quantization.utils.layerwise_calib as lw
    import modelopt.torch.quantization.model_calib as mc

    for module, key in ((lw, "layerwise_calib"), (mc, "model_calib")):
        actual = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        if actual != HASHES[key]:
            raise RuntimeError(f"Unaudited ModelOpt source {key}: {actual}")
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    originals = []
    stats = {"replayed_batches": 0}
    live = weakref.WeakSet()
    protected_file = root / 'protected.json'
    protected = set(json.loads(protected_file.read_text())) if protected_file.exists() else set()
    pending = set()

    def protect(paths):
        temp = protected_file.with_suffix('.tmp')
        temp.write_text(json.dumps(sorted(paths)))
        with open(temp, 'rb') as f:
            os.fsync(f.fileno())
        os.replace(temp, protected_file)

    def collect():
        retained = protected | {str(bank.path) for bank in live}
        for path in root.iterdir():
            # Only UUID banks this adapter marked as disposable cache qualify.
            if (path.is_dir() and not path.is_symlink() and path.resolve().parent == root and len(path.name) == 32 and
                    all(c in '0123456789abcdef' for c in path.name) and
                    (path / '.owned-transient-bank').is_file() and str(path) not in retained):
                shutil.rmtree(path)

    def replace(owner, name, value):
        originals.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    def new_bank():
        collect()
        bank = DiskBank(root / uuid.uuid4().hex)
        (bank.path / '.owned-transient-bank').write_text(FORMAT)
        live.add(bank)
        return bank

    original_move = lw._move_to_device
    original_load = lw._load_checkpoint_file

    def load_checkpoint(path, map_location, **kwargs):
        if Path(path).name == 'next_inputs.pt':
            # Inspect metadata only: reject legacy whole-bank checkpoints
            # before allocating their tensor storage on CPU or GPU.
            descriptor = torch.load(path, map_location='meta', weights_only=True)
            if not isinstance(descriptor, dict) or descriptor.get('format') != FORMAT:
                raise RuntimeError('Activation resume requires ' + FORMAT + '; use a fresh checkpoint directory')
            return descriptor
        return original_load(path, map_location, **kwargs)

    def move(obj, device):
        if isinstance(obj, DiskBank):
            pending.add(str(obj.path))
            # Protect both old and new commit until manifest has atomically
            # advanced. A crash here can only retain an extra bank.
            protect(protected | pending)
            return obj.descriptor()
        if isinstance(obj, dict) and obj.get("format") == FORMAT:
            bank = DiskBank(obj["path"], obj["count"])
            live.add(bank)
            for i in range(len(bank)):
                if not (bank.path / f"{i:08d}.pt").is_file():
                    raise FileNotFoundError(f"Incomplete activation bank: {bank.path}, batch {i}")
            return bank
        return original_move(obj, device)

    original_manifest = lw._write_manifest

    def write_manifest(*args, **kwargs):
        nonlocal protected
        original_manifest(*args, **kwargs)
        protected = set(pending)
        pending.clear()
        protect(protected)
        collect()

    # Compile two audited methods with only container operations substituted.
    # This keeps all state transitions and exception behavior identical.
    import textwrap
    cls = lw.LayerActivationCollector
    replacements = {
        "_set_layer_states": [
            ("deque(prev.collected_inputs)", "DiskCursor(prev.collected_inputs)"),
            ("cur.collected_inputs = []", "cur.collected_inputs = new_bank()"),
        ],
        "get_input_activations": [("inputs = list(info.collected_inputs)", "inputs = info.collected_inputs")],
    }
    try:
        for name, edits in replacements.items():
            source = textwrap.dedent(inspect.getsource(getattr(cls, name)))
            for old, new in edits:
                if source.count(old) != 1:
                    raise RuntimeError(f"Patch anchor mismatch: {name}: {old}")
                source = source.replace(old, new)
            namespace = dict(vars(lw), DiskCursor=DiskCursor, new_bank=new_bank)
            exec(compile("from __future__ import annotations\n" + source, lw.__file__ + ":disk-store", "exec"), namespace)
            replace(cls, name, namespace[name])
        # Release the caller's previous batch before loading the next. Stock
        # loops leave the previous args alive during iterator.__next__.
        source = inspect.getsource(mc.layerwise_calibrate)
        anchor = "                    m(*args, **kwargs_input)"
        if source.count(anchor) != 1:
            raise RuntimeError("Patch anchor mismatch: layerwise replay")
        source = source.replace(anchor, anchor + "\n                    del args, kwargs_input")
        source = source.replace(anchor, "                    _disk_replay_note()\n" + anchor)
        def replay_note():
            stats['replayed_batches'] += 1
        namespace = dict(vars(mc), _disk_replay_note=replay_note)
        exec(compile("from __future__ import annotations\n" + source, mc.__file__ + ":disk-store", "exec"), namespace)
        original_layerwise = mc.layerwise_calibrate
        patched_layerwise = namespace["layerwise_calibrate"]
        # model_quant imports this function by value; patch its alias too.
        # Identity checks keep unrelated attributes untouched.
        for module_name, module in list(sys.modules.items()):
            if module_name.startswith('modelopt.torch.quantization') and getattr(module, 'layerwise_calibrate', None) is original_layerwise:
                replace(module, 'layerwise_calibrate', patched_layerwise)
        replace(lw, "_move_to_device", move)
        replace(lw, "_load_checkpoint_file", load_checkpoint)
        replace(lw, "_write_manifest", write_manifest)
        yield stats
    finally:
        for owner, name, original in reversed(originals):
            setattr(owner, name, original)
