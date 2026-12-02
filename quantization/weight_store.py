"""Bounded writeback for the audited ModelOpt 0.48 Accelerate integration.

Disk updates live in an owned overlay; original checkpoint/offload files are
never modified. Keep the overlay until all hooks, checkpoints and exports finish.
"""
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import uuid

import torch
from safetensors.torch import save_file

WRITEBACK_SHA256 = "77a66232ed8c1759ac80ad643da05440b9a05b4b8230bbae035826b18303cbb3"
FORMAT = "swemera.disk-weight-overlay.v1"


class DiskWeightOverlay:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        marker = self.root / "owner.json"
        if marker.exists():
            if json.loads(marker.read_text()).get("format") != FORMAT:
                raise RuntimeError(f"Unrecognized weight overlay: {self.root}")
        elif any(self.root.iterdir()):
            raise RuntimeError(f"Refusing nonempty unowned weight overlay: {self.root}")
        else:
            marker.write_text(json.dumps({"format": FORMAT}))
        self.writes = 0
        self.bytes_written = 0

    def write(self, loader, key, tensor):
        # One CPU tensor at a time, never a model-sized CPU state_dict.
        cpu = tensor.detach().to("cpu").contiguous()
        destination = self.root / (hashlib.sha256(key.encode()).hexdigest() + ".safetensors")
        temporary = self.root / ("." + uuid.uuid4().hex + ".tmp")
        try:
            save_file({"value": cpu}, str(temporary))
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            os.replace(temporary, destination)
            directory = os.open(self.root, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)
        # Commit the hook's pointer only after durable atomic replacement.
        loader.index[key] = {"safetensors_file": str(destination), "weight_name": "value",
                             "dtype": str(cpu.dtype).removeprefix("torch.")}
        loader.state_dict.pop(key, None)
        if key not in loader.all_keys:
            loader.all_keys.append(key)
        self.writes += 1
        self.bytes_written += cpu.numel() * cpu.element_size()

    def writeback(self, module, align_hook):
        from accelerate.utils.offload import PrefixedDataset
        buffer_names = {name for name, _ in module.named_buffers()}
        prefixed = isinstance(align_hook.weights_map, PrefixedDataset)
        loader = align_hook.weights_map.dataset if prefixed else None
        for name, tensor in module.state_dict(keep_vars=True).items():
            if tensor.device.type == "meta":
                continue
            key = align_hook.weights_map.prefix + name if prefixed else name
            w_map = loader.state_dict if prefixed else align_hook.weights_map
            if loader is not None and hasattr(loader, "index") and key in loader.index:
                self.write(loader, key, tensor)
            elif key in w_map:
                w_map[key] = tensor.detach().to(w_map[key].device, dtype=w_map[key].dtype)
            elif align_hook.offload_buffers and name in buffer_names:
                if loader is not None and hasattr(loader, "index"):
                    self.write(loader, key, tensor)
                else:
                    w_map[key] = tensor.detach().cpu()


@contextmanager
def install_disk_weight_writeback(root):
    import modelopt.torch.quantization.plugins.accelerate as integration
    original = integration._writeback_params_to_weights_map
    actual = hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
    if actual != WRITEBACK_SHA256:
        raise RuntimeError(f"Unaudited ModelOpt weight writeback source: {actual}")
    overlay = DiskWeightOverlay(root)
    integration._writeback_params_to_weights_map = overlay.writeback
    try:
        yield overlay
    finally:
        integration._writeback_params_to_weights_map = original
