"""Overlay an optional standalone native MTP safetensors file onto pinned Q0."""
import hashlib
import json
from pathlib import Path
import struct
import sys

SHARD = "model-00011-of-00011.safetensors"
NORM = "model.language_model.norm.weight"


def header(path):
    size = path.stat().st_size
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"truncated safetensors: {path.name}")
        length = struct.unpack("<Q", raw)[0]
        if length > min(size - 8, 100 * 1024 * 1024):
            raise ValueError(f"invalid header length: {path.name}")
        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"duplicate JSON key: {key}")
                result[key] = value
            return result
        meta = json.loads(f.read(length), object_pairs_hook=unique)
    data_size = size - 8 - length
    tensors = {k: v for k, v in meta.items() if k != "__metadata__"}
    ranges = []
    for name, spec in tensors.items():
        start, end = spec["data_offsets"]
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start <= end <= data_size:
            raise ValueError(f"invalid tensor offsets: {name}")
        ranges.append((start, end))
    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise ValueError(f"overlapping or noncontiguous data in {path.name}")
        cursor = end
    if cursor != data_size:
        raise ValueError(f"unclaimed data in {path.name}")
    return 8 + length, tensors


def main(model, overlay):
    if (overlay / "stock").exists():
        if list(overlay.iterdir()) != [overlay / "stock"]:
            raise ValueError("unexpected files alongside stock marker")
        return
    parts = sorted(overlay.glob("mtp.part*"))
    if not parts or [p.name for p in parts] != [f"mtp.part{i:04d}" for i in range(len(parts))]:
        raise ValueError("missing or nonconsecutive MTP parts")
    if {p.name for p in overlay.iterdir()} != {p.name for p in parts} | {"mtp.sha256"}:
        raise ValueError("unexpected MTP overlay files")
    checksum = (overlay / "mtp.sha256").read_text().split()
    if len(checksum) != 2 or checksum[1] != "mtp.safetensors":
        raise ValueError("invalid MTP checksum file")
    assembled = overlay / "mtp.safetensors"
    digest = hashlib.sha256()
    with assembled.open("wb") as out:
        for part in parts:
            with part.open("rb") as source:
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
                    out.write(chunk)
    if digest.hexdigest() != checksum[0]:
        raise ValueError("MTP SHA-256 mismatch")

    shard = model / SHARD
    base_offset, base = header(shard)
    tuned_offset, tuned = header(assembled)
    base_mtp = {k for k in base if k.startswith("mtp.")}
    if len(base_mtp) != 15 or set(base) != base_mtp | {NORM}:
        raise ValueError("unexpected pinned final shard tensor set")
    if set(tuned) != base_mtp:
        raise ValueError("tuned MTP keys do not match pinned final shard")
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    if {k for k, v in index.items() if v == SHARD} != set(base):
        raise ValueError("final shard index mapping differs from shard")
    if {k for k in index if k.startswith("mtp.")} != base_mtp:
        raise ValueError("MTP index mapping differs from shard")
    for name in sorted(base_mtp):
        old, new = base[name], tuned[name]
        if old["dtype"] != "F16" or new["dtype"] != old["dtype"] or new["shape"] != old["shape"]:
            raise ValueError(f"MTP dtype or shape mismatch: {name}")
        count = 1
        for dim in old["shape"]:
            if not isinstance(dim, int) or dim < 0:
                raise ValueError(f"invalid shape: {name}")
            count *= dim
        if old["data_offsets"][1] - old["data_offsets"][0] != count * 2 or new["data_offsets"][1] - new["data_offsets"][0] != count * 2:
            raise ValueError(f"MTP tensor byte length mismatch: {name}")
    # Modify only the existing MTP data spans; the original header, other tensor,
    # index, offsets and shard length therefore remain byte-for-byte unchanged.
    with assembled.open("rb") as source, shard.open("r+b") as dest:
        for name in sorted(base_mtp):
            start, end = tuned[name]["data_offsets"]
            source.seek(tuned_offset + start)
            dest.seek(base_offset + base[name]["data_offsets"][0])
            remaining = end - start
            while remaining:
                chunk = source.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError(f"truncated MTP data: {name}")
                dest.write(chunk)
                remaining -= len(chunk)
    print("Applied verified native MTP overlay (15 FP16 tensors)")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
