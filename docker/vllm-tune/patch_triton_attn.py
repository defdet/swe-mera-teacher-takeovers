"""Make vLLM's Triton attention launch parameters tunable via env vars (benchmarking on Turing).

Defaults are vLLM's own values, so with no env set the behaviour is unchanged.
  SWEMERA_ATTN_SEGMENTS      3D (split-KV) decode segments per sequence (16; power of 2)
  SWEMERA_ATTN_DECODE_TILE   KV tile size of the decode kernel (16)
  SWEMERA_ATTN_PREFILL_TILE  KV tile size of the 2D/prefill kernel (32)
  SWEMERA_ATTN_WARPS         num_warps for the attention kernel (Triton default)
  SWEMERA_ATTN_PREFILL_BLOCK_M  query rows per program when the batch has a prefill (16 for GQA <= 16)
Every target must match exactly once, or the build fails.
"""

import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1]) / "v1" / "attention"
PATCHES = {
    ROOT / "backends" / "triton_attn.py": [
        ("NUM_PAR_SOFTMAX_SEGMENTS = 16  # Number of parallel tiled softmax segments",
         'NUM_PAR_SOFTMAX_SEGMENTS = int(__import__("os").environ.get("SWEMERA_ATTN_SEGMENTS", "16"))'),
    ],
    ROOT / "ops" / "triton_unified_attention.py": [
        ("    if is_prefill:\n        return 32\n",
         '    if is_prefill:\n        return int(__import__("os").environ.get("SWEMERA_ATTN_PREFILL_TILE", "32"))\n'),
        ("    return 16 if element_size >= 2 else 32\n",
         '    return int(__import__("os").environ.get("SWEMERA_ATTN_DECODE_TILE", "16")) if element_size >= 2 else 32\n'),
        ("        16 if num_queries_per_kv <= 16 else triton.next_power_of_2(num_queries_per_kv)\n"
         "    )\n"
         "    BLOCK_Q = BLOCK_M // num_queries_per_kv\n",
         "        16 if num_queries_per_kv <= 16 else triton.next_power_of_2(num_queries_per_kv)\n"
         "    )\n"
         '    if max_seqlen_q > 1 and "SWEMERA_ATTN_PREFILL_BLOCK_M" in __import__("os").environ:\n'
         '        BLOCK_M = int(__import__("os").environ["SWEMERA_ATTN_PREFILL_BLOCK_M"])\n'
         "    BLOCK_Q = BLOCK_M // num_queries_per_kv\n"),
        ("    launch_num_warps: int | None = None\n",
         '    launch_num_warps: int | None = (int(__import__("os").environ["SWEMERA_ATTN_WARPS"])\n'
         '                                    if "SWEMERA_ATTN_WARPS" in __import__("os").environ else None)\n'),
    ],
}

for path, edits in PATCHES.items():
    src = path.read_text()
    for old, new in edits:
        count = src.count(old)
        if count != 1:
            sys.exit(f"{path}: expected 1 match, found {count}: {old!r}")
        src = src.replace(old, new)
    path.write_text(src)
    print(f"patched {path} ({len(edits)} edits)")
