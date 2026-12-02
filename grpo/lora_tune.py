"""Tune vLLM 0.31's Punica LoRA kernels (lora_shrink / lora_expand) for this GPU at the Qwen3.8-27B MLP shapes per TP rank
and write VLLM_TUNED_CONFIG_FOLDER files (<gpu>_SHRINK.json, <gpu>_EXPAND_TRUE.json).

vLLM's defaults are tuned for Hopper/Ampere; on a 2080 Ti (sm_75) the untuned LoRA path adds ~16 ms to every decode step
of the 64-layer model (24 -> 40 ms at 1 stream, TP8, rank 16). Each candidate config is timed inside a CUDA graph (as
vLLM decode runs) and checked against a torch reference. One (op, module, m) item per subprocess (every compiled
Triton variant stays loaded and memory is short); items are spread over the visible GPUs.

    # inside the vllm image (python3 entrypoint), all GPUs of the replica visible:
    python3 grpo/lora_tune.py --out $W/grpo/lora-tuned/tp8-r16 --rank 16 --tp 8 [--m 1 4 16]
The lookup in vLLM is config[max_loras+1][num_slices][m][k][n] with nearest-key fallback at every level (m = tokens in
the step), so m in {1, 4, 16} cover decode batches up to 16 and the files also carry vLLM's default configs for large m
(prefill) to keep prefill unchanged. --max-loras must match the server's (1; vLLM passes max_loras + 1 = 2).
The file name is the device name: tune on the GPU type that will serve. Rank, and TP (the per-rank intermediate size)
are part of the key: tune per (rank, TP), serve with VLLM_TUNED_CONFIG_FOLDER=<that dir> (LORA_TUNED_DIR in
remote/vllm.sh).
"""

import argparse
import itertools
import json
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--tp", type=int, default=8, help="tensor-parallel size of the replica (sets the per-rank intermediate)")
ap.add_argument("--max-loras", type=int, default=1)
ap.add_argument("--m", type=int, nargs="+", default=[1, 4, 16])
ap.add_argument("--hidden", type=int, default=5120)
ap.add_argument("--inter-full", type=int, default=17408)
ap.add_argument("--gpus", type=int, default=0, help="parallel workers (default: all visible GPUs)")
ap.add_argument("--item", default=None, help="internal: tune one op:name:m in this process, print JSON")
a = ap.parse_args()
R, H, I = a.rank, a.hidden, a.inter_full // a.tp

if a.item:  # worker process: needs torch + vllm
    import torch
    import vllm.lora.ops.triton_ops.lora_expand_op as EXP
    import vllm.lora.ops.triton_ops.lora_shrink_op as SHR
    from vllm.lora.ops.triton_ops import lora_expand, lora_shrink
    from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta
    from vllm.lora.ops.triton_ops.utils import get_lora_op_configs

    dev = "cuda"
    torch.manual_seed(0)
    CUR = {}
    _orig = getattr(get_lora_op_configs, "__wrapped__", get_lora_op_configs)

    def fake_cfg(op_type, **kw):
        return CUR[op_type] if op_type in CUR else _orig(op_type, **kw)

    SHR.get_lora_op_configs = fake_cfg
    EXP.get_lora_op_configs = fake_cfg

    def gtime(fn, reps=40, rounds=5):
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        st = torch.cuda.Stream()
        with torch.cuda.stream(st), torch.cuda.graph(g):
            for _ in range(reps):
                fn()
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(rounds):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        t = s.elapsed_time(e) * 1000 / (reps * rounds)
        del g
        torch.cuda.empty_cache()
        return t

    def setup(m, K, slices):
        meta = LoRAKernelMeta.make(a.max_loras, max(m, 16), device=dev)
        meta.prepare_tensors(torch.zeros(m, dtype=torch.int32, device=dev))  # all tokens on slot 0
        margs = meta.meta_args(m, False)
        x = torch.randn(m, K, dtype=torch.half, device=dev)
        A = tuple(torch.randn(a.max_loras, 1, R, K, dtype=torch.half, device=dev) / K**0.5 for _ in slices)
        B = tuple(torch.randn(a.max_loras, 1, n, R, dtype=torch.half, device=dev) * 0.1 for n in slices)
        return margs, x, A, B

    def shrink_space():
        for bn, bk, sk, w, s in itertools.product([16, 32], [64, 128, 256], [4, 8, 16, 32, 64], [1, 2, 4], [1, 2]):
            if bn > max(R, 16):
                continue
            yield {"block_m": 16, "block_n": bn, "block_k": bk, "split_k": sk, "num_warps": w, "num_ctas": 1,
                   "group_size_m": 8, "num_stages": s, "max_nreg": None}

    def expand_space():
        for bn, bk, w, s in itertools.product([32, 64, 128, 256], [16, 32], [1, 2, 4, 8], [1, 2]):
            if bk > max(R, 16):
                continue
            yield {"block_m": 16, "block_n": bn, "block_k": bk, "num_warps": w, "num_ctas": 1, "num_stages": s,
                   "max_nreg": None}

    def tune(op, m, K, slices):
        margs, x, A, B = setup(m, K, slices)
        buf = torch.zeros(len(slices), m, R, dtype=torch.float32, device=dev)
        y = torch.zeros(m, sum(slices), dtype=torch.half, device=dev)
        if op == "shrink":
            ref = torch.stack([x.float() @ A[i][0, 0].float().t() for i in range(len(slices))])
            run = lambda: lora_shrink(x, A, buf, *margs, 1.0)  # noqa: E731
            check = lambda: (buf - ref).abs().max().item() / ref.abs().max().item()  # noqa: E731
            space = shrink_space
        else:
            buf.copy_(torch.randn_like(buf))
            ref = torch.cat([buf[i] @ B[i][0, 0].float().t() for i in range(len(slices))], dim=1)

            def run():
                y.zero_()
                lora_expand(buf, B, y, *margs, offset_start=0, add_inputs=True)

            check = lambda: (y.float() - ref).abs().max().item() / ref.abs().max().item()  # noqa: E731
            space = expand_space
        CUR.pop(op, None)
        run()
        torch.cuda.synchronize()
        assert check() < 2e-2, f"default config disagrees with the torch reference: {check()}"
        t_def = gtime(run)
        best = (t_def, None)
        for cfg in space():
            CUR[op] = cfg
            try:
                run()
                torch.cuda.synchronize()
                if check() > 2e-2:
                    continue
                t = gtime(run)
            except Exception:  # noqa: BLE001 — invalid config for this arch (shared memory etc.)
                continue
            if t < best[0]:
                best = (t, cfg)
        CUR.pop(op, None)
        return t_def, best

    ITEMS = {("gate_up", "shrink"): (H, (I, I)), ("down", "shrink"): (I, (H,)),
             ("gate_up", "expand"): (R, (I, I)), ("down", "expand"): (R, (H,))}
    op, name, m = a.item.split(":")
    K, slices = ITEMS[(name, op)]
    t_def, (t_best, cfg) = tune(op, int(m), K, slices)
    print(json.dumps({"t_def": t_def, "t_best": t_best, "cfg": cfg, "gpu": torch.cuda.get_device_name()}))
    sys.exit(0)

# --- driver: no torch needed except for the final file names / default configs (done in a worker call) ---
ITEM_KEYS = [(name, op) for op in ("shrink", "expand") for name in ("gate_up", "down")]
cache_f = a.out / "_results.json"
a.out.mkdir(parents=True, exist_ok=True)
cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
import torch  # noqa: E402  (driver also needs the GPU count and name)

n_gpu = a.gpus or torch.cuda.device_count()
todo = [f"{op}:{name}:{m}" for m in a.m for name, op in ITEM_KEYS if f"{op}:{name}:{m}" not in cache]


free_gpus: "queue.Queue[int]" = queue.Queue()
for g in range(n_gpu):
    free_gpus.put(g)


def run_item(key):
    g = free_gpus.get()  # an idle GPU: timings are only valid when nothing else runs on the device
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        argv = [sys.executable, "-u", __file__, "--out", str(a.out), "--rank", str(R), "--tp", str(a.tp), "--max-loras",
                str(a.max_loras), "--hidden", str(H), "--inter-full", str(a.inter_full), "--item", key]
        p = subprocess.run(argv, capture_output=True, text=True, env=env)
    finally:
        free_gpus.put(g)
    if p.returncode:
        print(key, "FAILED", p.stderr[-1500:], flush=True)
        return key, None
    r = json.loads(p.stdout.strip().splitlines()[-1])
    print(f"{key}: default {r['t_def']:.1f}us -> best {r['t_best']:.1f}us {r['cfg']}", flush=True)
    return key, r


with ThreadPoolExecutor(max_workers=n_gpu) as ex:
    for key, r in ex.map(run_item, todo):
        if r:
            cache[key] = r
cache_f.write_text(json.dumps(cache, indent=1))

import vllm.lora.ops.triton_ops.utils as U  # noqa: E402

_orig = getattr(U.get_lora_op_configs, "__wrapped__", U.get_lora_op_configs)
ITEMS = {("gate_up", "shrink"): (H, (I, I)), ("down", "shrink"): (I, (H,)),
         ("gate_up", "expand"): (R, (I, I)), ("down", "expand"): (R, (H,))}
res = {"shrink": {}, "expand": {}}
summary = []
for m in a.m:
    for (name, op), (K, slices) in ITEMS.items():
        key = f"{op}:{name}:{m}"
        if key not in cache:
            print("missing", key)
            continue
        c = cache[key]
        n_key = R if op == "shrink" else max(slices)
        res[op].setdefault(len(slices), {})[m] = (K, n_key, c["cfg"])
        summary.append((m, name, op, c["t_def"], c["t_best"]))
ml = str(a.max_loras + 1)  # vLLM passes lora_ids.size(0) = max_loras + 1
gpu = next(iter(cache.values()))["gpu"].replace(" ", "_").replace("-", "_")
for op, fname in (("shrink", f"{gpu}_SHRINK.json"), ("expand", f"{gpu}_EXPAND_TRUE.json")):
    data = {ml: {}}
    for ns, per_m in res[op].items():
        d = data[ml].setdefault(str(ns), {})
        for m, (k, n, cfg) in per_m.items():
            if cfg is None:  # the default was best: store vLLM's default explicitly
                cfg = _orig(op, max_loras=a.max_loras + 1, batch=m, hidden_size=n if op == "expand" else k,
                            rank=n if op == "shrink" else k, num_slices=ns, add_inputs=True if op == "expand" else None)
            d.setdefault(str(m), {}).setdefault(str(k), {})[str(n)] = cfg
        # keys are (m, k, n) per op: gate_up and down differ in k/n, so they sit next to each other under each m.
        k0, n0, _ = next(iter(per_m.values()))
        for m in (64, 256, 1024, 4096, 8192):  # prefill: keep vLLM's defaults
            for (kk, nn, _) in {v[:2]: v for v in per_m.values()}.values():
                cfg = _orig(op, max_loras=a.max_loras + 1, batch=m, hidden_size=nn if op == "expand" else kk,
                            rank=nn if op == "shrink" else kk, num_slices=ns, add_inputs=True if op == "expand" else None)
                d.setdefault(str(m), {}).setdefault(str(kk), {})[str(nn)] = cfg
    (a.out / fname).write_text(json.dumps(data, indent=1))
    print("wrote", a.out / fname)
for m in a.m:
    d = sum(t for mm, _, _, t, _ in summary if mm == m)
    b = sum(t for mm, _, _, _, t in summary if mm == m)
    print(f"m={m}: LoRA per layer {d:.0f}us -> {b:.0f}us; x64 layers {d * 64 / 1000:.1f} -> {b * 64 / 1000:.1f} ms/step")
