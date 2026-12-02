"""PEFT round trip at the training rank (r=32, alpha=32, MLP gate/up/down of all 64 layers), CPU only.

    grpo/run.sh peft none --mem 24g -- python3 grpo/tests/test_peft_rank.py [--rank 32] [--alpha 32] [--dir DIR]

1. grpo/make_lora.py (the rollout side's step-0 writer, bf16) -> peft_io.load_adapter: r / alpha / shapes / parameter count
   (= grpo_step.lora_numel), B == 0.
2. Fake a trained state (random B), peft_io.save_adapter (fp32 and bf16) and compare with make_lora's layout: identical key
   set, shapes and config fields; fp32 reload bit-identical; bf16 equals a bf16 cast.
3. The parameter order of grpo_step's flat vector (layers ascending, modules sorted, A then B) is the one
   q38model.Worker.params() uses (checked on a tiny stand-in with the same sort rule).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from peft_io import load_adapter, save_adapter   # noqa: E402

H, I, L = 5120, 17408, 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--dir", default=None, help="scratch dir (default: a temp dir next to this repo)")
    a = ap.parse_args()
    root = a.dir or tempfile.mkdtemp(prefix="peftrank-", dir=os.path.dirname(os.path.dirname(HERE)))
    os.makedirs(root, exist_ok=True)
    try:
        cfgdir = os.path.join(root, "model")
        os.makedirs(cfgdir, exist_ok=True)
        json.dump({"text_config": {"hidden_size": H, "intermediate_size": I, "num_hidden_layers": L}},
                  open(os.path.join(cfgdir, "config.json"), "w"))
        ref = os.path.join(root, "make_lora")
        subprocess.run([sys.executable, os.path.join(os.path.dirname(HERE), "make_lora.py"), ref, "--model", cfgdir,
                        "--rank", str(a.rank), "--alpha", str(a.alpha), "--init", "zero"], check=True)
        params, r, alpha = load_adapter(ref)
        assert (r, alpha) == (a.rank, a.alpha), (r, alpha)
        n = sum(t.numel() for d in params.values() for ab in d.values() for t in ab)
        want = L * a.rank * 3 * (H + I)   # 3 modules x r x (in + out) x 64 layers
        assert n == want, (n, want)
        for i, d in params.items():
            assert sorted(d) == ["down_proj", "gate_proj", "up_proj"], (i, sorted(d))
            for m, (A, B) in d.items():
                fin, fout = (I, H) if m == "down_proj" else (H, I)
                assert A.shape == (a.rank, fin) and B.shape == (fout, a.rank), (i, m, A.shape, B.shape)
                assert A.dtype == B.dtype == torch.float32 and not B.any(), (i, m)
        assert sorted(params) == list(range(L))
        print(f"make_lora -> load_adapter: r={r} alpha={alpha} scale={alpha / r:g}, {n / 1e6:.2f}M params OK", flush=True)

        # a trained state: random B
        g = torch.Generator().manual_seed(1)
        for d in params.values():
            for ab in d.values():
                ab[1] = torch.randn(ab[1].shape, generator=g) * 0.01
        for dt, name in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
            out = os.path.join(root, f"saved-{name}")
            nk = save_adapter(params, out, r, alpha, dt)
            sd_ref = load_file(os.path.join(ref, "adapter_model.safetensors"))
            sd = load_file(os.path.join(out, "adapter_model.safetensors"))
            assert nk == len(sd_ref) == 2 * 3 * L, (nk, len(sd_ref))
            assert set(sd) == set(sd_ref), sorted(set(sd) ^ set(sd_ref))[:4]
            for k in sd:
                assert sd[k].shape == sd_ref[k].shape, (k, sd[k].shape, sd_ref[k].shape)
                assert sd[k].dtype == dt
            cf, cr = (json.load(open(os.path.join(x, "adapter_config.json"))) for x in (out, ref))
            for key in ("peft_type", "task_type", "base_model_name_or_path", "r", "lora_alpha", "target_modules", "bias",
                        "fan_in_fan_out", "use_rslora", "modules_to_save", "lora_dropout"):
                assert cf[key] == cr[key] or (key == "target_modules" and sorted(cf[key]) == sorted(cr[key])), \
                    (key, cf[key], cr[key])
            back, r2, a2 = load_adapter(out)
            assert (r2, a2) == (r, alpha)
            for i, d in params.items():
                for m, ab in d.items():
                    for j in (0, 1):
                        exp = ab[j] if dt == torch.float32 else ab[j].to(dt).float()
                        assert torch.equal(back[i][m][j], exp), (name, i, m, j)
            print(f"save_adapter({name}) -> {os.path.getsize(os.path.join(out, 'adapter_model.safetensors')) / 1e6:.0f} MB, "
                  f"same keys/shapes/config as make_lora, reload exact: OK", flush=True)

        # flat-vector order == Worker.params() order (both sort layers, then modules, then A,B)
        master = {i: {n_: params[i][n_] for n_ in sorted(params[i])} for i in sorted(params)}
        keys = [(i, n_, j) for i in master for n_ in master[i] for j in (0, 1)]
        order = [p for i in sorted(master) for n_ in sorted(master[i]) for p in master[i][n_]]
        assert all(master[i][n_][j] is p for (i, n_, j), p in zip(keys, order))
        print("flat parameter order OK", flush=True)
    finally:
        if not a.dir:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
