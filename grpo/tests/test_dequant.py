"""FP8 dequant: the bit decode of the Triton kernel (replicated here in torch) vs torch's own e4m3 cast for all 256
bit patterns (CPU), and, with a GPU, the Triton kernel vs dequant_ref bit for bit (fp16 output), including real
layer tensors.   python3 grpo/tests/test_dequant.py [real]"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import q38model as M


def decode_like_kernel(b):
    """The integer bit manipulation of _dequant_fp8_kernel, in torch (fp32 result)."""
    b = b.to(torch.int32)
    sign = (b >> 7) & 1
    e = (b >> 3) & 15
    mn = b & 7
    bits = (sign << 31) | ((e + 120) << 23) | (mn << 20)
    vn = bits.view(torch.float32)
    vs = mn.to(torch.float32) * 0.001953125 * (1.0 - 2.0 * sign.to(torch.float32))
    return torch.where(e == 0, vs, vn)


b = torch.arange(256, dtype=torch.uint8)
ref = b.view(torch.float8_e4m3fn).to(torch.float32)
mine = decode_like_kernel(b)
nan = torch.isnan(ref)
assert nan.sum() == 2 and nan[0x7F] and nan[0xFF], "e4m3fn has exactly two NaN codes"
ok = (mine[~nan] == ref[~nan]).all().item()
print(f"CPU: bit decode == torch cast for the 254 finite codes: {ok}; max |v| = {ref[~nan].abs().max().item()}")
assert ok

if torch.cuda.is_available():
    dev = "cuda:0"
    g = torch.Generator().manual_seed(0)
    O, I = 384, 512
    q = torch.randint(0, 256, (O, I), dtype=torch.uint8, generator=g)
    q[(q == 0x7F) | (q == 0xFF)] = 0x38
    q[0, :256] = torch.arange(256, dtype=torch.uint8)
    q[0, 0x7F] = q[0, 0xFF] = 0x38
    # scales over many orders of magnitude, including fp16-subnormal results
    s = torch.exp(torch.empty(O // 128, I // 128).uniform_(-14, 3, generator=g))
    s = s.to(torch.bfloat16).float()
    tests = [("random", q, s)]
    if len(sys.argv) > 1 and sys.argv[1] == "real":
        from safetensors import safe_open
        d = M.resolve_model_dir()
        f = safe_open(os.path.join(d, "layers-5.safetensors"), framework="pt", device="cpu")
        for name in ("mlp.down_proj", "linear_attn.in_proj_qkv", "mlp.gate_proj"):
            k = f"{M.PFX}layers.5.{name}.weight"
            if k in f.keys():
                tests.append((name, f.get_tensor(k).view(torch.uint8), f.get_tensor(k + "_scale_inv").float()))
    for name, q, s in tests:
        got = M.dequant(q.to(dev), s.to(dev)).cpu()
        want = M.dequant_ref(q, s, torch.float16)
        okk = torch.equal(got.view(torch.int16), want.view(torch.int16))
        bad = (got.view(torch.int16) != want.view(torch.int16)).sum().item()
        print(f"GPU {name} {tuple(q.shape)}: kernel == torch cast bitwise: {okk} ({bad} differing of {q.numel()})")
        assert okk
print("test_dequant OK")
