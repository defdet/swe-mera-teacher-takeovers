"""Gate 1, CPU parity (fp32, no GPU): real layers 0-2 (Gated DeltaNet) and 3 (gated attention) with the real FP8
weights, vs transformers' modeling_qwen3_5 on the independently dequantized weights.
  1. forward of every layer: Layer.forward vs the HF decoder layer
  2. LoRA gradients (MLP gate/up/down of all 4 layers) and the input gradient: Worker.backward (checkpointing in
     blocks of k, GDN in segments) vs autograd through the HF reference
  3. segmented vs unsegmented GDN (gdn_seg 64/128/1<<30), ckpt_every 1/2/4, qblock: forward and gradients equal
  python3 grpo/tests/test_parity_cpu.py [T]      (Q38_DTYPE=float32, no GPU: grpo/run.sh cpu none ...)"""
import os
import sys

import torch
import torch.nn as nn

assert os.environ.get("Q38_DTYPE") == "float32", "set Q38_DTYPE=float32"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import q38model as M
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding
from safetensors import safe_open
import inspect
import transformers.models.qwen3_5.modeling_qwen3_5 as hfm
# the image has fla installed, so transformers would route the recurrence to fla's Triton kernel (no CPU path):
# force HF's own torch implementation, the reference
hfm.torch_chunk_gated_delta_rule = inspect.unwrap(hfm.torch_chunk_gated_delta_rule)

torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get("NT", "16")))
T = int(sys.argv[1]) if len(sys.argv) > 1 else 400
LAYERS = [0, 1, 2, 3]
d = M.resolve_model_dir()
hw = M.HostWeights(d, layers=LAYERS, pin=False, head=False)
cfg = Qwen3_5TextConfig(**hw.cfg)
cfg._attn_implementation = "eager"


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


class LoraLinear(nn.Module):
    def __init__(self, base, A, B, s):
        super().__init__()
        self.base, self.A, self.B, self.s = base, A, B, s

    def forward(self, x):
        return self.base(x) + ((x @ self.A.t()) @ self.B.t()) * self.s


def hf_dequant(w8, s):
    """Independent of q38model: torch's e4m3 cast times the block scale expanded to elements."""
    return w8.to(torch.float32) * s.float().repeat_interleave(128, 0).repeat_interleave(128, 1)


master = M.init_lora(hw, 8, M.MLP_MODULES, seed=1)
gen = torch.Generator().manual_seed(2)
for i in master:
    for n in master[i]:
        master[i][n][1].copy_(torch.randn(master[i][n][1].shape, generator=gen) * 0.02)
scale = 2.0
hf_layers, hf_lora = {}, {}
for i in LAYERS:
    f = safe_open(os.path.join(d, f"layers-{i}.safetensors"), framework="pt", device="cpu")
    p = f"{M.PFX}layers.{i}."
    sd = {}
    for k in f.keys():
        n = k[len(p):]
        if n.endswith("weight_scale_inv"):
            continue
        x = f.get_tensor(k)
        sd[n] = hf_dequant(x, f.get_tensor(k + "_scale_inv")) if x.dtype == torch.float8_e4m3fn else x.float()
    layer = Qwen3_5DecoderLayer(cfg, i).float()
    layer.load_state_dict(sd, strict=True)
    for q_ in layer.parameters():
        q_.requires_grad_(False)
    hf_lora[i] = {}
    for n in M.MLP_MODULES:
        A = master[i][n][0].clone().requires_grad_()
        B = master[i][n][1].clone().requires_grad_()
        hf_lora[i][n] = (A, B)
        setattr(layer.mlp, n, LoraLinear(getattr(layer.mlp, n), A, B, scale))
    hf_layers[i] = layer
print("HF reference layers loaded", flush=True)

# ---- input: real embeddings of real text
from tokenizers import Tokenizer
tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
text = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "q38model.py")).read()
ids = tok.encode(text).ids[:T]
T = len(ids)
fo = safe_open(os.path.join(d, "outside.safetensors"), framework="pt", device="cpu")
emb = fo.get_tensor(f"{M.PFX}embed_tokens.weight").float()
hw.embed = emb
h0 = emb[torch.tensor(ids)]
G = torch.randn(T, h0.shape[1]) * 0.1

rot = Qwen3_5TextRotaryEmbedding(cfg)
pos = torch.arange(T)[None, None, :].expand(3, 1, T)
cos, sin = rot(h0[None], pos)
mask = torch.full((T, T), float("-inf")).triu(1)[None, None]


def hf_forward(h):
    outs = []
    for i in LAYERS:
        h = hf_layers[i](h, position_embeddings=(cos, sin),
                         attention_mask=mask if cfg.layer_types[i] == "full_attention" else None)
        outs.append(h)
    return outs


hin = h0[None].clone().requires_grad_()
outs = hf_forward(hin)
(outs[-1][0] * G).sum().backward()
ref_gin = hin.grad[0].clone()
ref_g = {(i, n): (hf_lora[i][n][0].grad.clone(), hf_lora[i][n][1].grad.clone()) for i in LAYERS for n in M.MLP_MODULES}
print(f"T={T} HF reference done; max |h| per layer {[round(o.abs().max().item(), 1) for o in outs]}", flush=True)


def run_mine(gdn_seg, ckpt_every, qblock):
    cfgm = M.Cfg(gdn_seg=gdn_seg, qblock=qblock, attn_chunk=128, mlp_chunk=96)
    w = M.Worker(hw, "cpu", master, scale, cfg=cfgm, ckpt_every=ckpt_every)
    h, saved, rope_ = w.forward(ids, keep=True)
    assert w.backward(saved, rope_, G.clone())
    g = {(i, n): (w.lora[i][n][0].grad.clone(), w.lora[i][n][1].grad.clone()) for i in LAYERS for n in M.MLP_MODULES}
    return h, g


fail = []
base = None
for gdn_seg, ce, qb in [(1 << 30, 1, 1 << 30), (128, 1, 1 << 30), (64, 2, 192), (192, 4, 1 << 30)]:
    h, g = run_mine(gdn_seg, ce, qb)
    e_h = rel(h, outs[-1][0])
    per_layer = {i: max(max(rel(g[(i, n)][0], ref_g[(i, n)][0]), rel(g[(i, n)][1], ref_g[(i, n)][1]))
                        for n in M.MLP_MODULES) for i in LAYERS}
    e_g = max(per_layer.values())
    print(f"gdn_seg={gdn_seg} ckpt_every={ce} qblock={qb}: out rel {e_h:.2e} | LoRA grad rel max {e_g:.2e} "
          f"per layer { {i: f'{v:.1e}' for i, v in per_layer.items()} }", flush=True)
    if e_h > 1e-4 or e_g > 2e-3:
        fail.append((gdn_seg, ce, qb))
    if base is None:
        base = (h, g)
    else:
        e_s = rel(h, base[0])
        e_sg = max(max(rel(g[k][0], base[1][k][0]), rel(g[k][1], base[1][k][1])) for k in g)
        print(f"   vs unsegmented mine: out rel {e_s:.2e} grad rel max {e_sg:.2e}", flush=True)
        if e_s > 1e-5 or e_sg > 1e-4:
            fail.append(("seg-vs-unseg", gdn_seg, ce, qb))

# per-layer forward (Layer.forward vs the HF decoder layer), then the input gradient through the layer backwards
w = M.Worker(hw, "cpu", master, scale, cfg=M.Cfg(gdn_seg=96, attn_chunk=128, mlp_chunk=96), ckpt_every=1)
rope_ = M.rope_tables(T, "cpu")
h = h0.clone()
ins = []
w.bnd = {}
for n, i in enumerate(LAYERS):
    ins.append(h)
    h_new = torch.empty_like(h)
    w._layer(i, w._fetch(i)).forward(h, h_new, rope_, w.bnd)
    h = h_new
    e = rel(h, outs[n][0])
    print(f"layer {i} ({cfg.layer_types[i]}): forward rel err vs HF {e:.2e}", flush=True)
    if e > 1e-4:
        fail.append(("layer-fwd", i))
gc = G.clone()
for i, hin_ in zip(reversed(LAYERS), reversed(ins)):
    w._layer(i, w._fetch(i)).backward(hin_, gc, rope_, w.bnd)     # in place on the gradient stream
e_gin = rel(gc, ref_gin)
print(f"input gradient rel err vs HF: {e_gin:.2e}")
if e_gin > 2e-3:
    fail.append(("g_in", e_gin))
print("PARITY FAILED:" if fail else "PARITY OK", fail)
sys.exit(1 if fail else 0)
