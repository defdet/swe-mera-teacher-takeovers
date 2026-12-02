"""Independent HF decoder vs packed-export Worker, one real calibration slice.

Requires exactly two explicitly allocated GPUs on the local host. The independent
reference restores the calibrated ModelOpt HF architecture/activation quantizers,
substitutes packed export's independently decoded effective weights, and disables
only the terminal weight quantizers. Reports common-input layer errors and drift
on independent complete trajectories. Never exports calibration IDs or weights.
"""
import argparse
import gc
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'grpo'))
import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
import modelopt.torch.opt as mto
from modelopt.torch.quantization.qtensor.nvfp4_tensor import NVFP4QTensor
import q38model as M
from quantization.backend import force_reference_backend
from quantization.checkpoint import checkpoint_assignment
from quantization.prepare import sha


def diff(a, b):
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    d = (a-b).abs()
    return dict(mean_abs=d.mean().item(), max_abs=d.max().item(),
                ref_rms=b.square().mean().sqrt().item(),
                relative_rms=(d.square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12)).item())


def main():
    p = argparse.ArgumentParser()
    for key in ('production', 'prepared', 'calibration', 'out'):
        p.add_argument('--'+key, required=True, type=Path)
    p.add_argument('--tokens', type=int, default=64)
    p.add_argument('--gradient-layer', type=int, action='append', required=True)
    p.add_argument('--diagnose-layer', type=int, action='append', default=None,
                   help='compare selected sublayers using Worker input; may be repeated')
    a = p.parse_args()
    if (any(i < 0 or i >= 64 for i in a.gradient_layer) or not 64 <= a.tokens <= 256 or a.out.exists() or
            (a.diagnose_layer is not None and any(not 0 <= i < 64 for i in a.diagnose_layer))):
        raise ValueError('Require a new output and 64..256 tokens')
    if torch.cuda.device_count() != 2:
        raise ValueError('Expose exactly the two assigned GPUs')
    os.environ['Q38_EXPERIMENTAL_MIXED'] = '1'
    export_dir = a.production/'hf-export'
    manifest = json.loads((a.production/'export-manifest.json').read_text())
    if sha(a.prepared/'preparation-manifest.json') != manifest['inputs']['preparation_manifest_sha256']:
        raise ValueError('prepared source mismatch')
    if sha(a.calibration/'manifest.json') != manifest['inputs']['calibration_manifest_sha256']:
        raise ValueError('calibration manifest mismatch')
    cal = json.loads((a.calibration/'manifest.json').read_text())
    if sha(a.calibration/'windows.jsonl') != cal['windows_sha256']:
        raise ValueError('calibration windows mismatch')
    with (a.calibration/'windows.jsonl').open() as f:
        window = json.loads(next(f))
    ids = torch.tensor(window['input_ids'][:a.tokens], dtype=torch.long)
    if window.get('split') != 'train' or len(ids) != a.tokens:
        raise ValueError('expected training window')
    terminal = a.production/'terminal-checkpoint'
    tm = json.loads((terminal/'manifest.json').read_text())
    if sha(terminal/'modelopt-state.pt') != tm['modelopt_state_sha256']:
        raise ValueError('terminal architecture hash mismatch')
    groups = {r['name']: r for r in tm['groups']}
    config = AutoConfig.from_pretrained(a.prepared, local_files_only=True)
    config.text_config._attn_implementation = 'eager'
    force_reference_backend()
    with init_empty_weights():
        model = Qwen3_5ForConditionalGeneration(config)
    mto.restore_from_modelopt_state(model, torch.load(terminal/'modelopt-state.pt', map_location='cpu', weights_only=False))
    rotary = Qwen3_5TextRotaryEmbedding(config.text_config, device=torch.device('cuda:1'))
    pos = torch.arange(a.tokens, device='cuda:1')[None, :]
    pos_emb = rotary(torch.empty(1, a.tokens, config.text_config.hidden_size, device='cuda:1', dtype=torch.float16),
                     pos[None].expand(3, -1, -1))
    mask = torch.full((a.tokens, a.tokens), torch.finfo(torch.float16).min, device='cuda:1', dtype=torch.float16).triu(1)[None, None]
    hw = M.HostWeights(export_dir, pin=False)
    wk = M.Worker(hw, 'cuda:0', {}, 1.0, cfg=M.Cfg(), ckpt_every=1)
    export_config = json.loads((export_dir/'config.json').read_text())
    quant = export_config['quantization_config']['quantized_layers']
    index = json.loads((export_dir/'model.safetensors.index.json').read_text())['weight_map']
    ref = hw.embed[ids].clone()
    current = ref.clone()
    rope = M.rope_tables(a.tokens, torch.device('cuda:0'))
    results = []
    diagnostics = {}
    gradient_results = []
    with ExitStack() as stack, torch.no_grad():
        files = {name: stack.enter_context(safe_open(export_dir/name, framework='pt', device='cpu'))
                 for name in sorted(set(index.values()))}
        def read(key):
            return files[index[key]].get_tensor(key).to('cuda:1')
        for i, layer in enumerate(model.model.language_model.layers):
            if i not in a.gradient_layer:
                fetched = wk._fetch(i)
                wl = wk._layer(i, fetched)
                dest = torch.empty_like(current)
                wl.forward(current, dest, rope)
                wk._sync()
                current = dest
                del wl, fetched
                continue
            row = groups[f'decoder-{i:04d}']
            if sha(terminal/row['file']) != row['sha256']:
                raise ValueError('terminal group hash mismatch')
            state = torch.load(terminal/row['file'], map_location='cpu', weights_only=False)
            with checkpoint_assignment(layer):
                layer.load_state_dict(state, strict=True, assign=True)
            del state
            layer = layer.to('cuda:1').eval()
            prefix = f'model.language_model.layers.{i}.'
            for name, entry in quant.items():
                if not name.startswith(prefix):
                    continue
                module = layer.get_submodule(name[len(prefix):])
                packed, scale = read(name+'.weight'), read(name+'.weight_scale')
                fmt = entry['quant_algo'].upper()
                if fmt == 'NVFP4':
                    global_scale = read(name+'.weight_scale_2')
                    weight = NVFP4QTensor(torch.Size([packed.shape[0], packed.shape[1]*2]), torch.float16, packed).dequantize(
                        dtype=torch.float16, scale=scale, double_scale=global_scale, block_sizes={-1:16})
                elif fmt == 'FP8':
                    weight = (packed.float() * scale.float()).to(torch.float16)
                else:
                    raise ValueError('unexpected quant format')
                module.weight = torch.nn.Parameter(weight, requires_grad=False)
                module.weight_quantizer.disable()
            fetched = wk._fetch(i)
            wl = wk._layer(i, fetched)
            dest = torch.empty_like(current)
            wl.forward(current, dest, rope)
            wk._sync()
            if i in a.gradient_layer:
                baseline_dest = dest.clone()
                # The layer input is the actual worker trajectory for the training window.
                # Compare manual replay to a separately constructed HF autograd graph.
                torch.manual_seed(9102)
                master = {}
                ref_params = {}
                handles = []
                for name in ('gate_proj', 'up_proj', 'down_proj'):
                    module = getattr(layer.mlp, name)
                    out_size, in_size = module.weight.shape
                    A = torch.randn(32, in_size, dtype=torch.float32) * .01
                    B = torch.randn(out_size, 32, dtype=torch.float32) * .01
                    master[name] = (A.to('cuda:0').requires_grad_(), B.to('cuda:0').requires_grad_())
                    ar, br = A.to('cuda:1').requires_grad_(), B.to('cuda:1').requires_grad_()
                    ref_params[name] = (ar, br)
                    def add_lora(mod, args, output, aa=ar, bb=br):
                        x = args[0]
                        return output + (x @ aa.to(x.dtype).t()) @ bb.to(x.dtype).t()
                    handles.append(module.register_forward_hook(add_lora))
                wk.lora[i] = master
                wl = wk._layer(i, fetched)
                wl.forward(current, dest, rope)
                wk._sync()
                incoming = torch.where(current >= 0, 1/64, -1/64).to(M.R)
                gradient = incoming.clone()
                with torch.enable_grad():
                    wl.backward(current, gradient, rope, {})
                wk._sync()
                with torch.enable_grad():
                    x = current.to('cuda:1').detach().requires_grad_()
                    y = layer(x[None], pos_emb,
                              attention_mask=mask if hw.types[i] == 'full_attention' else None,
                              position_ids=pos)[0]
                    y.backward(incoming.to('cuda:1'))
                result = {'tokens': a.tokens, 'layer': i, 'type': hw.types[i],
                          'input': 'actual worker trajectory of first frozen training window',
                          'cotangent': 'sign of layer input / 64',
                          'forward': diff(dest, y), 'input_gradient': diff(gradient, x.grad),
                          'adapter_gradients': {n: {k: diff(master[n][j].grad, ref_params[n][j].grad)
                                             for j, k in enumerate(('A', 'B'))} for n in master}}
                for h in handles: h.remove()
                gradient_results.append(result)
                print(json.dumps(result), flush=True)
                if len(gradient_results) == len(set(a.gradient_layer)):
                    a.out.write_text(json.dumps({'layers': gradient_results}, indent=2)+'\n')
                    wk.close()
                    return
                current = baseline_dest
                del wk.lora[i]
                del wl, fetched, layer, x, y, master, ref_params, handles
                model.model.language_model.layers[i] = torch.nn.Identity()
                gc.collect()
                torch.cuda.empty_cache()
                continue
        raise RuntimeError('Requested gradient layers were not reached')


if __name__ == '__main__':
    main()
