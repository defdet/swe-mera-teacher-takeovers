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
    p.add_argument('--reference-tensors', type=Path, required=True)
    p.add_argument('--tokens', type=int, default=64)
    p.add_argument('--diagnose-layer', type=int, action='append', default=None,
                   help='compare selected sublayers using Worker input; may be repeated')
    a = p.parse_args()
    if (a.reference_tensors.exists() or not 64 <= a.tokens <= 256 or a.out.exists() or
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
    reference_layers = []
    diagnostics = {}
    with ExitStack() as stack, torch.no_grad():
        files = {name: stack.enter_context(safe_open(export_dir/name, framework='pt', device='cpu'))
                 for name in sorted(set(index.values()))}
        def read(key):
            return files[index[key]].get_tensor(key).to('cuda:1')
        for i, layer in enumerate(model.model.language_model.layers):
            if a.diagnose_layer is not None and i not in a.diagnose_layer:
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
            if a.diagnose_layer is not None:
                x0 = current.to('cuda:0')
                norm_w = M.rms(x0, wl.t['input_layernorm.weight'], out=M.H)
                norm_hf = layer.input_layernorm(current.to('cuda:1')[None])[0]
                details = {'input_norm': diff(norm_w, norm_hf)}
                if hw.types[i] == 'linear_attention':
                    mid_w, _, _ = wl._seg(x0, torch.zeros(3, wl.C, device='cuda:0', dtype=M.H), None)
                    mix_hf = layer.linear_attn(hidden_states=norm_w.to('cuda:1')[None],
                                               cache_params=None, attention_mask=None)[0]
                    mid_hf_common = (x0.to('cuda:1') + mix_hf)
                    details['mixer_common_norm'] = diff(mid_w, mid_hf_common)
                    for n in ('in_proj_qkv', 'in_proj_z', 'out_proj'):
                        if n == 'out_proj':
                            continue  # its input occurs inside the mixer
                        details[n] = diff(wl.lin[n](norm_w), getattr(layer.linear_attn, n)(norm_w.to('cuda:1')))
                else:
                    k, v = wl._kv_all(current, rope)
                    mix_w = wl._qattn_h(x0, k, v, rope[0], rope[1], 0)
                    mix_hf = layer.self_attn(hidden_states=norm_w.to('cuda:1')[None],
                                  position_embeddings=pos_emb, attention_mask=mask, position_ids=pos)[0][0]
                    details['mixer_common_norm'] = diff(mix_w, mix_hf)
                    for n in ('q_proj', 'k_proj', 'v_proj'):
                        details[n] = diff(wl.lin[n](norm_w), getattr(layer.self_attn, n)(norm_w.to('cuda:1')))
                    mid_w = x0 + mix_w
                post_w = M.rms(mid_w, wl.t['post_attention_layernorm.weight'], out=M.H)
                post_hf = layer.post_attention_layernorm(mid_w.to('cuda:1')[None])[0]
                details['post_norm'] = diff(post_w, post_hf)
                details['mlp_common_norm'] = diff(wl.mlp_branch(mid_w), layer.mlp(post_w.to('cuda:1')[None])[0])
                for n in ('gate_proj', 'up_proj', 'down_proj'):
                    if n != 'down_proj':
                        details[n] = diff(wl.lin[n](post_w), getattr(layer.mlp, n)(post_w.to('cuda:1')))
                gate, up = wl.lin['gate_proj'](post_w), wl.lin['up_proj'](post_w)
                fused = M.swiglu(gate, up)
                plain = layer.mlp.act_fn(gate.to('cuda:1')) * up.to('cuda:1')
                details['swiglu_fused_vs_hf'] = diff(fused, plain)
                details['down_proj_common_input'] = diff(wl.lin['down_proj'](fused),
                                                        layer.mlp.down_proj(fused.to('cuda:1')))
                print(json.dumps(dict(diagnose_layer=i, components=details)), flush=True)
                diagnostics[i] = details
                current = dest
                if len(diagnostics) == len(set(a.diagnose_layer)):
                    a.out.write_text(json.dumps(dict(components=diagnostics), indent=2)+'\n')
                    wk.close()
                    return
                del wl, fetched, layer
                model.model.language_model.layers[i] = torch.nn.Identity()
                continue
            hcommon = layer(current.to('cuda:1')[None], pos_emb,
                            attention_mask=mask if hw.types[i] == 'full_attention' else None,
                            position_ids=pos)[0].cpu()
            href = layer(ref.to('cuda:1')[None], pos_emb,
                         attention_mask=mask if hw.types[i] == 'full_attention' else None,
                         position_ids=pos)[0].cpu()
            item = dict(layer=i, type=hw.types[i], common=diff(dest, hcommon), trajectory=diff(dest, href))
            print(json.dumps(item), flush=True)
            results.append(item)
            reference_layers.append(href.detach().cpu().clone())
            current, ref = dest, href
            del wl, fetched, hcommon, layer
            model.model.language_model.layers[i] = torch.nn.Identity()
            gc.collect()
            torch.cuda.empty_cache()
        # Restore the independently calibrated terminal input quantizer, then
        # use the packed head's effective NVFP4 weight tiles. This is not the
        # terminal's pre-export fake-quantized head weight.
        iq = model.lm_head.input_quantizer
        row = groups['external-lm_head.input_quantizer']
        if sha(terminal/row['file']) != row['sha256']:
            raise ValueError('terminal head input quantizer hash mismatch')
        iq.load_state_dict(torch.load(terminal/row['file'], map_location='cpu', weights_only=False),
                           strict=True, assign=True)
        iq.to('cuda:1')
        norm = model.model.language_model.norm
        norm.weight = torch.nn.Parameter(read('model.language_model.norm.weight'), requires_grad=False)
        norm.to('cuda:1')
        qx = iq(norm(ref[:-1].to('cuda:1')))
        packed, scales = read('lm_head.weight'), read('lm_head.weight_scale')
        global_scale = read('lm_head.weight_scale_2')
        scores = []
        for start in range(0, packed.shape[0], 1024):
            end = min(start+1024, packed.shape[0])
            dense = NVFP4QTensor(torch.Size([end-start, packed.shape[1]*2]), torch.float16,
                                 packed[start:end]).dequantize(dtype=torch.float16, scale=scales[start:end],
                                      double_scale=global_scale, block_sizes={-1:16})
            scores.append(qx @ dense.t())
        logits = torch.cat(scores, dim=-1).float()
        targets = ids[1:].to('cuda:1')
        ref_lp = torch.log_softmax(logits, -1).gather(1, targets[:, None])[:, 0].cpu()
        torch.save({'reference_layers': reference_layers, 'final_hidden': ref.clone(), 'raw_target_logprobs': ref_lp.clone()}, a.reference_tensors)
        _, worker_lp, _ = wk.head(current, torch.arange(a.tokens-1), ids[1:])
        lp_delta = diff(worker_lp, ref_lp)
        trajectory_lp_delta = lp_delta
        qx_same = iq(norm(current[:-1].to('cuda:1')))
        same_scores = []
        for start in range(0, packed.shape[0], 1024):
            end = min(start+1024, packed.shape[0])
            dense = NVFP4QTensor(torch.Size([end-start, packed.shape[1]*2]), torch.float16,
                                 packed[start:end]).dequantize(dtype=torch.float16, scale=scales[start:end],
                                      double_scale=global_scale, block_sizes={-1:16})
            same_scores.append(qx_same @ dense.t())
        same_lp = torch.log_softmax(torch.cat(same_scores, -1).float(), -1).gather(1, targets[:, None])[:, 0].cpu()
        lp_delta = diff(worker_lp, same_lp)
        # Differentiate the same scalar sum of target log probabilities with
        # respect to the identical pre-normalization hidden states.
        grad_source = current.clone()
        worker_grad, _, _ = wk.head(grad_source, torch.arange(a.tokens-1), ids[1:],
                                    loss_fn=lambda lp, start, end: lp.sum())
        with torch.enable_grad():
            hx = current[:-1].to('cuda:1').detach().requires_grad_()
            qx_grad = iq(norm(hx))
            chunks = []
            for start in range(0, packed.shape[0], 1024):
                end = min(start+1024, packed.shape[0])
                dense = NVFP4QTensor(torch.Size([end-start, packed.shape[1]*2]), torch.float16,
                                     packed[start:end]).dequantize(dtype=torch.float16, scale=scales[start:end],
                                          double_scale=global_scale, block_sizes={-1:16})
                chunks.append(qx_grad @ dense.t())
            torch.log_softmax(torch.cat(chunks, -1).float(), -1).gather(1, targets[:, None]).sum().backward()
        head_gradient = diff(worker_grad[:-1], hx.grad)
        print(json.dumps(dict(target_logprob=lp_delta)), flush=True)
    result = dict(tokens=a.tokens, first_layer=results[0], layers=results,
                  final_hidden=diff(current, ref), target_logprob=trajectory_lp_delta, same_hidden_target_logprob=lp_delta, head_hidden_gradient=head_gradient)
    a.out.write_text(json.dumps(result, indent=2)+'\n')
    wk.close()


if __name__ == '__main__':
    main()
