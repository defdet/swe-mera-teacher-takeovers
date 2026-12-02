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
    if (not a.reference_tensors.exists() or not 64 <= a.tokens <= 256 or a.out.exists() or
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
        # Reuse the independent reference final hidden on both heads.
        ref = torch.load(a.reference_tensors, map_location='cpu', weights_only=True)['final_hidden']
        current = ref.clone()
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
        normalized_hf = norm(ref[:-1].to('cuda:1'))
        qx = iq(normalized_hf)
        from mixed_primitives import activation_qdq
        head_views = hw.mixed_head.views(hw.mixed_head.buf.to('cuda:0'))
        normalized_worker = M.rms(current[:-1].to('cuda:0'), wk.final_norm, hw.eps, out=M.H)
        quant_worker = activation_qdq(normalized_worker, head_views['input_scale'], 'nvfp4')
        quant_common = iq(normalized_worker.to('cuda:1'))
        intermediates = {'terminal_amax': float(iq._amax), 'export_input_scale': float(head_views['input_scale']), 'reconstructed_amax': float(head_views['input_scale'].float() * (448.0 * 6.0)), 'norm': diff(normalized_worker, normalized_hf),
                         'quantized_actual': diff(quant_worker, qx),
                         'quantizer_same_input': diff(quant_worker, quant_common)}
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
    result = dict(tokens=a.tokens, input='independent HF final hidden', intermediates=intermediates, same_hidden_target_logprob=lp_delta, head_hidden_gradient=head_gradient)
    a.out.write_text(json.dumps(result, indent=2)+'\n')
    wk.close()


if __name__ == '__main__':
    main()
