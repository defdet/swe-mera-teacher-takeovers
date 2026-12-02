"""Small Docker-only feasibility probes; never load the full model or contact HF.

Run inventory without --gpu; GPU work requires an explicitly selected Docker GPU.
The ModelOpt probe tests quantizer save/restore, not a deployable HF export.
"""
import argparse
import collections
import copy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import struct
import time
import traceback


def inventory(model):
    config = json.loads((model / 'config.json').read_text())
    index = model / 'model.safetensors.index.json'
    mapping = json.loads(index.read_text())['weight_map'] if index.exists() else None
    files = sorted(set(mapping.values())) if mapping else [p.name for p in model.glob('*.safetensors')]
    if not files:
        raise ValueError('No safetensors files')
    tensors = {}
    for filename in files:
        path = model / filename
        with path.open('rb') as f:
            raw = f.read(8)
            if len(raw) != 8:
                raise ValueError(f'Truncated header: {path}')
            size = struct.unpack('<Q', raw)[0]
            if size > 64 << 20:
                raise ValueError(f'Unreasonably large safetensors header: {path}')
            header = json.loads(f.read(size))
        payload = path.stat().st_size - size - 8
        for name, value in header.items():
            if name == '__metadata__':
                continue
            start, end = value['data_offsets']
            if name in tensors or not 0 <= start <= end <= payload:
                raise ValueError(f'Duplicate tensor or invalid offsets: {name}')
            if mapping and mapping.get(name) != filename:
                raise ValueError(f'Index/header disagree: {name}')
            tensors[name] = dict(dtype=value['dtype'], shape=value['shape'], stored_bytes=end-start,
                                 elements=math.prod(value['shape']))
    if mapping and set(mapping) != set(tensors):
        raise ValueError('Index/header key sets differ')
    groups = collections.defaultdict(lambda: dict(tensors=0, elements=0, stored_bytes=0, fp16_bytes=0))
    dtypes = collections.Counter()
    for name, t in tensors.items():
        # Keep modality, projection name and scale tensors visible.
        group = '.'.join('LAYER' if part.isdigit() else part for part in name.split('.'))
        row = groups[group]
        row['tensors'] += 1
        for key in ('elements', 'stored_bytes'):
            row[key] += t[key]
        if not name.endswith(('weight_scale_inv', 'weight_scale')):
            row['fp16_bytes'] += t['elements'] * 2
        dtypes[t['dtype']] += t['stored_bytes']
    # Scale tensors disappear when their corresponding FP8 weights are dequantized.
    scale_names = [n for n in tensors if n.endswith(('weight_scale_inv', 'weight_scale'))]
    parameters = sum(t['elements'] for n, t in tensors.items() if n not in scale_names)
    return dict(model=str(model), config=config, shard_count=len(files), tensor_count=len(tensors),
                stored_tensor_bytes=sum(t['stored_bytes'] for t in tensors.values()),
                dtype_stored_bytes=dict(dtypes),
                fp16_weight_bytes_excluding_quant_scales=parameters*2,
                quant_scale_bytes=sum(tensors[n]['stored_bytes'] for n in scale_names),
                note='Weight-only residency; excludes activations, CUDA context, workspace, allocator and KV cache.',
                module_groups=dict(sorted(groups.items())))


def gpu_probe(seconds):
    import torch
    torch.manual_seed(1729)
    p = torch.cuda.get_device_properties(0)
    result = dict(name=p.name, capability=list(torch.cuda.get_device_capability(0)),
                  total_memory=p.total_memory, torch=torch.__version__, cuda=torch.version.cuda,
                  compiled_arches=torch.cuda.get_arch_list())
    # 3 x 4096^2 FP16 tensors (~96 MiB) plus a 768 MiB touched reserve.
    reserve = torch.empty(768 << 20, dtype=torch.uint8, device='cuda').zero_()
    a = torch.randn(4096, 4096, device='cuda', dtype=torch.float16) * .05
    b = torch.randn_like(a) * .05
    out = torch.empty_like(a)
    reference = (a[:64].float() @ b[:, :64].float()).cpu()
    start = time.monotonic()
    iterations = 0
    while time.monotonic() - start < seconds:
        torch.mm(a, b, out=out)
        torch.cuda.synchronize()
        if not torch.isfinite(out).all().item():
            raise ValueError('Nonfinite FP16 matmul')
        iterations += 1
    actual = out[:64, :64].float().cpu()
    torch.testing.assert_close(actual, reference, rtol=.01, atol=.001)
    result.update(iterations=iterations, elapsed_s=time.monotonic()-start,
                  max_absolute_error=(actual-reference).abs().max().item(),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
    del reserve, a, b, out
    torch.cuda.empty_cache()
    return result


def modelopt_probe(recipe, output, large_head=False, calibration_tokens=8):
    import torch
    import modelopt.torch.opt as mto
    import modelopt.torch.quantization as mtq
    torch.manual_seed(1729)
    if recipe == 'NVFP4_LOCAL_HESSIAN':
        from modelopt.recipe import load_recipe
        architecture_recipe = load_recipe('models/Qwen/Qwen3.8-27B/ptq/nvfp4_w4a4_mlp_fp8_attn_local_hessian')
        recipe_config = architecture_recipe.quantize.model_dump()
        cfg = {'quant_cfg': [{'quantizer_name': '*', 'enable': False}]}
        for rule in recipe_config['quant_cfg']:
            if '.mlp.' in rule['quantizer_name']:
                rule = copy.deepcopy(rule)
                rule['quantizer_name'] = '*' + rule['quantizer_name'].split('.')[-1]
                cfg['quant_cfg'].append(rule)
        if len(cfg['quant_cfg']) != 3:
            raise ValueError('Expected exactly one weight and one input recipe rule')
        algorithm = copy.deepcopy(recipe_config['algorithm'])
        # Standalone Linear has no decoder-layer orchestration. Retain the
        # genuine Hessian/sweep algorithm; report this scoped deviation.
        algorithm['layerwise'] = {'enable': False}
        cfg['algorithm'] = algorithm
    else:
        cfg = copy.deepcopy(getattr(mtq, recipe))
    ins, outs = (5120, 248320) if large_head else (1024, 1024)
    torch.cuda.reset_peak_memory_stats()
    model = torch.nn.Sequential(torch.nn.Linear(ins, outs, bias=False, device='cuda', dtype=torch.float16)).eval()
    batches = [torch.randn(calibration_tokens, ins, device='cuda', dtype=torch.float16) for _ in range(4)]
    with torch.no_grad():
        # Diagnostics use only eight tokens. Calibration forwards use the full
        # requested shape, without retaining full-vocabulary FP32 logits.
        diagnostic_input = batches[0][:8]
        baseline = model(diagnostic_input).detach().float()
        def calibrate(m):
            for batch in batches:
                m(batch)
        model = mtq.quantize(model, cfg, forward_loop=calibrate)
        quantized = model(diagnostic_input).detach().float()
        if not torch.isfinite(quantized).all().item():
            raise ValueError('Nonfinite quantized output')
        rmse = (baseline-quantized).square().mean().sqrt().item()
        if not math.isfinite(rmse) or rmse == 0:
            raise ValueError('Quantization was nonfinite or a no-op')
        wq = model[0].weight_quantizer
        if not wq.is_enabled:
            raise ValueError('Weight quantizer disabled')
        iq = model[0].input_quantizer
        if not iq.is_enabled:
            raise ValueError('Input quantizer disabled')
        if recipe == 'NVFP4_LOCAL_HESSIAN' and not wq.is_nvfp4_static:
            raise ValueError('Local Hessian did not leave static NVFP4 weights')
        for q in (wq, iq):
            for attr in ('_amax', '_scale'):
                value = getattr(q, attr, None)
                if torch.is_tensor(value) and (not torch.isfinite(value).all().item() or not (value > 0).all().item()):
                    raise ValueError(f'Invalid quantizer {attr}')
        quantizer_info = dict(weight=str(wq), input=str(model[0].input_quantizer),
                              weight_enabled=wq.is_enabled,
                              is_nvfp4_static=getattr(wq, 'is_nvfp4_static', None),
                              calibrator=str(type(getattr(wq, '_calibrator', None))))
        roundtrip_error = None
        path = None
        if not large_head:
            path = output / (recipe.lower() + '.pth')
            mto.save(model, str(path))
            restored = torch.nn.Sequential(torch.nn.Linear(ins, outs, bias=False, device='cuda', dtype=torch.float16)).eval()
            restored[0].weight.zero_()
            restored = mto.restore(restored, str(path))
            roundtrip = restored(diagnostic_input).detach().float()
            torch.testing.assert_close(roundtrip, quantized, rtol=0, atol=0)
            roundtrip_error = (roundtrip-quantized).abs().max().item()
    return dict(recipe=recipe, checkpoint=str(path) if path else None,
                checkpoint_bytes=path.stat().st_size if path else None,
                calibration='four synthetic batches, compatibility only; not production calibration',
                quantized_module=str(type(model[0])),
                quantization_rmse=rmse, quantizers=quantizer_info,
                roundtrip_max_error=roundtrip_error,
                scope=('Actual-size synthetic Linear quantization; roundtrip not tested' if large_head else
                       'ModelOpt quantizer checkpoint roundtrip; HF/vLLM packed export not tested'),
                algorithm=str(cfg.get('algorithm')), weight_shape=[outs, ins],
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                synthetic_weights=True, skipped_roundtrip=large_head)


def collector_probe():
    import gc
    import torch
    from modelopt.torch.quantization.utils.layerwise_calib import LayerActivationCollector

    class TinyDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])

        def forward(self, hidden):
            return self.layers[0](hidden)

    model = TinyDecoder().cuda().eval()
    collector = LayerActivationCollector(model)
    collector._patch_all_layers(model.layers)
    torch.cuda.empty_cache()
    start = torch.cuda.memory_allocated()
    samples = 32

    def forward_loop(m):
        for _ in range(samples):
            m(torch.zeros(1, 2048, 5120, device='cuda', dtype=torch.float16))

    try:
        captured = collector.get_input_activations(model.layers[0], forward_loop)
        tensors = [args[0] for args, _ in captured]
        devices = sorted({str(t.device) for t in tensors})
        unique = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
        retained_bytes = sum(unique.values())
        growth = torch.cuda.memory_allocated()-start
        expected = samples*2048*5120*2
        if len(captured) != samples or len(unique) != samples or retained_bytes != expected:
            raise ValueError('Unexpected stock collector retention count/bytes')
        if not all(t.is_cuda for t in tensors) or growth < expected:
            raise ValueError('Stock collector did not retain expected CUDA storage')
        result = dict(samples=samples, shape_per_sample=[1, 2048, 5120], dtype='float16',
                      cached_devices=devices, retained_unique_storage_bytes=retained_bytes,
                      observed_cuda_allocation_growth=growth,
                      bytes_per_sample=retained_bytes//samples,
                      projected_2048_sample_bytes=2048*2048*5120*2,
                      projection_note='Linear byte extrapolation, not an attempted full-size allocation',
                      scope='Actual unmodified ModelOpt LayerActivationCollector; synthetic parameter-free decoder')
        del captured, tensors
    finally:
        collector._unpatch_all_layers()
    del collector, model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path)
    p.add_argument('--output', type=Path, required=True, help='New evidence directory (must not exist)')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--stress-seconds', type=float, default=45)
    p.add_argument('--modelopt', action='store_true')
    p.add_argument('--large-head', action='store_true', help='Actual-size synthetic lm_head, without save/restore')
    p.add_argument('--calibration-tokens', type=int, default=8)
    p.add_argument('--collector', action='store_true', help='Bounded stock activation collector residency probe')
    args = p.parse_args()
    if not 0 < args.stress_seconds <= 60:
        p.error('stress-seconds must be in (0, 60]')
    if args.modelopt and not args.gpu:
        p.error('--modelopt requires --gpu')
    if args.large_head and not args.modelopt:
        p.error('--large-head requires --modelopt')
    if args.collector and not args.gpu:
        p.error('--collector requires --gpu')
    if not 1 <= args.calibration_tokens <= 2048:
        p.error('--calibration-tokens must be in [1, 2048]')
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  hostname=platform.node(), arguments=vars(args).copy(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), packages={})
    for package in ('torch', 'transformers', 'safetensors', 'nvidia-modelopt', 'nvidia-nccl-cu13'):
        try:
            result['packages'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result['packages'][package] = None
    failed = False
    stages = []
    if args.model:
        stages.append(('inventory', lambda: inventory(args.model)))
    if args.gpu:
        stages.append(('gpu', lambda: gpu_probe(args.stress_seconds)))
    if args.modelopt:
        recipes = ('NVFP4_LOCAL_HESSIAN',) if args.large_head else ('FP8_DEFAULT_CFG', 'NVFP4_DEFAULT_CFG', 'NVFP4_LOCAL_HESSIAN')
        for recipe in recipes:
            stages.append((recipe, lambda recipe=recipe: modelopt_probe(recipe, args.output, args.large_head, args.calibration_tokens)))
    if args.collector:
        stages.append(('stock_activation_collector', collector_probe))
    for name, fn in stages:
        stage_start = time.monotonic()
        try:
            result[name] = dict(status='passed', result=fn())
        except Exception:
            result[name] = dict(status='failed', traceback=traceback.format_exc())
            if args.gpu:
                import torch
                result[name]['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
                result[name]['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
            failed = True
        result[name]['elapsed_s'] = time.monotonic()-stage_start
        (args.output / 'result.json').write_text(json.dumps(result, indent=2, default=str)+'\n')
        print(json.dumps(dict(stage=name, **result[name]), default=str), flush=True)
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, default=str)+'\n')
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__':
    main()
