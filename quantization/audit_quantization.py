"""Fail-closed checks of the published mixed assignment and unified HF tensors."""
import collections
import json
import re
from pathlib import Path


def expected_format(name):
    if name.endswith('lm_head') or re.search(r'language_model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)$', name):
        return 'nvfp4'
    if re.search(r'language_model\.layers\.\d+\.(self_attn|linear_attn)\.', name):
        if name.endswith(('in_proj_a', 'in_proj_b')):
            return None
        if re.search(r'(_proj[^.]*|out_proj)$', name):
            return 'fp8'
    return None


def audit_model(model):
    import torch
    from contextlib import nullcontext
    from modelopt.torch.export.quant_utils import get_quantization_format
    from modelopt.torch.quantization.utils.core_utils import enable_weight_access_and_writeback,module_name_maps
    rows={};names=module_name_maps(model)
    for name,module in model.named_modules():
        if not hasattr(module,'weight_quantizer'):continue
        expected=expected_format(name)
        # Quantizer children have no own offload hook. Read their buffers under
        # one owning Linear's materialization context, then release it again.
        context=enable_weight_access_and_writeback(module,model,names,writeback=False) if expected else nullcontext()
        with context:
            actual=get_quantization_format(module)
            if actual!=expected:raise ValueError(f'Mixed assignment mismatch {name}: {actual} != {expected}')
            if expected is None and any(getattr(module,label).is_enabled for label in ('input_quantizer','weight_quantizer')):
                raise ValueError('Unexpected enabled quantizer '+name)
            if expected:
                for label in ('input_quantizer','weight_quantizer'):
                    quantizer=getattr(module,label)
                    if not quantizer.is_enabled:raise ValueError(f'Disabled required quantizer {name}.{label}')
                    amax=getattr(quantizer,'_amax',None)
                    if amax is None or not torch.isfinite(amax).all() or not (amax>0).all():
                        raise ValueError(f'Missing/nonpositive calibration {name}.{label}')
            rows[name]={'format':expected,'shape':list(module.weight.shape)}
    layers=len(model.model.language_model.layers)
    mlps=[n for n in rows if '.mlp.' in n and rows[n]['format']=='nvfp4']
    heads=[n for n in rows if n.endswith('lm_head') and rows[n]['format']=='nvfp4']
    if len(mlps)!=layers*3 or len(heads)!=1 or not any(v['format']=='fp8' for v in rows.values()):
        raise ValueError('Missing mixed-recipe modules; recipe may have been a no-op')
    return {'modules':rows,'counts':dict(collections.Counter(v['format'] or 'disabled' for v in rows.values()))}


def audit_export(directory, assignment):
    import torch
    from safetensors import safe_open
    directory = Path(directory)
    config = json.loads((directory / 'config.json').read_text())
    quant = config.get('quantization_config')
    serialized = json.dumps(quant).lower()
    if not quant or 'fp8' not in serialized or 'nvfp4' not in serialized:
        raise ValueError('HF export does not describe both mixed formats')
    if quant.get('quant_algo') != 'MIXED_PRECISION' or not quant.get('quantized_layers'):
        raise ValueError('Missing per-module MIXED_PRECISION metadata')
    metadata = quant['quantized_layers']
    tensors = {}
    for path in sorted(directory.glob('*.safetensors')):
        with safe_open(path, framework='pt', device='cpu') as f:
            for key in f.keys():
                if key in tensors:
                    raise ValueError('Duplicate exported tensor ' + key)
                tensors[key] = {'shape': list(f.get_slice(key).get_shape()), 'dtype': f.get_slice(key).get_dtype(), 'file': path.name}
                if key.endswith(('.weight_scale', '.weight_scale_2', '.input_scale')):
                    scale = f.get_tensor(key).float()
                    if not torch.isfinite(scale).all() or not (scale > 0).all():
                        raise ValueError('Invalid exported scale ' + key)
    index=directory/'model.safetensors.index.json'
    if index.exists():
        mapping=json.loads(index.read_text())['weight_map']
        if mapping!={key:row['file'] for key,row in tensors.items()}:
            raise ValueError('Export index disagrees with safetensors shards')
    elif len(list(directory.glob('*.safetensors')))!=1:
        raise ValueError('Multi-shard export has no index')
    def lookup(name):
        if name in tensors:
            return tensors[name]
        # Transformers may restore the source language_model prefix at export.
        matches = [v for k, v in tensors.items() if k.endswith(name.removeprefix('model.'))]
        if len(matches) != 1:
            raise ValueError('Missing/ambiguous exported tensor ' + name)
        return matches[0]
    checked = collections.Counter()
    for name, row in assignment['modules'].items():
        if not row['format']:
            continue
        candidates = [v for k, v in metadata.items()
                      if k == name or k.removeprefix('model.') == name.removeprefix('model.')]
        if len(candidates) != 1 or candidates[0].get('quant_algo', '').lower() != row['format']:
            raise ValueError('Export per-module metadata mismatch ' + name)
        weight = lookup(name + '.weight')
        shape = row['shape']
        if row['format'] == 'nvfp4':
            if weight['shape'] != shape[:-1] + [shape[-1] // 2] or weight['dtype'] != 'U8':
                raise ValueError('Expected packed NVFP4 ' + name)
            lookup(name + '.weight_scale_2')
        elif weight['shape'] != shape or weight['dtype'] != 'F8_E4M3':
            raise ValueError('Expected FP8 weight ' + name)
        lookup(name + '.weight_scale')
        lookup(name + '.input_scale')
        checked[row['format']] += 1
    return {'passed': True, 'checked': dict(checked), 'tensor_count': len(tensors), 'quantization_config': quant}
