"""GPU integration diagnostic, synthetic data only; invoke inside pinned image."""
import argparse
import copy
import gc
import json
from pathlib import Path
from contextlib import nullcontext

import torch
import modelopt.torch.quantization as mtq
from modelopt.recipe import load_recipe
from modelopt.torch.quantization.utils.layerwise_calib import LayerActivationCollector
from quantization.activation_store import DiskBank, install_activation_store


class Decoder(torch.nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.layers = torch.nn.ModuleList([
            torch.nn.Sequential(torch.nn.Linear(width, width, bias=False), torch.nn.SiLU())
            for _ in range(3)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class QwenWrapper(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
        self.language_model = Qwen3_5TextModel(config)

    def forward(self, **kwargs):
        return self.language_model(**kwargs)


def config(checkpoint):
    recipe = load_recipe('models/Qwen/Qwen3.8-27B/ptq/nvfp4_w4a4_mlp_fp8_attn_local_hessian')
    source = recipe.quantize.model_dump()
    cfg = {'quant_cfg': [{'quantizer_name': '*', 'enable': False}]}
    for rule in source['quant_cfg']:
        if '.mlp.' in rule['quantizer_name']:
            rule = copy.deepcopy(rule)
            rule['quantizer_name'] = '*' + rule['quantizer_name'].split('.')[-1]
            cfg['quant_cfg'].append(rule)
    cfg['algorithm'] = copy.deepcopy(source['algorithm'])
    cfg['algorithm']['layerwise'] = {'enable': True, 'get_qdq_activations_from_prev_layer': True,
                                    'checkpoint_dir': str(checkpoint), 'save_every': 1}
    return cfg


def run(out, adapted, interrupt=False, resume=False, qwen=False):
    torch.manual_seed(101)
    if qwen:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
        cfg = Qwen3_5TextConfig(vocab_size=128, hidden_size=128, intermediate_size=256,
              num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
              linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32,
              linear_value_head_dim=32, layer_types=['linear_attention', 'full_attention'],
              use_cache=False, attn_implementation='eager')
        model = QwenWrapper(cfg).half().cuda().eval()
    else:
        model = Decoder().half().cuda().eval()
    torch.manual_seed(202)
    batches = [torch.randn(1, 32, 128, device='cuda', dtype=torch.float16) for _ in range(4)]
    calls = 0

    def forward(m):
        nonlocal calls
        calls += 1
        if interrupt and calls == 3:
            raise RuntimeError('intentional interruption')
        for batch in batches:
            if qwen:
                m(inputs_embeds=batch, use_cache=False)
            else:
                m(batch)

    context = install_activation_store(out / 'banks') if adapted else nullcontext()
    if resume:
        manifest = json.loads((out / 'checkpoint' / 'manifest.json').read_text())
        assert manifest['last_completed_layer'] == 0, manifest
        descriptor = torch.load(out / 'checkpoint/layer_0000/next_inputs.pt', weights_only=True)
        assert descriptor['format'] == 'swemera.activation-bank.v1'
    with context as stats:
        try:
            quant_cfg = config(out / 'checkpoint')
            if qwen:
                recipe = load_recipe('models/Qwen/Qwen3.8-27B/ptq/nvfp4_w4a4_mlp_fp8_attn_local_hessian')
                quant_cfg['quant_cfg'] = recipe.quantize.model_dump()['quant_cfg']
            model = mtq.quantize(model, quant_cfg, forward_loop=forward)
        except RuntimeError as e:
            if interrupt and str(e) == 'intentional interruption':
                descriptor = torch.load(out / 'checkpoint/layer_0000/next_inputs.pt', weights_only=True)
                bank = DiskBank(descriptor['path'], descriptor['count'])
                first_args, _ = bank.load(0)
                expected = model.layers[0](batches[0])
                torch.testing.assert_close(first_args[0], expected, rtol=0, atol=0)
                return None
            raise
        if adapted:
            assert stats['replayed_batches'] > 0, 'Patched replay was bypassed'
        if interrupt:
            raise AssertionError('Requested interruption never occurred')
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if qwen:
        assert model.language_model.layers[0].mlp.up_proj.weight_quantizer.is_nvfp4_static
        assert model.language_model.layers[0].linear_attn.in_proj_b.weight_quantizer.is_enabled is False
        assert model.language_model.layers[1].self_attn.q_proj.weight_quantizer.is_enabled
        output = model(inputs_embeds=batches[0], use_cache=False).last_hidden_state.detach().cpu()
    else:
        output = model(batches[0]).detach().cpu()
    return state, output


def compare(a, b):
    assert a[0].keys() == b[0].keys()
    for key in a[0]:
        torch.testing.assert_close(a[0][key], b[0][key], rtol=0, atol=0, msg=key)
    torch.testing.assert_close(a[1], b[1], rtol=0, atol=0)


def retention(out, adapted):
    model = torch.nn.Sequential(torch.nn.Identity()).cuda()
    collector = LayerActivationCollector(model)
    context = install_activation_store(out / 'retention-banks') if adapted else nullcontext()
    with context:
        collector._patch_all_layers(model)
        torch.cuda.empty_cache()
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        def forward(m):
            for _ in range(32):
                m(torch.zeros(1, 2048, 5120, device='cuda', dtype=torch.float16))
        bank = collector.get_input_activations(model[0], forward)
        result = {'count': len(bank), 'retained_cuda': torch.cuda.memory_allocated() - initial,
                  'peak_cuda': torch.cuda.max_memory_allocated() - initial}
        assert len(bank) == 32
        if adapted:
            assert isinstance(bank, DiskBank)
            assert result['retained_cuda'] < 1024**2
            assert result['peak_cuda'] < 64 * 1024**2
        else:
            assert result['retained_cuda'] >= 640 * 1024**2
        collector._unpatch_all_layers()
        del bank
    return result


def bank_lifetime(out):
    # Exercise the real skip-layer state transition: skipped layers keep their
    # original modules alive, so an emptied cursor must release its bank.
    model = Decoder().half().cuda().eval()
    model.layers.extend([
        torch.nn.Sequential(torch.nn.Linear(128, 128, bias=False), torch.nn.SiLU()).half().cuda()
        for _ in range(5)])
    collector = LayerActivationCollector(model)
    root = out / 'lifetime-banks'
    with install_activation_store(root):
        collector._patch_all_layers(model.layers)
        def forward(m):
            for _ in range(2):
                m(torch.zeros(1, 32, 128, device='cuda', dtype=torch.float16))
        for layer in list(model.layers):
            bank = collector.get_input_activations(layer, forward)
            del bank
            gc.collect()
            # collect() runs at new-bank creation, after obsolete cursors clear.
            assert len(list(root.glob('*/.owned-transient-bank'))) <= 2
        collector._unpatch_all_layers()


def main():
    from quantization.backend import force_reference_backend
    reference_backend = force_reference_backend()
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    LayerActivationCollector.register_decoder_layer_support(
        lambda m: isinstance(m, Decoder), lambda m: m.layers)
    LayerActivationCollector.register_decoder_layer_support(
        lambda m: isinstance(m, QwenWrapper), lambda m: m.language_model.layers)
    # Storage/layout alias preservation, including a CPU kwarg and native dtype.
    base = torch.arange(128, device='cuda', dtype=torch.float16).reshape(8, 16)
    bank = DiskBank(args.output / 'alias')
    bank.append(((base.T, base[:, 2:]), {'mask': torch.ones(8, dtype=torch.int64)}))
    (a, b), kw = bank.load(0)
    assert a.stride() == base.T.stride() and b.stride() == base[:, 2:].stride()
    assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    assert kw['mask'].device.type == 'cpu' and a.dtype == base.dtype
    del base, bank, a, b, kw
    stock = run(args.output / 'stock', False)
    adapted = run(args.output / 'adapted', True)
    compare(stock, adapted)
    assert run(args.output / 'resumed', True, interrupt=True) is None
    resumed = run(args.output / 'resumed', True, resume=True)
    compare(adapted, resumed)
    qwen_stock = run(args.output / 'qwen-stock', False, qwen=True)
    qwen_adapted = run(args.output / 'qwen-adapted', True, qwen=True)
    compare(qwen_stock, qwen_adapted)
    gc.collect()
    stock_memory = retention(args.output / 'stock', False)
    gc.collect()
    adapted_memory = retention(args.output / 'adapted', True)
    bank_lifetime(args.output)
    result = {'parity': 'bit-exact state and output, stock/adapted/resumed',
              'reference_backend': reference_backend,
              'stock_memory': stock_memory, 'adapted_memory': adapted_memory,
              'qwen': 'small Qwen3.5 linear-attention + full-attention exact mixed recipe parity',
              'scope': 'synthetic 3-layer Local Hessian; no model quality claim'}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
