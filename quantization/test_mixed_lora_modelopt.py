"""GPU gate for one genuine ModelOpt 0.48 NVFP4 linear, synthetic inputs only.

Run inside the pinned ModelOpt image on an explicitly assigned GPU. This does
not validate the complete model, checkpoint export, or training memory fit.
"""
import copy
import importlib.metadata
import torch
from torch import nn
import modelopt.torch.quantization as mtq
from modelopt.recipe import load_recipe
from quantization.mixed_lora import MixedLoraLinear


def main():
    assert importlib.metadata.version('nvidia-modelopt') == '0.48.0'
    assert torch.cuda.is_available()
    torch.manual_seed(1234)
    recipe = load_recipe('models/Qwen/Qwen3.8-27B/ptq/nvfp4_w4a4_mlp_fp8_attn_local_hessian')
    published = recipe.quantize.model_dump()
    cfg = {'quant_cfg': [{'quantizer_name': '*', 'enable': False}]}
    for rule in published['quant_cfg']:
        if '.mlp.' in rule['quantizer_name']:
            rule = copy.deepcopy(rule)
            rule['quantizer_name'] = '*' + rule['quantizer_name'].split('.')[-1]
            cfg['quant_cfg'].append(rule)
    if len(cfg['quant_cfg']) != 3:
        raise ValueError('Unexpected MLP quantizer recipe')
    cfg['algorithm'] = copy.deepcopy(published['algorithm'])
    cfg['algorithm']['layerwise'] = {'enable': False}
    linear = nn.Sequential(nn.Linear(128, 128, bias=False, device='cuda', dtype=torch.float16)).eval()
    samples = [torch.randn(32, 128, device='cuda', dtype=torch.float16) for _ in range(4)]
    def calibrate(model):
        with torch.no_grad():
            for sample in samples:
                model(sample)
    linear = mtq.quantize(linear, cfg, forward_loop=calibrate)[0]
    if not linear.weight_quantizer.is_nvfp4_static:
        raise ValueError('Expected static NVFP4 weight quantizer')
    for parameter in linear.parameters():
        parameter.requires_grad_(False)
    saved = {name: value.detach().clone() for name, value in linear.state_dict().items()}
    adapted = MixedLoraLinear(linear)
    x = samples[0].detach().clone().requires_grad_()
    with torch.no_grad():
        torch.testing.assert_close(adapted(x), linear(x), rtol=0, atol=0)
        adapted.lora_B.normal_(std=0.01)
    y = adapted(x)
    # Recompute from the same unmodified quantized linear and an independent
    # LoRA graph, checking all three gradients as well as the forward result.
    x2 = x.detach().clone().requires_grad_()
    a = adapted.lora_A.detach().clone().requires_grad_()
    b = adapted.lora_B.detach().clone().requires_grad_()
    reference = linear(x2) + (x2 @ a.to(x2.dtype).t()) @ b.to(x2.dtype).t()
    torch.testing.assert_close(y, reference, rtol=0, atol=0)
    y.float().square().mean().backward()
    reference.float().square().mean().backward()
    for actual, expected in ((x.grad, x2.grad), (adapted.lora_A.grad, a.grad), (adapted.lora_B.grad, b.grad)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if not torch.isfinite(actual).all() or not actual.abs().sum():
            raise ValueError('Nonfinite or zero gradient')
    for name, value in linear.state_dict().items():
        torch.testing.assert_close(value, saved[name], rtol=0, atol=0)
    print('PASS: native calibrated NVFP4 forward, input/adapter gradients, frozen state')


if __name__ == '__main__':
    main()
