"""Byte parity of stock and row-tiled export, including FP4 rounding ties."""
import json
import torch
from quantization.packing import bounded_nvfp4_packing
from modelopt.torch.quantization.qtensor.nvfp4_tensor import NVFP4QTensor


def main():
    torch.manual_seed(1234)
    results = []
    for rows, columns, dtype in [(257, 512, torch.float16),
                                  (129, 1024, torch.float32),
                                  (1025, 5120, torch.float16)]:
        weight = torch.randn(rows, columns, dtype=dtype, device='cuda')
        scale2 = torch.tensor(0.002, device='cuda')
        scale, _ = NVFP4QTensor.get_weights_scaling_factor(weight, 16, scale2)
        # Exercise all midpoint ties, signs, saturation and signed zero with
        # exact binary scales, plus nontrivial scales elsewhere in the tensor.
        values = torch.tensor([0., -0., .25, -.25, .75, -.75, 1.25, -1.25,
                               1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5., -5.],
                              device='cuda', dtype=dtype)
        scale[0, 0] = 256
        scale2.fill_(1 / 256)
        weight[0, :16] = values
        reference = NVFP4QTensor.quantize(weight, 16, scale, scale2)
        original = NVFP4QTensor.__dict__['quantize']
        with bounded_nvfp4_packing(rows=37, threshold=0) as stats:
            tiled = NVFP4QTensor.quantize(weight, 16, scale, scale2)
        assert NVFP4QTensor.__dict__['quantize'] is original
        assert torch.equal(reference[0]._quantized_data, tiled[0]._quantized_data)
        assert torch.equal(reference[1].view(torch.uint8), tiled[1].view(torch.uint8))
        assert torch.equal(reference[2], tiled[2])
        assert reference[0].metadata == tiled[0].metadata
        results.append({'shape': [rows, columns], 'dtype': str(dtype),
                        'packed_bytes_equal': True, 'scale_bytes_equal': True,
                        'tiles': (rows + 36) // 37})
        del reference, tiled, weight, scale
    print(json.dumps({'passed': True, 'cases': results,
                      'cuda_peak_bytes': torch.cuda.max_memory_allocated()}, indent=2))


if __name__ == '__main__':
    main()
