"""Bound export-only NVFP4 workspace without changing scales or rounding."""
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path


@contextmanager
def bounded_nvfp4_packing(rows=128, threshold=4_000_000):
    import torch
    from modelopt.torch.quantization.qtensor.nvfp4_tensor import NVFP4QTensor

    source = Path(inspect.getfile(NVFP4QTensor))
    expected = 'e128fd62f0d0c4aa179e057b53a615bccf42f30f8ed9ef7c8f7e3dc84c5eb61e'
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise RuntimeError('Unaudited NVFP4 packing implementation')
    original = NVFP4QTensor.__dict__['quantize']
    stock = original.__func__
    stats = {'format': 'swemera.row-tiled-nvfp4-export.v1', 'rows': rows,
             'threshold': threshold, 'stock_source_sha256': expected, 'tiled_shapes': []}

    def quantize(cls, input, block_size, weights_scaling_factor=None,
                 weights_scaling_factor_2=None, keep_high_precision=False,
                 try_tensorrt=False):
        if input.numel() <= threshold:
            return stock(cls, input, block_size, weights_scaling_factor,
                         weights_scaling_factor_2, keep_high_precision, try_tensorrt)
        # Only the audited unified-export call is adapted. No new scale
        # estimation, reductions, dtype conversion or padding is introduced.
        if (input.ndim != 2 or input.shape[-1] % block_size or block_size % 2
                or weights_scaling_factor is None or weights_scaling_factor_2 is None
                or weights_scaling_factor.shape != (input.shape[0], input.shape[1] // block_size)
                or weights_scaling_factor_2.numel() != 1
                or keep_high_precision or try_tensorrt):
            raise ValueError('Unsupported large-tensor export packing call')
        packed = torch.empty((input.shape[0], input.shape[1] // 2),
                             dtype=torch.uint8, device=input.device)
        for start in range(0, input.shape[0], rows):
            end = min(start + rows, input.shape[0])
            tile, _, _ = stock(cls, input[start:end], block_size,
                               weights_scaling_factor[start:end], weights_scaling_factor_2)
            packed[start:end].copy_(tile._quantized_data)
            del tile
        stats['tiled_shapes'].append(list(input.shape))
        return cls(input.shape, input.dtype, packed), weights_scaling_factor, weights_scaling_factor_2

    NVFP4QTensor.quantize = classmethod(quantize)
    try:
        yield stats
    finally:
        NVFP4QTensor.quantize = original
