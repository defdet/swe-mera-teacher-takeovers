"""Experimental bounded readers and ModelOpt QDQ for the production HF export.

Connected to q38model behind an explicit experimental flag; full-model
forward/backward/export parity gates remain required.
Rows may be streamed for any quantized matrix, including the very large head.
ModelOpt activation kernels must come from the pinned 0.48.0 environment.
"""
import importlib.metadata
from functools import lru_cache
import torch


@lru_cache(maxsize=1)
def _modelopt_functions():
    if importlib.metadata.version('nvidia-modelopt') != '0.48.0':
        raise ValueError('ModelOpt 0.48.0 required')
    from modelopt.torch.quantization.tensor_quant import scaled_e4m3, dynamic_block_quant
    return scaled_e4m3, dynamic_block_quant


def _positive_scalar(scale, name):
    if scale.numel() != 1 or not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError('Invalid scalar ' + name)


def _shape(value):
    return tuple(value.get_shape()) if hasattr(value, 'get_shape') else tuple(value.shape)


def decode_nvfp4_rows(packed, block_scale, global_scale, start, end, dtype=torch.float16, *, validated=False):
    """Decode [start:end] using the export's E2M1 nibbles and group-16 scales.

    Inputs are ordinary tensors or sliceable safetensors views. Output and
    intermediate allocations scale with selected rows, never the whole head.
    """
    shape = _shape(packed)
    if len(shape) != 2 or not 0 <= start < end <= shape[0]:
        raise ValueError('Invalid packed rows')
    if shape[1] % 8 or _shape(block_scale) != (shape[0], shape[1] // 8):
        raise ValueError('Unexpected NVFP4 block-16 layout')
    if not validated:
        _positive_scalar(global_scale, 'weight_scale_2')
    q = packed[start:end]
    s = block_scale[start:end]
    if q.dtype != torch.uint8 or s.dtype != torch.float8_e4m3fn:
        raise ValueError('Unexpected NVFP4 exported dtypes')
    q = q.to(global_scale.device)
    s = s.to(global_scale.device).float()
    if not validated and (not torch.isfinite(s).all() or not (s > 0).all()):
        raise ValueError('Invalid NVFP4 block scale')
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6],
                       device=q.device, dtype=torch.float32)
    values = torch.empty((end-start, q.shape[1]*2), device=q.device, dtype=torch.float32)
    values[:, 0::2] = lut[(q & 15).long()]
    values[:, 1::2] = lut[(q >> 4).long()]
    # Match ModelOpt reference: multiply the two scales first in fp32.
    return (values.view(end-start, -1, 16) * (s * global_scale.float()).unsqueeze(-1)).reshape(end-start, -1).to(dtype)


def decode_fp8_rows(weight, scale, start, end, dtype=torch.float16, *, validated=False):
    """Dequantize row slices of an exported per-tensor E4M3 matrix."""
    shape = _shape(weight)
    if len(shape) != 2 or not 0 <= start < end <= shape[0]:
        raise ValueError('Invalid FP8 rows')
    if not validated:
        _positive_scalar(scale, 'weight_scale')
    q = weight[start:end]
    if q.dtype != torch.float8_e4m3fn:
        raise ValueError('Expected E4M3 weights')
    return (q.to(scale.device).float() * scale.float()).to(dtype)


def calibrated_input_amax(input_scale, algorithm):
    """Restore the FP16 calibration maximum used by the pinned step-121 export.

    Export stores a scaled FP32 value. Multiplying back in FP32 can land one
    ULP either side of the original maximum and move activation rounding ties.
    All 401 terminal input quantizers store FP16 maxima. Recover that value
    first, then promote it to the FP32 argument used by ModelOpt's kernels.
    """
    if algorithm not in ('fp8', 'nvfp4'):
        raise ValueError('Unsupported activation algorithm')
    factor = 448 if algorithm == 'fp8' else 2688
    return (input_scale.float() * factor).half().float()


def activation_qdq(x, input_scale, algorithm):
    """Calibrated activation QDQ through ModelOpt 0.48.0's native autograd."""
    scaled_e4m3, dynamic_block_quant = _modelopt_functions()
    _positive_scalar(input_scale, 'input_scale')
    amax = calibrated_input_amax(input_scale.to(x.device), algorithm)
    if algorithm == 'fp8':
        return scaled_e4m3(x, amax, None, 4, 3, None, True)
    if algorithm == 'nvfp4':
        if x.shape[-1] % 16:
            raise ValueError('NVFP4 activation width must be divisible by 16')
        return dynamic_block_quant(x, 16, amax, None, (2, 1), (4, 3), None, None, True)
    raise ValueError('Unsupported activation algorithm')


class _RowLinear(torch.autograd.Function):
    """Frozen weight linear: decode rows just in time in both passes."""
    @staticmethod
    def forward(ctx, x, weight, weight_scale, global_scale, algorithm, rows):
        ctx.save_for_backward(weight, weight_scale, global_scale)
        ctx.algorithm, ctx.rows = algorithm, rows
        parts = []
        for start in range(0, weight.shape[0], rows):
            end = min(start + rows, weight.shape[0])
            if algorithm == 'nvfp4':
                dense = decode_nvfp4_rows(weight, weight_scale, global_scale, start, end, x.dtype, validated=True)
            else:
                dense = decode_fp8_rows(weight, weight_scale, start, end, x.dtype, validated=True)
            parts.append(x @ dense.t())
        return torch.cat(parts, dim=-1)

    @staticmethod
    def backward(ctx, grad):
        weight, weight_scale, global_scale = ctx.saved_tensors
        # Accumulate row tiles in FP32 so each additional tile does not incur
        # an FP16 accumulation rounding. Numerical parity remains a gate.
        gx = None
        for start in range(0, weight.shape[0], ctx.rows):
            end = min(start + ctx.rows, weight.shape[0])
            if ctx.algorithm == 'nvfp4':
                dense = decode_nvfp4_rows(weight, weight_scale, global_scale, start, end, grad.dtype, validated=True)
            else:
                dense = decode_fp8_rows(weight, weight_scale, start, end, grad.dtype, validated=True)
            part = (grad[..., start:end] @ dense).float()
            gx = part if gx is None else gx + part
        return gx.to(grad.dtype), None, None, None, None, None


class _DecodedRowLinear(torch.autograd.Function):
    """Same tiled GEMMs and accumulation as _RowLinear, using frozen decoded rows."""
    @staticmethod
    def forward(ctx, x, dense, rows):
        ctx.save_for_backward(dense)
        ctx.rows = rows
        return torch.cat([x @ dense[s:s + rows].t() for s in range(0, dense.shape[0], rows)], dim=-1)

    @staticmethod
    def backward(ctx, grad):
        (dense,) = ctx.saved_tensors
        gx = None
        for s in range(0, dense.shape[0], ctx.rows):
            part = (grad[..., s:s + ctx.rows] @ dense[s:s + ctx.rows]).float()
            gx = part if gx is None else gx + part
        return gx.to(grad.dtype), None, None


class MixedLinear:
    """Opt-in experimental streaming linear for decoder projections or head.

    Supply already validated resident device tensors; validation here runs
    once at construction, never inside a forward/backward step. LoRA runs on
    the original input. A full HF loader and end-to-end checks remain required.
    """
    def __init__(self, weight, weight_scale, input_scale, algorithm, global_scale=None, lora=None, rows=1024, *, validated=False, decoded=None):
        scaled_e4m3, dynamic_block_quant = _modelopt_functions()
        if algorithm not in ('fp8', 'nvfp4') or rows < 1:
            raise ValueError('Unsupported mixed linear configuration')
        if not validated:
            _positive_scalar(input_scale, 'input_scale')
        if algorithm == 'nvfp4':
            if global_scale is None:
                raise ValueError('Missing global NVFP4 scale')
            if not validated:
                _positive_scalar(global_scale, 'global_scale')
            if weight.dtype != torch.uint8 or weight_scale.dtype != torch.float8_e4m3fn or weight.shape[1] % 8 or weight_scale.shape != (weight.shape[0], weight.shape[1] // 8):
                raise ValueError('Invalid NVFP4 tensor layout')
            if not validated:
                checked_scale = weight_scale.float()
                if not torch.isfinite(checked_scale).all() or not (checked_scale > 0).all():
                    raise ValueError('Invalid NVFP4 scales')
        else:
            if not validated:
                _positive_scalar(weight_scale, 'weight_scale')
            if weight.dtype != torch.float8_e4m3fn:
                raise ValueError('Invalid FP8 weights')
            global_scale = weight_scale  # unused by the FP8 path
        if any(t.device != weight.device for t in (weight_scale, input_scale, global_scale)):
            raise ValueError('Mixed linear tensors must be on one device')
        self.weight, self.weight_scale, self.global_scale = weight, weight_scale, global_scale
        self.amax = calibrated_input_amax(input_scale, algorithm)
        self.algorithm, self.lora, self.rows = algorithm, lora, rows
        if decoded is not None and (decoded.device != weight.device or decoded.dtype != torch.float16 or
                                    decoded.shape != (weight.shape[0], weight.shape[1] * (2 if algorithm == 'nvfp4' else 1))):
            raise ValueError('Invalid cached effective weight')
        self.decoded = decoded
        self._fp8, self._fp4 = scaled_e4m3, dynamic_block_quant

    def __call__(self, x):
        if self.algorithm == 'nvfp4':
            qx = self._fp4(x, 16, self.amax, None, (2, 1), (4, 3), None, None, True)
        else:
            qx = self._fp8(x, self.amax, None, 4, 3, None, True)
        y = (_DecodedRowLinear.apply(qx, self.decoded, self.rows) if self.decoded is not None and qx.dtype == self.decoded.dtype else
             _RowLinear.apply(qx, self.weight, self.weight_scale, self.global_scale, self.algorithm, self.rows))
        if self.lora is not None:
            a, b, scale = self.lora
            y = y + ((x @ a.to(x.dtype).t()) @ b.to(x.dtype).t()) * scale
        return y
