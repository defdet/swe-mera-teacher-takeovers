"""Bound Qwen export memory and place its unchanged probe on the input device."""
from contextlib import contextmanager
import inspect


@contextmanager
def export_input_device():
    import torch
    import modelopt.torch.export.unified_export_hf as exporter
    original=exporter._llm_dummy_forward
    original_offload_check=exporter.has_accelerate_offload
    source=inspect.getsource(original)
    if 'torch.ones([1, 2], dtype=torch.long).to(model.device)' not in source:
        raise RuntimeError('Installed ModelOpt export dummy-forward implementation changed')
    def wrapped(model):
        if type(model).__name__!='Qwen3_5ForConditionalGeneration':return original(model)
        device=model.model.language_model.embed_tokens.weight.device
        if device.type=='meta':device=torch.device('cuda:0')
        # Same fixed [1, 1] IDs as pinned source, with only device placement
        # corrected for a model whose first (unused visual) parameter is meta.
        model(torch.ones([1,2],dtype=torch.long,device=device),use_cache=False)
    exporter._llm_dummy_forward=wrapped
    # GPU-only Accelerate dispatch otherwise selects the whole-model export
    # dictionary. Use the same pinned streaming exporter exercised by our disk
    # route, including its explicit resident-parameter handling. Packing and
    # quantization math are unchanged; the shard writer bounds host copies.
    def streaming(model):
        return type(model).__name__=='Qwen3_5ForConditionalGeneration' or original_offload_check(model)
    exporter.has_accelerate_offload=streaming
    from quantization.packing import bounded_nvfp4_packing
    try:
        with bounded_nvfp4_packing():yield
    finally:
        exporter._llm_dummy_forward=original
        exporter.has_accelerate_offload=original_offload_check
