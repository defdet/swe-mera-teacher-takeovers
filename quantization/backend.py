"""Select the installed Transformers PyTorch reference implementations on SM75."""
import hashlib
import inspect


def force_reference_backend():
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen
    evidence={}
    for name in ['causal_conv1d_fn','causal_conv1d_update','torch_chunk_gated_delta_rule','torch_recurrent_gated_delta_rule']:
        reference=inspect.unwrap(getattr(qwen,name))
        setattr(qwen,name,reference)
        evidence[name]={'module':reference.__module__, 'source_sha256':hashlib.sha256(inspect.getsource(reference).encode()).hexdigest()}
    return evidence
