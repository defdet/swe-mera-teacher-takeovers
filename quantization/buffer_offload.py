"""Include newly registered quantizer children in Accelerate's disk lifecycle."""


def enable_quantizer_buffer_offload(model):
    import torch
    from modelopt.torch.quantization.plugins.accelerate import _get_offload_hook
    changed=[]
    for name,module in model.named_modules():
        if not isinstance(module,torch.nn.Linear) or not hasattr(module,'_hf_hook'):continue
        hook=_get_offload_hook(module._hf_hook)
        if hook is None:continue
        if not hasattr(hook.weights_map,'dataset') or not hasattr(hook.weights_map.dataset,'index'):
            raise RuntimeError('Quantizer buffer offload requires a disk-indexed weights loader')
        hook.offload_buffers=True
        hook.place_submodules=True
        changed.append(name)
    return {'linear_hooks_with_recursive_buffer_offload':changed}


def quantizer_buffer_residency(model,require_offloaded=False):
    rows={};cuda=0
    for name,module in model.named_modules():
        if 'language_model.layers.' not in name or 'quantizer' not in name:continue
        for key,value in module.named_buffers(recurse=False):
            rows[name+'.'+key]={'device':str(value.device),'bytes':value.numel()*value.element_size()}
            if value.device.type=='cuda':cuda+=value.numel()*value.element_size()
    if require_offloaded and cuda:raise RuntimeError(f'Completed decoder quantizer buffers retained {cuda} CUDA bytes')
    return {'cuda_bytes':cuda,'buffers':rows}
