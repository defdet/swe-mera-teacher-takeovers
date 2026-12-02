"""Bounded group-wise terminal PTQ recovery; no whole-model CPU state copy."""
import json
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def checkpoint_assignment(module):
    """Rebuild ModelOpt's shared-buffer aliases after assigning native tensors."""
    from modelopt.torch.quantization.utils.shared_input import iter_shared_quant_states
    states=list(iter_shared_quant_states(module))
    guards=[(child,child.__dict__['_shared_quant_tied_attrs'])
            for child in module.modules() if child.__dict__.get('_shared_quant_tied_attrs')]
    for child,_ in guards:child.__dict__['_shared_quant_tied_attrs']=set()
    try:
        yield
        # Canonical state is nonpersistent; the checkpoint stores independent
        # member tensors. Use the owning state's restore API to re-tie them on
        # their restored execution device, rather than rebinding tied members.
        for state in states:state.restore_from_members()
    finally:
        for child,attributes in guards:child.__dict__['_shared_quant_tied_attrs']=attributes


def groups(model):
    layers=model.model.language_model.layers
    layer_ids={id(m) for layer in layers for m in layer.modules()}
    for i,layer in enumerate(layers):yield f'decoder-{i:04d}',layer
    for name,module in model.named_modules():
        if id(module) in layer_ids:continue
        if any(True for _ in module.parameters(recurse=False)) or any(True for _ in module.buffers(recurse=False)):
            yield 'external-'+name,module


def save_terminal(model,directory):
    import torch
    import modelopt.torch.opt as mto
    from modelopt.torch.quantization.utils.core_utils import enable_weight_access_and_writeback,module_name_maps
    from quantization.prepare import sha,atomic_json
    directory=Path(directory);directory.mkdir(exist_ok=False)
    torch.save(mto.modelopt_state(model),directory/'modelopt-state.pt')
    names=module_name_maps(model);manifest=[]
    for i,(name,module) in enumerate(groups(model)):
        path=directory/f'group-{i:05d}.pt'
        with enable_weight_access_and_writeback(module,model,names,writeback=False):
            state=module.state_dict() if name.startswith('decoder-') else {k:v for k,v in module.state_dict().items() if '.' not in k}
            if any(t.device.type=='meta' for t in state.values()):raise ValueError('Terminal group was not materialized: '+name)
            torch.save(state,path)
            del state
        manifest.append({'name':name,'file':path.name,'sha256':sha(path)})
    atomic_json(directory/'manifest.json',{'groups':manifest,'modelopt_state_sha256':sha(directory/'modelopt-state.pt')})


def restore_terminal(model,directory):
    import torch
    import modelopt.torch.opt as mto
    from modelopt.torch.quantization.utils.core_utils import enable_weight_access_and_writeback,module_name_maps
    from modelopt.torch.utils.network import get_module_device
    from modelopt.torch.quantization.plugins.accelerate import _get_offload_hook
    from quantization.prepare import sha
    directory=Path(directory);manifest=json.loads((directory/'manifest.json').read_text())
    if sha(directory/'modelopt-state.pt')!=manifest['modelopt_state_sha256']:raise ValueError('Terminal architecture state hash mismatch')
    mto.restore_from_modelopt_state(model,torch.load(directory/'modelopt-state.pt',map_location='cpu',weights_only=False))
    modules=dict(groups(model));names=module_name_maps(model);named=dict(model.named_modules())
    if set(modules)!={g['name'] for g in manifest['groups']}:raise ValueError('Terminal module groups changed')
    for row in manifest['groups']:
        path=directory/row['file']
        if sha(path)!=row['sha256']:raise ValueError('Terminal group hash mismatch')
        module=modules[row['name']]
        pending_hooks=[]
        # Architecture restore registers fresh quantizer buffers before their
        # backing values exist in this fresh loader. Materialize old weights
        # alone, assign the saved complete state, then restore recursive buffer
        # writeback before the context exits.
        for child in module.modules():
            if not hasattr(child,'_hf_hook'):continue
            hook=_get_offload_hook(child._hf_hook)
            if hook is not None:
                pending_hooks.append((hook,hook.offload_buffers,hook.place_submodules))
                hook.offload_buffers=False;hook.place_submodules=False
        with enable_weight_access_and_writeback(module,model,names):
            for hook,buffers,recurse in pending_hooks:
                hook.offload_buffers=buffers;hook.place_submodules=recurse
            device=get_module_device(module)
            # Standalone external quantizer groups have only buffers. Their
            # freshly restored architecture buffer can be CPU/meta even though
            # the owning head executes on CUDA; follow its nearest weight owner.
            if row['name'].startswith('external-') and not any(True for _ in module.parameters(recurse=False)):
                owner=row['name'].removeprefix('external-')
                while '.' in owner:
                    owner=owner.rsplit('.',1)[0]
                    parent=named[owner]
                    weight=getattr(parent,'weight',None)
                    if weight is not None and weight.device.type!='meta':device=weight.device;break
                    hook=getattr(parent,'_hf_hook',None)
                    execution=getattr(hook,'execution_device',None)
                    if execution is not None:device=execution;break
            weights=torch.load(path,map_location=device,weights_only=False)
            with checkpoint_assignment(module):
                if row['name'].startswith('decoder-'):module.load_state_dict(weights,strict=True,assign=True)
                else:
                    # These groups carry only this module's own state; quantizer
                    # children are independently restored by their own groups.
                    missing,unexpected=module.load_state_dict(weights,strict=False,assign=True)
                    if unexpected:raise ValueError('Unexpected terminal state keys')
            del weights
    return model
