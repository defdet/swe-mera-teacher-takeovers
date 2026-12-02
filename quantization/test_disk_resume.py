"""Fresh-process interrupted layerwise recovery with disk weights and buffers."""
import argparse
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def worker(root,output,interrupt):
    from argparse import Namespace
    from quantization.quantize import run
    from modelopt.torch.quantization.utils.layerwise_calib import _CheckpointState
    original=_CheckpointState.save
    def save(self,layer_idx,*args,**kwargs):
        result=original(self,layer_idx,*args,**kwargs)
        if interrupt and layer_idx==1:raise RuntimeError('intentional disk checkpoint interruption')
        return result
    _CheckpointState.save=save
    try:
        run(Namespace(model=str(root/'SYNTHETIC-model'),calibration=str(root/'SYNTHETIC-calibration'),out=str(output),
            gpus=1,gpu_memory_gib=5,cpu_memory_gib=1,pilot=4,baseline_only=False,disk_offload=True))
    except RuntimeError as error:
        if not interrupt or str(error)!='intentional disk checkpoint interruption':raise
        manifest=json.loads((output/'layerwise-checkpoints/manifest.json').read_text())
        assert manifest['last_completed_layer']==1 and manifest['num_layers']==5
        print('INTENTIONAL_DISK_INTERRUPT_COMMITTED',flush=True)
    else:
        if interrupt:raise AssertionError('Requested interruption did not occur')
    finally:_CheckpointState.save=original


def compare(root):
    import torch
    from safetensors import safe_open
    first,second=root/'uninterrupted',root/'resumed'
    for output in (first,second):
        assert json.loads((output/'run-state.json').read_text())['stage']=='complete'
        assert json.loads((output/'post-calibration-buffer-residency.json').read_text())['cuda_bytes']==0
    a=json.loads((first/'terminal-checkpoint/manifest.json').read_text())['groups']
    b=json.loads((second/'terminal-checkpoint/manifest.json').read_text())['groups']
    assert [r['name'] for r in a]==[r['name'] for r in b]
    for x,y in zip(a,b):
        av=torch.load(first/'terminal-checkpoint'/x['file'],map_location='cpu',weights_only=False)
        bv=torch.load(second/'terminal-checkpoint'/y['file'],map_location='cpu',weights_only=False)
        assert av.keys()==bv.keys()
        for key in av:torch.testing.assert_close(av[key],bv[key],rtol=0,atol=0,msg=x['name']+'.'+key)
    da=json.loads((first/'quantized-training-window-diagnostic.json').read_text())
    db=json.loads((second/'quantized-training-window-diagnostic.json').read_text())
    assert da==db,'Resumed logits/likelihood diagnostic changed'
    def tensors(output):
        result={}
        export=Path(json.loads((output/'export-manifest.json').read_text())['export_directory'])
        for shard in export.glob('*.safetensors'):
            with safe_open(shard,framework='pt',device='cpu') as f:
                result.update({k:f.get_tensor(k) for k in f.keys()})
        return result
    ta,tb=tensors(first),tensors(second)
    assert ta.keys()==tb.keys()
    for key in ta:assert torch.equal(ta[key].reshape(-1).view(torch.uint8),tb[key].reshape(-1).view(torch.uint8)),key
    (root/'disk-resume-result.json').write_text(json.dumps({'passed':True,
        'comparison':'fresh-process intermediate disk checkpoint resume is bit-exact in all terminal tensors, logits/likelihood and packed export tensors',
        'checkpoint_after_decoder':1,'decoder_quantizer_cuda_bytes':0})+'\n')
    print('DISK_INTERMEDIATE_RESUME_PASSED',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['build','worker','compare']);p.add_argument('root',type=Path);p.add_argument('--output',type=Path);p.add_argument('--interrupt',action='store_true');a=p.parse_args()
    if a.action=='build':
        from quantization.test_entrypoint import build
        build(a.root)
    elif a.action=='worker':worker(a.root,a.output,a.interrupt)
    else:compare(a.root)
