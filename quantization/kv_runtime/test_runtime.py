import json, os, tempfile
from pathlib import Path
import torch
import kv_runtime as k
class Impl: pass
class Layer:
    layer_name='model.layers.3.self_attn.attn'
    kv_cache_dtype='fp8'
    impl=Impl()
    _q_scale=torch.tensor(1.)
    _k_scale=torch.tensor(1.)
    _v_scale=torch.tensor(1.)
    _k_scale_cpu=torch.tensor(1.)
    _v_scale_cpu=torch.tensor(1.)
with tempfile.TemporaryDirectory() as d:
    k.DIR=Path(d)
    path=Path(d)/'scales.json'
    path.write_text(json.dumps({'format':'swemera-kv-scales-v1','layers':{Layer.layer_name:{'q':0.25,'k':0.5,'v':0.125}}}))
    os.environ['SWEMERA_KV_SCALES']=str(path)
    k.install_scales(Layer(),Layer.layer_name)
    row=json.loads(next((Path(d)/'readback').glob('*.json')).read_text())
    assert row['k']['device']==row['k']['float']==row['k']['cpu']==0.5
    print('scale injection/readback passed')
    import vllm.model_executor.layers.attention.attention as attn
    old_context=attn.get_attention_context
    try:
        attn.get_attention_context=lambda name: (object(),None,None,torch.tensor([10, -1, 11]))
        (Path(d)/'OBSERVE').touch()
        (Path(d)/'FLUSH').touch()
        k._state.clear()
        q=torch.tensor([[2.], [999.], [4.]])
        k.observe(Layer(),Layer.layer_name,q,q*2,q*3)
        row=json.loads(next((Path(d)/'stats').glob('*.json')).read_text())
        assert row['tokens']==2 and row['amax']=={'q':4.,'k':8.,'v':12.}
        k.observe(Layer(),Layer.layer_name,q/2,q,q*1.5)
        row=json.loads(next((Path(d)/'stats').glob('*.json')).read_text())
        assert row['tokens']==4 and row['amax']['v']==12.
        print('valid slots and cumulative maxima passed')
    finally:
        attn.get_attention_context=old_context
