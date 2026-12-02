"""Stock versus cached-head Qwen calibration, including resume into the head."""
import json
import sys
from contextlib import nullcontext
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from transformers import Qwen3_5Config,Qwen3_5TextConfig,Qwen3_5ForConditionalGeneration
from modelopt.recipe import load_recipe
import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.utils.layerwise_calib import _CheckpointState
from quantization.activation_store import install_activation_store
from quantization.backend import force_reference_backend
from quantization.head_cache import cache_output_head


def build():
    torch.manual_seed(1234)
    t=Qwen3_5TextConfig(hidden_size=64,intermediate_size=128,num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,head_dim=16,vocab_size=256,linear_num_key_heads=2,linear_num_value_heads=4,linear_key_head_dim=16,linear_value_head_dim=16,max_position_embeddings=4096,layer_types=['linear_attention']*3+['full_attention'],partial_rotary_factor=0.5)
    c=Qwen3_5Config(text_config=t.to_dict(),vision_config={'depth':1,'hidden_size':64,'intermediate_size':128,'num_heads':4,'out_hidden_size':64,'deepstack_visual_indexes':[]})
    c._attn_implementation='eager'
    return Qwen3_5ForConditionalGeneration(c).half().cuda().eval()


def run(out,head,interrupt=False):
    model=build()
    generator=torch.Generator(device='cuda').manual_seed(2468)
    batches=[torch.randint(0,256,(1,32),device='cuda',generator=generator) for _ in range(3)]
    recipe=load_recipe('models/Qwen/Qwen3.8-27B/ptq/nvfp4_w4a4_mlp_fp8_attn_local_hessian').quantize.model_dump()
    recipe['algorithm']['layerwise']['checkpoint_dir']=str(out/'checkpoint')
    def forward(m):
        with torch.no_grad():
            for ids in batches:m(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
    original=_CheckpointState.save
    def save(self,layer_idx,*args,**kwargs):
        result=original(self,layer_idx,*args,**kwargs)
        if interrupt and layer_idx==3:raise RuntimeError('intentional head-boundary interruption')
        return result
    _CheckpointState.save=save
    try:
        with install_activation_store(out/'banks'),cache_output_head() if head else nullcontext():
            try:model=mtq.quantize(model,recipe,forward_loop=forward)
            except RuntimeError as error:
                if interrupt and str(error)=='intentional head-boundary interruption':return None
                raise
    finally:_CheckpointState.save=original
    with torch.no_grad():logits=model(input_ids=batches[0],attention_mask=torch.ones_like(batches[0]),use_cache=False).logits.detach().cpu()
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    return state,logits


def compare(a,b):
    if set(a[0])!=set(b[0]):raise ValueError('State key sets changed')
    for key,value in a[0].items():torch.testing.assert_close(value,b[0][key],rtol=0,atol=0,msg=key)
    torch.testing.assert_close(a[1],b[1],rtol=0,atol=0)


if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    force_reference_backend()
    stock=run(out/'stock',False)
    cached=run(out/'cached',True)
    compare(stock,cached)
    assert run(out/'resumed',True,interrupt=True) is None
    resumed=run(out/'resumed',True)
    compare(cached,resumed)
    (out/'result.json').write_text(json.dumps({'passed':True,'state_and_logits':'bit exact stock / head cached / resumed into output head','samples':3,'tokens':32})+'\n')
    print('HEAD_CACHE_PASSED',flush=True)
