"""Synthetic mixed Qwen HF export schema smoke; never final calibration."""
import atexit,inspect,json,sys,time,traceback
from contextlib import ExitStack
from pathlib import Path
import torch
import transformers.models.qwen3_5.modeling_qwen3_5 as q
from transformers import Qwen3_5Config,Qwen3_5TextConfig,Qwen3_5ForConditionalGeneration
from modelopt.recipe import load_recipe
import modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quantization.activation_store import install_activation_store
from quantization.backend import force_reference_backend
from quantization.checkpoint import save_terminal,restore_terminal
from quantization.audit_quantization import audit_model,audit_export
from quantization.export_compat import export_input_device
from quantization.head_cache import cache_output_head
from quantization.weight_store import install_disk_weight_writeback
from quantization.buffer_offload import enable_quantizer_buffer_offload,quantizer_buffer_residency
out=Path(sys.argv[1]);out.mkdir(exist_ok=False,parents=True)
backend=force_reference_backend()
torch.manual_seed(1234)
t=Qwen3_5TextConfig(hidden_size=64,intermediate_size=128,num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,head_dim=16,vocab_size=256,linear_num_key_heads=2,linear_num_value_heads=4,linear_key_head_dim=16,linear_value_head_dim=16,max_position_embeddings=4096,layer_types=['linear_attention']*3+['full_attention'],partial_rotary_factor=0.5)
c=Qwen3_5Config(text_config=t.to_dict(),vision_config={'depth':1,'hidden_size':64,'intermediate_size':128,'num_heads':4,'out_hidden_size':64,'deepstack_visual_indexes':[]})
c._attn_implementation='eager'
m=Qwen3_5ForConditionalGeneration(c).half().cuda().eval()
disk='--disk-offload' in sys.argv[2:]
offload_buffers='--offload-buffers' in sys.argv[2:]
offload='--cpu-offload' in sys.argv[2:] or disk
stack=ExitStack();atexit.register(stack.close)
if disk:stack.enter_context(install_disk_weight_writeback(out/'weight-overlay'))
if offload:
 m.save_pretrained(out/'initial-fp16',safe_serialization=True)
 del m;torch.cuda.empty_cache()
 placement={'model.language_model.embed_tokens':0,'model.language_model.layers':'disk' if disk else 'cpu','model.language_model.norm':0,'model.language_model.rotary_emb':0,'lm_head':0,'model.visual':'disk' if disk else 'cpu'}
 m=Qwen3_5ForConditionalGeneration.from_pretrained(out/'initial-fp16',dtype=torch.float16,device_map=placement,offload_folder=out/'offload-first',offload_buffers=offload_buffers,attn_implementation='eager',local_files_only=True).eval()
 if offload_buffers:enable_quantizer_buffer_offload(m)
ids=torch.randint(0,256,(1,32),device='cuda',generator=torch.Generator(device='cuda').manual_seed(2468))
def loop(model):
 with torch.no_grad():
  result=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
  if result is not None and not torch.isfinite(result.logits).all():raise ValueError('Nonfinite synthetic output')
loop(m)
r=load_recipe('models/Qwen/Qwen3.8-27B/ptq/nvfp4_w4a4_mlp_fp8_attn_local_hessian')
if disk:
 reference=Qwen3_5ForConditionalGeneration.from_pretrained(out/'initial-fp16',dtype=torch.float16,device_map={'':0},attn_implementation='eager',local_files_only=True).eval()
 with install_activation_store(out/'reference-activation-store'),cache_output_head():reference=mtq.quantize(reference,r.quantize,forward_loop=loop)
 save_terminal(reference,out/'resident-reference-terminal')
 with torch.no_grad():reference_logits=reference(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits.cpu()
 del reference;torch.cuda.empty_cache()
with install_activation_store(out/'activation-store'),cache_output_head():m=mtq.quantize(m,r.quantize,forward_loop=loop)
if offload_buffers:
 residency=quantizer_buffer_residency(m,require_offloaded=True)
 (out/'buffer-residency.json').write_text(json.dumps(residency,indent=2)+'\n')
loop(m)
assignment=audit_model(m)
with torch.no_grad():before=m(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits
save_terminal(m,out/'terminal')
if disk:
 first=json.loads((out/'resident-reference-terminal/manifest.json').read_text())['groups']
 second=json.loads((out/'terminal/manifest.json').read_text())['groups']
 assert [v['name'] for v in first]==[v['name'] for v in second]
 for a,b in zip(first,second):
  av=torch.load(out/'resident-reference-terminal'/a['file'],map_location='cpu',weights_only=False)
  bv=torch.load(out/'terminal'/b['file'],map_location='cpu',weights_only=False)
  assert av.keys()==bv.keys()
  for k in av:torch.testing.assert_close(av[k],bv[k],rtol=0,atol=0,msg=a['name']+'.'+k)
 torch.testing.assert_close(reference_logits,before.cpu(),rtol=0,atol=0)
if offload:
 fresh=Qwen3_5ForConditionalGeneration.from_pretrained(out/'initial-fp16',dtype=torch.float16,device_map=placement,offload_folder=out/'offload-second',offload_buffers=offload_buffers,attn_implementation='eager',local_files_only=True).eval()
 if offload_buffers:enable_quantizer_buffer_offload(fresh)
else:fresh=Qwen3_5ForConditionalGeneration(c).half().cuda().eval()
fresh=restore_terminal(fresh,out/'terminal')
with torch.no_grad():after=fresh(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits
if offload_buffers:quantizer_buffer_residency(fresh,require_offloaded=True)
if not torch.equal(before,after):raise ValueError('Terminal checkpoint restore not bit exact')
del fresh,before,after
with export_input_device(),cache_output_head():export_hf_checkpoint(m,dtype=torch.float16,export_dir=out/'hf-export',save_modelopt_state=False,max_shard_size='100MB')
if offload_buffers:quantizer_buffer_residency(m,require_offloaded=True)
config=json.loads((out/'hf-export/config.json').read_text())
audit=audit_export(out/'hf-export',assignment)
(out/'export-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
(out/'result.json').write_text(json.dumps({'passed_export':True,'cpu_offload':offload,'disk_offload':disk,'resident_disk_state_logits_bit_exact':disk,'terminal_restore_bit_exact':True,'config':config,'peak_bytes':torch.cuda.max_memory_allocated()},indent=2)+'\n')
print('EXPORT_PASSED',flush=True)
