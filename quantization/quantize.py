"""Native-ID full-model PTQ entry point. Run only after the resource/pilot gates.

CPU-resident weights use Accelerate's supported layer materialization. Activation
banks are disk-streamed by the guarded ModelOpt 0.48 adapter, including resume.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import inspect
import json
import os
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantization.prepare import sha, atomic_json

RECIPE = 'models/Qwen/Qwen3.8-27B/ptq/nvfp4_w4a4_mlp_fp8_attn_local_hessian'


def run_body(a):
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen
    from modelopt.recipe import load_recipe
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint
    from quantization.activation_store import install_activation_store

    if importlib.metadata.version('nvidia-modelopt') != '0.48.0':
        raise ValueError('Only the audited ModelOpt 0.48.0 is accepted')
    if not torch.cuda.is_available() or torch.cuda.device_count() != a.gpus:
        raise ValueError('Docker must expose exactly the assigned GPU count')
    torch.manual_seed(1234)
    from quantization.backend import force_reference_backend
    reference_backend=force_reference_backend()
    source, calibration, out = map(lambda x:Path(x).resolve(), (a.model,a.calibration,a.out))
    pm = json.loads((source/'preparation-manifest.json').read_text())
    cm = json.loads((calibration/'manifest.json').read_text())
    from quantization.integrity import verify_files,json_safe
    verify_files(source,pm['files'],workers=4)
    if sha(calibration/'windows.jsonl') != cm['windows_sha256']: raise ValueError('Calibration hash mismatch')
    if not a.pilot and (cm['count'],cm['length'],cm['seed']) != (2048,2048,1234):
        raise ValueError('Final calibration requires 2048x2048 seed1234')
    if a.pilot and not 1 <= a.pilot <= cm['count']: raise ValueError('Invalid pilot size')
    recipe = load_recipe(RECIPE)
    config = recipe.quantize.model_dump()
    inputs = {'preparation_manifest_sha256':sha(source/'preparation-manifest.json'),
              'calibration_manifest_sha256':sha(calibration/'manifest.json'),
              'software':{p:importlib.metadata.version(p) for p in ['nvidia-modelopt','torch','transformers','accelerate','safetensors']},
              'image_id':os.environ['QUANT_IMAGE_ID'],
              'recipe':RECIPE,'resolved_recipe':config,'pilot':a.pilot,
              'gpu_count':a.gpus,'gpu_memory_gib':a.gpu_memory_gib,'cpu_memory_gib':a.cpu_memory_gib,
              'baseline_only':a.baseline_only,'disk_offload':a.disk_offload,
              'code':{n:sha(Path(__file__).parent/n) for n in ['quantize.py','prepare.py','activation_store.py','backend.py','checkpoint.py','audit_quantization.py','export_compat.py','head_cache.py','weight_store.py','integrity.py','buffer_offload.py','packing.py']}}
    inputs=json.loads(json.dumps(inputs))
    if out.exists():
        state=json.loads((out/'run-state.json').read_text())
        if state['inputs'] != inputs: raise ValueError('Resume inputs changed')
        if state['stage']=='complete': raise ValueError('Completed output already exists')
        if state['stage'] in ('saving-terminal','calibrated','exporting') and not (out/'terminal-checkpoint/manifest.json').exists():
            raise ValueError('Terminal recovery checkpoint incomplete; preserve partial state for explicit recovery')
    else:
        out.mkdir(parents=True)
        state={'inputs':inputs,'stage':'validated'}
        atomic_json(out/'run-state.json',state)
    config['algorithm']['layerwise']['checkpoint_dir']=str(out/'layerwise-checkpoints')
    atomic_json(out/'resolved-recipe.json',config)
    atomic_json(out/'reference-backend.json',reference_backend)
    maximum={i:f'{a.gpu_memory_gib}GiB' for i in range(a.gpus)}
    maximum['cpu']=f'{a.cpu_memory_gib}GiB'
    placement='auto'
    if a.disk_offload:
        if a.gpus!=1:raise ValueError('Reviewed disk placement currently requires one assigned GPU')
        placement={'model.language_model.embed_tokens':0,'model.language_model.layers':'disk',
            'model.language_model.norm':0,'model.language_model.rotary_emb':0,'lm_head':0,'model.visual':'disk'}
    # The derivative has no inherited source quantization metadata. Full outer
    # model names preserve the published recipe's language_model/lm_head rules.
    model,loading_info=Qwen3_5ForConditionalGeneration.from_pretrained(source,
        dtype=torch.float16, device_map=placement, max_memory=maximum,
        offload_folder=str(out/'weight-offload'),offload_state_dict=True,
        low_cpu_mem_usage=True,attn_implementation='eager',local_files_only=True,output_loading_info=True,offload_buffers=a.disk_offload)
    loading_info=json_safe(loading_info)
    atomic_json(out/'loading-info.json',loading_info)
    if loading_info.get('missing_keys') or loading_info.get('mismatched_keys') or loading_info.get('error_msgs'):
        raise ValueError('Prepared model load has missing/mismatched/error keys; see loading-info.json')
    unexpected=loading_info.get('unexpected_keys',[])
    if any(not k.startswith('mtp.') for k in unexpected):
        raise ValueError('Unexpected non-MTP source weights; see loading-info.json')
    source_index=source/'model.safetensors.index.json'
    if source_index.exists():source_keys=set(json.loads(source_index.read_text())['weight_map'])
    else:
        from safetensors import safe_open
        source_shards=list(source.glob('*.safetensors'))
        if len(source_shards)!=1:raise ValueError('Unindexed checkpoint must contain exactly one safetensors shard')
        with safe_open(source_shards[0],framework='pt',device='cpu') as f:source_keys=set(f.keys())
    source_mtp={key for key in source_keys if key.startswith('mtp.')}
    uninstantiated_mtp=sorted(source_mtp-set(model.state_dict()))
    atomic_json(out/'uninstantiated-mtp.json',{'keys':uninstantiated_mtp,'source_mtp_keys':sorted(source_mtp),'policy':'Preserve original FP16 MTP tensors through pinned ModelOpt read_unplaced_weights exporter; audit independently of ignored unexpected-key warnings'})
    model.eval(); model.config.use_cache=False
    if a.disk_offload:
        from quantization.buffer_offload import enable_quantizer_buffer_offload
        atomic_json(out/'buffer-offload-hooks.json',enable_quantizer_buffer_offload(model))
    # Nonpersistent rotary buffers must follow their own dispatch hook. In a
    # multi-GPU map that hook can send inputs to the last decoder's device;
    # forcing the buffer to the embedding GPU then breaks the rotary matmul.
    rotary=model.model.language_model.rotary_emb
    rotary_device=getattr(getattr(rotary,'_hf_hook',None),'execution_device',None)
    if rotary_device is None:
        rotary_device=model.hf_device_map.get('model.language_model.rotary_emb',0)
    if str(rotary_device) in ('cpu','disk'):rotary_device=0
    if isinstance(rotary_device,int):rotary_device=f'cuda:{rotary_device}'
    rotary.to(torch.device(rotary_device))
    atomic_json(out/'device-map.json',{k:str(v) for k,v in model.hf_device_map.items()})
    telemetry=out/'telemetry.jsonl'
    layer_start={}
    layer_counts={}
    layer_seconds={}
    def memory_event(event, **extra):
        row={'time':time.time(),'event':event,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             'cuda':{str(i):{'allocated':torch.cuda.memory_allocated(i),'reserved':torch.cuda.memory_reserved(i),'peak':torch.cuda.max_memory_allocated(i)} for i in range(a.gpus)},**extra}
        row['decoder_quantizer_cuda_bytes']=sum(buffer.numel()*buffer.element_size()
            for name,module in model.named_modules() if 'language_model.layers.' in name and 'quantizer' in name
            for _,buffer in module.named_buffers(recurse=False) if buffer.device.type=='cuda')
        slice_path=Path('/sys/fs/cgroup/docker_limit.slice/memory.current')
        if slice_path.exists():row['slice_bytes']=int(slice_path.read_text())
        with open(telemetry,'a') as f:f.write(json.dumps(row)+'\n')
    for i,layer in enumerate(model.model.language_model.layers):
        def pre_hook(module,args,index=i):
            layer_start[index]=time.monotonic()
            if a.pilot or layer_counts.get(index,0)==0:memory_event('layer_enter',layer=index)
        def post_hook(module,args,result,index=i):
            duration=time.monotonic()-layer_start[index]
            layer_counts[index]=layer_counts.get(index,0)+1
            layer_seconds[index]=layer_seconds.get(index,0)+duration
            count=layer_counts[index]
            if a.pilot or count==1 or count%128==0:
                memory_event('layer_exit',layer=index,seconds=duration,forwards=count,total_seconds=layer_seconds[index])
        layer.register_forward_pre_hook(pre_hook)
        layer.register_forward_hook(post_hook)
    first_device=torch.device('cuda:0')
    total=a.pilot or cm['count']
    def forward_loop(m):
        with torch.no_grad(), open(calibration/'windows.jsonl') as f:
            for i,line in enumerate(f):
                if i >= total: break
                record=json.loads(line); ids=record['input_ids']
                if len(ids)!=cm['length']: raise ValueError('Wrong native-ID window length')
                tokens=torch.tensor([ids],dtype=torch.long,device=first_device)
                # Keep all positions: the published head activation calibration
                # must observe the complete 2048-token native-ID window.
                result=m(input_ids=tokens,attention_mask=torch.ones_like(tokens),
                         use_cache=False,logits_to_keep=0)
                if result is not None and not torch.isfinite(result.logits).all(): raise ValueError('Nonfinite logits')
                del result,tokens
    for i in range(a.gpus): torch.cuda.reset_peak_memory_stats(i)
    start=time.monotonic()
    def fixed_window_diagnostic(m):
        with torch.no_grad(),open(calibration/'windows.jsonl') as f:
            native=json.loads(next(f))['input_ids']
            tokens=torch.tensor([native],dtype=torch.long,device=first_device)
            result=m(input_ids=tokens,attention_mask=torch.ones_like(tokens),use_cache=False,logits_to_keep=0)
            logits=result.logits
            if not torch.isfinite(logits).all():raise ValueError('Fixed training-window logits nonfinite')
            logprobs=[];digest=hashlib.sha256()
            for pos in range(0,len(native)-1,32):
                end=min(pos+32,len(native)-1)
                chunk=logits[0,pos:end].float()
                target=tokens[0,pos+1:end+1].to(chunk.device)
                lp=chunk.gather(1,target[:,None]).squeeze(1)-torch.logsumexp(chunk,dim=-1)
                logprobs.extend(lp.cpu().tolist())
                digest.update(logits[0,pos:end].detach().cpu().contiguous().numpy().tobytes())
                del chunk,lp
            return {'window_sha256':hashlib.sha256(json.dumps(native,separators=(',',':')).encode()).hexdigest(),
                    'logits_prefix_sha256':digest.hexdigest(),'logits_shape':list(logits.shape),
                    'target_logprobs':logprobs,'mean_next_token_nll':-sum(logprobs)/len(logprobs)}
    # One complete fixed training window must pass before any quantizer is installed.
    if state['stage']=='validated':
        memory_event('baseline_start')
        atomic_json(out/'baseline.json',fixed_window_diagnostic(model))
        memory_event('baseline_complete')
    if a.baseline_only:
        state['stage']='baseline_complete';atomic_json(out/'run-state.json',state)
        atomic_json(out/'layer-timing-summary.json',{'counts':layer_counts,'seconds':layer_seconds})
        return
    from quantization.checkpoint import save_terminal,restore_terminal
    from quantization.audit_quantization import audit_model,audit_export
    from quantization.head_cache import cache_output_head
    if state['stage'] in ('saving-terminal','calibrated','exporting'):
        model=restore_terminal(model,out/'terminal-checkpoint')
    else:
        state['stage']='calibrating'; atomic_json(out/'run-state.json',state)
        with install_activation_store(out/'activation-store'),cache_output_head():
            model=mtq.quantize(model,config,forward_loop=forward_loop)
        if a.disk_offload:
            from quantization.buffer_offload import quantizer_buffer_residency
            atomic_json(out/'post-calibration-buffer-residency.json',quantizer_buffer_residency(model,require_offloaded=True))
        atomic_json(out/'quantizer-assignment.json',audit_model(model))
        state['stage']='saving-terminal';atomic_json(out/'run-state.json',state)
        memory_event('terminal_checkpoint_start')
        save_terminal(model,out/'terminal-checkpoint')
        memory_event('terminal_checkpoint_complete')
        state['stage']='calibrated';atomic_json(out/'run-state.json',state)
    gc.collect(); torch.cuda.empty_cache()
    diagnostic=fixed_window_diagnostic(model)
    baseline=json.loads((out/'baseline.json').read_text())
    if diagnostic['window_sha256']!=baseline['window_sha256']:raise ValueError('Diagnostic window changed')
    deltas=[q-b for q,b in zip(diagnostic['target_logprobs'],baseline['target_logprobs'])]
    diagnostic['mean_target_logprob_delta']=sum(deltas)/len(deltas)
    diagnostic['mean_abs_target_logprob_delta']=sum(abs(d) for d in deltas)/len(deltas)
    diagnostic['mean_next_token_nll_delta']=diagnostic['mean_next_token_nll']-baseline['mean_next_token_nll']
    atomic_json(out/'quantized-training-window-diagnostic.json',diagnostic)
    state['stage']='exporting'; atomic_json(out/'run-state.json',state)
    export=out/'hf-export'
    attempt=1
    while export.exists():
        attempt+=1;export=out/f'hf-export-attempt-{attempt}'
    assignment=audit_model(model)
    from quantization.export_compat import export_input_device
    with export_input_device(),cache_output_head():export_hf_checkpoint(model,dtype=torch.float16,export_dir=export,save_modelopt_state=False,max_shard_size='2GB')
    atomic_json(out/'export-audit.json',audit_export(export,assignment))
    support_names={'tokenizer.json','tokenizer_config.json','tokenizer.model',
                   'special_tokens_map.json','added_tokens.json','vocab.json','merges.txt',
                   'chat_template.jinja','preprocessor_config.json','processor_config.json',
                   'video_preprocessor_config.json'}
    support={name:digest for name,digest in pm['files'].items() if name in support_names}
    for name,digest in support.items():
        if not (export/name).is_file() or sha(export/name)!=digest:
            raise ValueError('Export missing/changed tokenizer, template or processor file: '+name)
    atomic_json(out/'support-files-audit.json',{'passed':True,'files':support})
    if source_mtp:
        from safetensors import safe_open
        exported=set()
        for shard in export.glob('*.safetensors'):
            with safe_open(shard,framework='pt',device='cpu') as f:exported.update(f.keys())
        if source_mtp-exported:raise ValueError('Exporter dropped source MTP tensors')
    files={str(p.relative_to(export)):sha(p) for p in sorted(export.rglob('*')) if p.is_file()}
    atomic_json(out/'export-manifest.json',{'inputs':inputs,'export_directory':str(export),'files':files,'seconds':time.monotonic()-start,
        'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'cuda_peak_bytes':{str(i):torch.cuda.max_memory_allocated(i) for i in range(a.gpus)}})
    state['stage']='complete'; atomic_json(out/'run-state.json',state)
    atomic_json(out/'layer-timing-summary.json',{'counts':layer_counts,'seconds':layer_seconds})


def run(a):
    if a.disk_offload and not a.baseline_only:
        from quantization.weight_store import install_disk_weight_writeback
        destination=Path(a.out).resolve()
        with install_disk_weight_writeback(destination.parent/(destination.name+'-weight-overlay')):
            return run_body(a)
    return run_body(a)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['model','calibration','out']:p.add_argument('--'+n,required=True)
    p.add_argument('--gpus',type=int,required=True)
    p.add_argument('--gpu-memory-gib',type=int,default=5)
    p.add_argument('--cpu-memory-gib',type=int,default=64)
    p.add_argument('--pilot',type=int,default=0)
    p.add_argument('--baseline-only',action='store_true')
    p.add_argument('--disk-offload',action='store_true')
    run(p.parse_args())
