"""Independent smoke diagnostics on the real fixed action contexts."""
import hashlib
import re
import math
import os
from rsi_common import digest, read, require

def tensor_sha(tensor):
    import torch
    data=tensor.detach().to('cpu').contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()

def loaded_slot(engine, expected_path):
    from safetensors import safe_open
    import torch
    core=engine.llm.llm_engine.engine_core.engine_core
    runner=core.model_executor.driver_worker.worker.model_runner
    model=runner.get_model() if hasattr(runner,'get_model') else runner.model
    expected_config=read(expected_path/'adapter_config.json')
    scale=expected_config['lora_alpha']/expected_config['r']
    results={}; mismatches=[]
    names={'qkv_proj':('q_proj','k_proj','v_proj'),'gate_up_proj':('gate_proj','up_proj')}
    with safe_open(expected_path/'adapter_model.safetensors',framework='pt',device='cpu') as source:
        keys=set(source.keys())
        for name,module in model.named_modules():
            if not (hasattr(module,'lora_a_stacked') and hasattr(module,'lora_b_stacked')):continue
            stem,_,part=name.rpartition('.')
            layer=re.search(r'(?:^|\.)(layers\.\d+\.(?:mlp|self_attn))$',stem)
            if layer is None:continue
            targets=names.get(part,(part,))
            for i,target in enumerate(targets):
                for side,stack in (('A',module.lora_a_stacked),('B',module.lora_b_stacked)):
                    key='base_model.model.model.'+layer[1]+'.'+target+'.lora_'+side+'.weight'
                    device_tensor=stack[i][0,0]
                    require(device_tensor.is_cuda and device_tensor.device.index==0 and device_tensor.dtype==torch.bfloat16,
                            'unexpected LoRA slot placement')
                    expected=source.get_tensor(key).to(device_tensor.dtype)
                    if side=='B':expected.mul_(scale)
                    require(tuple(device_tensor.shape)==tuple(expected.shape),'GPU slot shape differs: '+key)
                    fingerprint=tensor_sha(device_tensor)
                    if tensor_sha(expected)!=fingerprint:mismatches.append(key)
                    results[key]=fingerprint
        require(set(results)==keys and len(results)>0,'incomplete GPU adapter coverage')
    return dict(tensors=len(results),sha256=digest(results),mismatches=mismatches)


def probe_batch(engine, contexts, token_lists=None):
    from vllm import SamplingParams
    answers=[]
    for start in range(0,len(contexts),16):
        batch=contexts[start:start+16]
        params=[]
        for j,_ in enumerate(batch,start):
            ids=token_lists[j] if token_lists is not None else None
            params.append(SamplingParams(n=1,temperature=1.,top_p=1.,top_k=-1,max_tokens=1,
                          logprobs=len(ids) if ids is not None else 16,logprob_token_ids=ids,seed=17))
        prompts=[{'prompt_token_ids':ctx} for ctx in batch]
        outputs=engine.llm.generate(prompts,params,lora_request=engine.adapter,use_tqdm=False)
        for j,(result,ctx) in enumerate(zip(outputs,batch,strict=True),start):
            require(list(result.prompt_token_ids)==ctx and result.lora_request.lora_int_id==engine.adapter.lora_int_id,
                    'cold-reference context or adapter differs')
            probs=result.outputs[0].logprobs[0]
            if token_lists is None:
                choices=sorted(probs,key=lambda t:(-probs[t].logprob,t))[:16]
                require(len(choices)==16,'incomplete reference token choices')
                answers.append(choices)
            else:
                values=[float(probs[t].logprob) for t in token_lists[j]]
                require(all(math.isfinite(v) for v in values),'nonfinite probability')
                mean=sum(values)/len(values)
                answers.extend(v-mean for v in values)
    return answers

def stable_mean(samples):
    return [sum(col)/len(col) for col in zip(*samples,strict=True)]

def classify(vec,a,b):
    delta=[y-x for x,y in zip(a,b,strict=True)]
    scale=sum(d*d for d in delta)
    require(scale>0 and math.isfinite(scale),'independent reference policies indistinguishable')
    return sum((v-(x+y)/2)*d for v,x,y,d in zip(vec,a,b,delta,strict=True))/scale

def assess_native(a,b,live,stale):
    scores=[classify(x,a,b) for x in live]
    negative=[classify(x,a,b) for x in stale]
    signal=min(scores[1]-scores[0],scores[3]-scores[2])
    noise=max(abs(scores[2]-scores[0]),abs(scores[3]-scores[1]),abs(negative[1]-negative[0]))
    return dict(scores=scores,stale_scores=negative,separation=signal,repeat_or_stale_noise=noise,
                correct_identity=max(scores[0],scores[2],*negative)<0<min(scores[1],scores[3]),
                signal_over_twice_noise=signal>max(1e-6,2*noise))

def _cold_child(pipe, parent_pid, gpu, version, path, contexts, targets):
    """The child owns a fresh decoder and only one adapter for its entire lifetime."""
    import ctypes
    import signal
    from online_engine import GPU, OnlineTIREngine
    try:
        libc=ctypes.CDLL(None,use_errno=True)
        require(libc.prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==parent_pid,
                'cold reference lost its supervising process')
        require(gpu==GPU==os.environ.get('CUDA_VISIBLE_DEVICES'),'wrong reference GPU')
        engine=OnlineTIREngine(gpu,allow_lora=True)
        engine.load_adapter(version,path)
        if targets is None:
            targets=probe_batch(engine,contexts)
        samples=[probe_batch(engine,contexts,targets) for _ in range(16)]
        slot=loaded_slot(engine,path)
        require(not slot['mismatches'],'cold reference loaded wrong LoRA tensors')
        pipe.send(dict(status='PASS',pid=os.getpid(),version=version,adapter_sha256=engine.adapter_sha256,
                       targets=targets,contexts_sha256=digest(contexts),n=len(samples),
                       means=stable_mean(samples),resident=slot))
    except Exception as exc:
        pipe.send(dict(status='FAIL',error=type(exc).__name__+': '+str(exc)[:800]))
    finally:
        pipe.close()

def cold_reference_pair(gpu, versions, sites):
    import multiprocessing
    from stage1_gate import active_apps
    ctx=multiprocessing.get_context('spawn')
    contexts=[s[2] for s in sites]
    refs=[]
    for version,path in versions:
        require(not active_apps(),'GPU 0 has an unexpected owner before cold reference')
        reader,writer=ctx.Pipe(duplex=False)
        targets=refs[0]['targets'] if refs else None
        proc=ctx.Process(target=_cold_child,args=(writer,os.getpid(),gpu,version,path,contexts,targets))
        proc.start()
        writer.close()
        try:
            require(reader.poll(360),'cold reference timed out')
            result=reader.recv()
            proc.join(40)
            require(proc.exitcode==0 and result['status']=='PASS',
                    'cold reference failed: '+str(result.get('error',proc.exitcode)))
        finally:
            reader.close()
            if proc.is_alive():
                proc.kill()
                proc.join(15)
            require(not proc.is_alive(),'could not reclaim reference process')
        refs.append(result)
    require(refs[0]['pid']!=refs[1]['pid'] and refs[0]['targets']==refs[1]['targets']
            and refs[0]['adapter_sha256']!=refs[1]['adapter_sha256'],'cold reference identities differ')
    return refs
