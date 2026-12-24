"""Finite task-start repair from the preserved latest main checkpoint.

Default validates CPU inputs only. --execute explicitly loads the GPU model.
Batch32 is a new diagnostic recipe, not a claim of old BF16 equivalence.
"""
from pathlib import Path
import argparse, collections, datetime, hashlib, json, math, os, sys, time, traceback
W=Path('./workspace/b601_isaac_workflow');P=W/'posttraining_preparation';D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(P/'resource_guard_continuation_20261102'),str(P/'throughput_qualification_20261102'),str(P/'frozen_visual_batch_20261102'),str(P/'cpu_prefetch_20261102'),str(W),'./workspace/T-Rex']
from sanity8_data_contract import observation, ROOT

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*2**20),b''):h.update(block)
    return h.hexdigest()
def write(p,v):
    p=Path(p);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p)
def factor(step):return .1+.9*.5*(1+math.cos(math.pi*(step-200)/(94940-201)))

def validate(path):
    plan=read(path)
    assert plan['parent_step']==47470 and plan['microbatch']==8 and plan['gradient_accumulation']==4 and plan['effective_batch']==32
    assert plan['trial_updates']==2048 and plan['first_review']==512 and plan['restore_parent_optimizer']
    assert plan['normalization_variant']=='unclipped_affine' and not plan['teleoperation_included']
    assert sha(plan['parent_checkpoint'])==plan['parent_checkpoint_sha256']
    for p,h in plan['bound_files'].items():assert sha(p)==h,p
    pool=read(D/'shared_anchor_pool.json');assert len(pool)==1066 and all(x['split']=='train' for x in pool)
    assert len({x['episode_id'] for x in pool})==8
    return plan,pool

def execute(args,plan,pool):
    import numpy as np,torch,shutil
    from native7_sanity_history_components import HistoryPolicy
    from native7_streaming_bank import StreamingFeatureBank
    from native7_cpu_prefetch import CpuInputReader,BoundedCpuPrefetch
    from native7_frozen_visual_batch import encode_frozen_only,original_cpu_fields
    import native7_batched_candidate as batched
    run=Path(plan['run']);plan_sha=sha(args.plan)
    if args.resume:
        latest=read(run/'latest_checkpoint.json');assert sha(latest['path'])==latest['sha256'];checkpoint=Path(latest['path'])
    else:
        run.mkdir(parents=True,exist_ok=False);shutil.copy2(args.plan,run/'training_plan.json')
        parent=torch.load(plan['parent_checkpoint'],map_location='cpu',weights_only=True)
        assert parent['optimizer_steps']==47470
        parent.update(state_normalization_mode='affine_q01q99_unclipped',normalization_variant='unclipped_affine',trial_updates=0,task_start_plan_sha256=plan_sha,stage_index=4,legacy_parent_checkpoint=parent.get('parent_checkpoint'),parent_checkpoint=plan['parent_checkpoint'],parent_checkpoint_sha256=plan['parent_checkpoint_sha256'],parent_optimizer_steps=47470)
        checkpoint=run/'input_adapter.pt';torch.save(parent,checkpoint);del parent
    initial=torch.load(checkpoint,map_location='cpu',weights_only=True)
    step=int(initial.get('trial_updates',0));assert initial['task_start_plan_sha256']==plan_sha and initial['optimizer_steps']==47470+step
    status=dict(stage='loading',run=str(run),plan_sha256=plan_sha,trial_updates=step,parent_step=47470,training_currently_running=False)
    def publish(**kw):status.update(at=datetime.datetime.now().isoformat(),**kw);write(run/'status.json',status);write(D/'TASK_START_BATCH_ACTIVE.json',status)
    publish()
    policy=HistoryPolicy(checkpoint);model=policy.model
    names=initial['trainable_names'];named=dict(model.named_parameters())
    for n,p in named.items():p.requires_grad_(n in names)
    params={n:named[n] for n in names};assert sum(p.numel() for p in params.values())==6825991
    masters={n:torch.nn.Parameter(initial['fp32_master_state_dict'][n].cuda().float().clone()) for n in names}
    groups=[]
    for label,lr,selected in [('boundary_state',1e-5,[n for n in names if '.lora_' not in n]),('action_lora',3e-6,[n for n in names if '.lora_' in n])]:
        groups.append(dict(params=[masters[n] for n in selected],lr=lr,initial_lr=lr,group_name=label))
    opt=torch.optim.AdamW(groups,betas=(.9,.999),eps=1e-8,weight_decay=.01);opt.load_state_dict(initial['optimizer'])
    for g in opt.param_groups:g['initial_lr']=3e-6 if g['group_name']=='action_lora' else 1e-5
    assert all(int(v['step'])==47470+step for v in opt.state.values())
    validation_rows=[json.loads(x) for x in (ROOT/'episodes.jsonl').read_text(encoding='utf-8').splitlines() if json.loads(x)['split']=='validation']
    eval_meta=[dict(episode_id=r['episode_id'],frame=0,split='validation',phase_for_selection_only='task_start') for r in validation_rows]
    metadata=pool+eval_meta
    class Bank(StreamingFeatureBank):
        def __init__(self):
            super().__init__(policy,ROOT,metadata,cpu_limit=len(pool)+len(eval_meta),gpu_limit=32);self.raw_past={}
        def get(self,index):
            c=super().get(index)
            if 'history_norm' not in c:
                m=metadata[index];ep=m['episode_id'];frame=m['frame']
                if ep not in self.raw_past:
                    ds=self.indexes[m['split']];row=ds.base.rows[self.lookup[m['split']][ep]]
                    with np.load(row['trajectory'],allow_pickle=False) as z:self.raw_past[ep]=(z['state'].copy(),z['action'].copy())
                states,actions=self.raw_past[ep];idx=frame-np.asarray([15,8,1]);valid=idx>=0
                obs=observation(c['state_raw'],states[np.maximum(idx,0)],actions[np.maximum(idx,0)],valid,policy.state_lo,policy.state_hi,plan['normalization_variant'])
                c['state_norm']=torch.as_tensor(obs['state_normalized'],device='cuda',dtype=torch.bfloat16)[None]
                c['history_norm']=torch.as_tensor(obs['history_normalized'],device='cuda',dtype=torch.bfloat16)[None]
            return c
        def token(self,c):return (model.state_embedder(c['state_norm'])+model.history_embedder(c['history_norm'])).unsqueeze(1)
    bank=Bank();cache_started=time.perf_counter()
    # Finite eight-episode cache, not a full-corpus cache. Record actual size.
    with BoundedCpuPrefetch(range(len(pool)),lambda:CpuInputReader(ROOT,pool,'train','./workspace/T-Rex/ckpts/processor')) as q:
        for start in range(0,len(pool),8):
            items=[q.next() for _ in range(min(8,len(pool)-start))]
            values=encode_frozen_only(model,items)
            for item,value in zip(items,values):bank.cpu[item.index]={**original_cpu_fields(policy,item.sample,pool[item.index]),**value}
        queue_stats=q.counters()
    cache_bytes=sum(v.numel()*v.element_size() for c in bank.cpu.values() for v in c.values() if torch.is_tensor(v))
    publish(stage='training',training_currently_running=True,frozen_cache_wall_seconds=time.perf_counter()-cache_started,frozen_cache_bytes=cache_bytes,CPU_prefetch=queue_stats)
    with np.load(D/'shared_update_schedule.npz',allow_pickle=False) as z:schedule=z['indices'].copy()
    weights=torch.tensor([1,1,1,1,1,1,3],device='cuda',dtype=torch.float32)
    def semantic():
        h=hashlib.sha256()
        for n in sorted(params):
            for tag,t in [('model',params[n]),('master',masters[n])]+[(k,v) for k,v in sorted(opt.state[masters[n]].items()) if torch.is_tensor(v)]:
                h.update((tag+n).encode());h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        h.update(json.dumps([{k:v for k,v in g.items() if k!='params'} for g in opt.param_groups],sort_keys=True).encode());return h.hexdigest()
    last_saved=step if args.resume else -1;consistent=True
    def save(reason):
        nonlocal last_saved
        if step==last_saved:return
        folder=run/'checkpoints'/f'trial_{step:06d}';folder.mkdir(parents=True,exist_ok=False)
        out={k:v for k,v in initial.items() if k not in ['state_dict','fp32_master_state_dict','optimizer']}
        out.update(optimizer_steps=47470+step,trial_updates=step,cumulative_optimizer_steps=7168+47470+step,parent_optimizer_steps=47470,
                   task_start_plan_sha256=plan_sha,full_training_plan_sha256=plan_sha,full_training_run=str(run),
                   normalization_variant=plan['normalization_variant'],state_normalization_mode='affine_q01q99_unclipped',
                   training_scope='Eight TRAIN task-start repair; batch32, reset25%, no automatic full-data promotion',
                   state_dict={n:p.detach().cpu().clone() for n,p in params.items()},fp32_master_state_dict={n:p.detach().cpu().clone() for n,p in masters.items()},optimizer=opt.state_dict())
        f=folder/'adapter.pt';tmp=folder/'adapter.tmp';torch.save(out,tmp);os.replace(tmp,f)
        item=dict(path=str(f),sha256=sha(f),step=step,optimizer_global_step=47470+step,reason=reason,plan_sha256=plan_sha)
        write(run/'latest_checkpoint.json',item);last_saved=step;publish(latest_checkpoint=item)
    def update(local):
        nonlocal consistent
        started=time.perf_counter();indices=schedule[local].tolist();gen=torch.Generator(device='cuda').manual_seed(20261102+local)
        noises=[];taus=[]
        for _ in indices:
            noises.append(torch.randn((1,16,7),device='cuda',dtype=torch.bfloat16,generator=gen));taus.append(torch.rand((1,),device='cuda',generator=gen).clamp(.05,.95).to(torch.bfloat16))
        for g in opt.param_groups:g['lr']=g['initial_lr']*factor(47470+local)
        model.zero_grad(set_to_none=True);opt.zero_grad(set_to_none=True);total=0.
        for start in range(0,32,8):
            mse=batched.losses(bank,indices[start:start+8],torch.cat(noises[start:start+8]),torch.cat(taus[start:start+8]))
            loss=((mse*weights).sum(-1)/weights.sum()).sum()/32
            assert bool(torch.isfinite(loss));loss.backward();total+=float(loss.detach())
        batched.check_all_gradients(params,bulk=True)
        for n,p in params.items():masters[n].grad=p.grad.float().clone()
        norm=torch.nn.utils.clip_grad_norm_(list(masters.values()),1.);assert bool(torch.isfinite(norm));consistent=False;opt.step()
        with torch.no_grad():
            for n,p in params.items():p.copy_(masters[n].to(p.dtype))
        assert bool(torch.isfinite(torch.cat([p.detach().reshape(-1) for p in masters.values()])).all())
        consistent=True
        return total,float(norm),time.perf_counter()-started
    def evaluate():
        # All eight TRAIN resets + one anchor per episode/phase, and all143 dev resets.
        chosen={}
        for i,m in enumerate(pool):chosen.setdefault((m['episode_id'],m['phase_for_selection_only']),i)
        ids=sorted(set(chosen.values())|{i for i,m in enumerate(pool) if m['frame']==0})+list(range(len(pool),len(metadata)))
        folder=run/'evaluation'/f'trial_{step:06d}';folder.mkdir(parents=True,exist_ok=False);pred=[];truth=[];valid=[];records=[]
        with torch.no_grad():
            for i in ids:
                c=bank.get(i);gen=torch.Generator(device='cuda').manual_seed(20261102+i)
                noise=torch.randn((1,16,7),device='cuda',dtype=torch.bfloat16,generator=gen)
                pred.append(batched.predict(bank,[i],noise)[0]);truth.append(c['raw']);valid.append(c['mask'][0,:,0].cpu().numpy());records.append(metadata[i])
        pred,truth,valid=np.asarray(pred),np.asarray(truth),np.asarray(valid);err=pred-truth;metrics={}
        for label,select in [('TRAIN_all',np.asarray([r['split']=='train' for r in records])),('TRAIN_reset',np.asarray([r['split']=='train' and r['frame']==0 for r in records])),('dev_reset',np.asarray([r['split']=='validation' for r in records]))]:
            e=err[select][valid[select]];metrics[label]=dict(anchors=int(select.sum()),joint_RMSE_rad=float(np.sqrt(np.mean(e[:,:6]**2))),gripper_command_MAE_mm=float(np.abs(e[:,6]).mean()*7),first_action_joint_RMSE_rad=float(np.sqrt(np.mean(err[select,0,:6]**2))))
        np.savez_compressed(folder/'predictions.npz',prediction=pred,truth=truth,valid=valid);write(folder/'selection.json',records)
        write(folder/'metrics.json',dict(trial_updates=step,optimizer_global_step=47470+step,metrics=metrics,scope='Command fit only; raw closed-loop task evaluation still required',physical_success_evaluated=False))
        publish(latest_evaluation=metrics)
    try:
        with (run/'training_history.jsonl').open('a',encoding='utf-8',buffering=1) as f:
            while step<plan['trial_updates']:
                if (run/'STOP_AFTER_UPDATE').exists():save('explicit_stop');publish(stage='stopped_after_update',training_currently_running=False);return
                loss,norm,seconds=update(step);step+=1
                f.write(json.dumps(dict(step=step,optimizer_global_step=47470+step,loss=loss,grad_norm=norm,update_seconds=seconds,anchors=32,microbatch=8,gradient_accumulation=4))+'\n')
                if step%16==0:publish(stage='training',trial_updates=step,optimizer_global_step=47470+step,loss=loss,update_seconds=seconds)
                if step in [64,512,1024,2048]:save('planned_checkpoint')
                if step==64:
                    loss65,norm65,_=update(64);write(run/'NEXT_UPDATE_REFERENCE.json',dict(checkpoint_sha256=read(run/'latest_checkpoint.json')['sha256'],semantic_sha256=semantic(),loss65=loss65,preview_not_counted=True));publish(stage='planned_reload_check_pause',trial_updates=64,training_currently_running=False);return
                if step==65 and args.resume:
                    ref=read(run/'NEXT_UPDATE_REFERENCE.json');actual=semantic();assert actual==ref['semantic_sha256'] and loss==ref['loss65']
                    write(run/'STRICT_NEXT_UPDATE_RELOAD_CHECK.json',dict(status='passed_strict_model_masters_Adam_next_update',step=65,semantic_sha256=actual,optimizer_reset=False))
                if step==512:
                    evaluate();publish(stage='planned_first512_task_review',trial_updates=step,training_currently_running=False);return
                if step in [1024,2048]:evaluate()
        publish(stage='complete_finite2048',trial_updates=step,training_currently_running=False)
    except Exception as exc:
        if consistent:save('exception_last_complete_update')
        publish(stage='failed_needs_analysis',error=repr(exc),traceback=traceback.format_exc(),training_currently_running=False);raise

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--execute',action='store_true');ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    plan,pool=validate(args.plan)
    if args.execute:execute(args,plan,pool)
    else:print(json.dumps(dict(status='CPU_plan_validated_NOT_training',anchors=len(pool),microbatch=8,effective_batch=32)))
