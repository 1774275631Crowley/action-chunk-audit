"""Finite full572TRAIN batch followup from the preserved latest main checkpoint.

Default validates CPU inputs only. --execute explicitly loads the GPU model.
Batch32 continues the measured small-set compute profile, not a claim of old BF16 equivalence.
"""
from pathlib import Path
import argparse, collections, datetime, hashlib, json, math, os, sys, time, traceback
W=Path('./workspace/b601_isaac_workflow');P=W/'posttraining_preparation';D=Path(__file__).resolve().parent;S=P/'task_start_sanity_20261102'
sys.path[:0]=[str(D),str(S),str(P/'history_multi_epoch_20261031'),str(P/'resource_guard_continuation_20261102'),str(P/'throughput_qualification_20261102'),str(P/'frozen_visual_batch_20261102'),str(P/'cpu_prefetch_20261102'),str(W),'./workspace/T-Rex']
from sanity8_data_contract import observation, ROOT

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*2**20),b''):h.update(block)
    return h.hexdigest()
def write(p,v):
    p=Path(p);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p)
def factor(step):return (step+1)/200 if step<200 else .1+.9*.5*(1+math.cos(math.pi*(step-200)/(94940-201)))

def validate(path):
    from transition_pair_data import load_metadata
    plan=read(path)
    assert plan['parent_step']==0 and plan['microbatch']==8 and plan['gradient_accumulation']==4 and plan['effective_batch']==32
    assert plan['trial_updates']==512 and plan['first_review']==512 and not plan['restore_parent_optimizer'] and plan['history_mode'] in ['actual','masked_zero']
    assert plan['normalization_variant']=='unclipped_affine' and not plan['teleoperation_included']
    assert sha(plan['parent_checkpoint'])==plan['parent_checkpoint_sha256']
    for p,h in plan['bound_files'].items():assert sha(p)==h,p
    proof=read(D/'CPU_HISTORY_PAIR_PREFLIGHT.json');assert proof['train_episodes']==572 and proof['update_expression_unchanged'] and proof['fresh_Adam_both']
    pool=load_metadata(plan);assert len(pool)==16384 and all(x['split']=='train' for x in pool)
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
        from history_factor_bank import fresh_history_initialization
        parent=fresh_history_initialization(parent,plan['history_mode'])
        assert parent['optimizer_steps']==0 and parent['optimizer']['state']=={}
        parent.update(state_normalization_mode='affine_q01q99_unclipped',normalization_variant='unclipped_affine',trial_updates=0,full_batch_plan_sha256=plan_sha,stage_index=8,legacy_parent_checkpoint=parent.get('parent_checkpoint'),parent_checkpoint=plan['parent_checkpoint'],parent_checkpoint_sha256=plan['parent_checkpoint_sha256'],parent_optimizer_steps=plan['parent_step'])
        checkpoint=run/'input_adapter.pt';torch.save(parent,checkpoint);del parent
    initial=torch.load(checkpoint,map_location='cpu',weights_only=True)
    step=int(initial.get('trial_updates',0));assert initial['full_batch_plan_sha256']==plan_sha and initial['optimizer_steps']==plan['parent_step']+step
    status=dict(stage='loading',run=str(run),plan_sha256=plan_sha,trial_updates=step,parent_step=plan['parent_step'],training_currently_running=False)
    def publish(**kw):status.update(at=datetime.datetime.now().isoformat(),**kw);write(run/'status.json',status);write(D/'FULL_DATA_BATCH_ACTIVE.json',status)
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
    assert all(int(v['step'])==plan['parent_step']+step for v in opt.state.values())
    from history_factor_bank import HistoryFactorBank as FullBank
    assert policy.history_mode==plan['history_mode']
    eval_meta=read(D/'evaluation_metadata.json');metadata=pool+eval_meta
    bank=FullBank(policy,ROOT,metadata)
    schedule=np.arange(len(pool),dtype=np.int64).reshape(plan['trial_updates'],32)
    publish(stage='training',training_currently_running=True,feature_CPU_limit=128,feature_GPU_limit=32,CPU_prefetch_payload_limit_MiB=256)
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
        out.update(optimizer_steps=plan['parent_step']+step,trial_updates=step,cumulative_optimizer_steps=7168+plan['parent_step']+step,parent_optimizer_steps=plan['parent_step'],
                   full_batch_plan_sha256=plan_sha,full_training_plan_sha256=plan_sha,full_training_run=str(run),
                   normalization_variant=plan['normalization_variant'],state_normalization_mode='affine_q01q99_unclipped',
                   training_scope='Fair actual45 versus masked_zero history; common7168 forward/master initialization, fresh Adam both, identical16384TRAINdraws/512batch32 updates; new optimizer counter not old main step',
                   state_dict={n:p.detach().cpu().clone() for n,p in params.items()},fp32_master_state_dict={n:p.detach().cpu().clone() for n,p in masters.items()},optimizer=opt.state_dict())
        f=folder/'adapter.pt';tmp=folder/'adapter.tmp';torch.save(out,tmp);os.replace(tmp,f)
        item=dict(path=str(f),sha256=sha(f),step=step,optimizer_global_step=plan['parent_step']+step,reason=reason,plan_sha256=plan_sha)
        write(run/'latest_checkpoint.json',item);last_saved=step;publish(latest_checkpoint=item)
    def update(local):
        nonlocal consistent
        started=time.perf_counter();indices=schedule[local].tolist();gen=torch.Generator(device='cuda').manual_seed(20261102+plan['parent_step']+local)
        noises=[];taus=[]
        for _ in indices:
            noises.append(torch.randn((1,16,7),device='cuda',dtype=torch.bfloat16,generator=gen));taus.append(torch.rand((1,),device='cuda',generator=gen).clamp(.05,.95).to(torch.bfloat16))
        for g in opt.param_groups:g['lr']=g['initial_lr']*factor(plan['parent_step']+local)
        model.zero_grad(set_to_none=True);opt.zero_grad(set_to_none=True);total=0.
        for start in range(0,32,8):
            bank.begin_train_update(indices[start:start+8])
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
        bank.end_epoch_inputs()
        folder=run/'evaluation'/f'trial_{step:06d}';folder.mkdir(parents=True,exist_ok=False)
        ids=list(range(len(pool),len(metadata)));pred=[];truth=[];valid=[]
        selected=set(np.linspace(0,len(ids)-1,32,dtype=int).tolist());serial_differences=[]
        with torch.no_grad():
            for offset,group in __import__('transition_pair_data').evaluation_groups(ids):
                noises=[]
                for j,i in enumerate(group):
                    gen=torch.Generator(device='cuda').manual_seed(2026110500+offset+j)
                    noises.append(torch.randn((1,16,7),device='cuda',dtype=torch.bfloat16,generator=gen))
                # Unqualified remainder batch5 uses the known serial inference shape.
                if len(group)==8:outputs=batched.predict(bank,group,torch.cat(noises))
                else:outputs=np.stack([batched.predict(bank,[i],n)[0] for i,n in zip(group,noises)])
                for j,(i,n,value) in enumerate(zip(group,noises,outputs)):
                    c=bank.get(i);pred.append(value);truth.append(c['raw']);valid.append(c['mask'][0,:,0].cpu().numpy())
                    if offset+j in selected:
                        ref=batched.predict(bank,[i],n)[0];diff=ref-value
                        serial_differences.append(dict(index=offset+j,joint_max_abs_rad=float(np.abs(diff[:,:6]).max()),gripper_max_abs_mm=float(np.abs(diff[:,6]).max()*7)))
        pred,truth,valid=np.asarray(pred),np.asarray(truth),np.asarray(valid);err=pred-truth;metrics={}
        for label in sorted({m['eval_group'] for m in eval_meta}):
            select=np.asarray([m['eval_group']==label for m in eval_meta]);e=err[select][valid[select]]
            states=np.asarray([bank.raw_past[m['episode_id']][0][m['frame']] for m in np.asarray(eval_meta,dtype=object)[select]])
            pe=pred[select,0,:6]-states[:,:6];te=truth[select,0,:6]-states[:,:6]
            denom=np.linalg.norm(pe,axis=1)*np.linalg.norm(te,axis=1);active=np.linalg.norm(te,axis=1)>1e-3
            cosine=np.sum(pe*te,axis=1)/np.maximum(denom,1e-12)
            hold=truth[select,:,:6]-states[:,None,:6]
            metrics[label]=dict(anchors=int(select.sum()),joint_RMSE_rad=float(np.sqrt(np.mean(e[:,:6]**2))),gripper_command_MAE_mm=float(np.abs(e[:,6]).mean()*7),
                first_action_joint_RMSE_rad=float(np.sqrt(np.mean(err[select,0,:6]**2))),active_first_actions=int(active.sum()),
                first_action_direction_cosine_mean=float(cosine[active].mean()) if active.any() else None,
                hold_state_joint_RMSE_rad=float(np.sqrt(np.mean(hold[valid[select]]**2))))
        np.savez_compressed(folder/'predictions.npz',prediction=pred,truth=truth,valid=valid);write(folder/'selection.json',eval_meta)
        write(folder/'metrics.json',dict(trial_updates=step,optimizer_global_step=plan['parent_step']+step,metrics=metrics,
            evaluation_profile='BF16 default micro8, same profile/noise baseline and candidate, remainder serial;32 same-weight serial comparisons',serial_layout_differences=serial_differences,
            scope='Command/direction screen only; actual task approach, bilateral grasp and held lift decide promotion',physical_success_evaluated=False))
        publish(latest_evaluation=metrics)
    try:
        if step==0:
            assert not torch.count_nonzero(model.history_embedder.weight)
            actual_initial=semantic()
            write(run/'INITIAL_GPU_STATE.json',dict(semantic_sha256=actual_initial,parent_checkpoint_sha256=plan['parent_checkpoint_sha256'],optimizer_global_step=0,optimizer_reset=True,history_mode=policy.history_mode,common_no_history_weight_lineage_updates=7168))
            cases=np.linspace(0,len(eval_meta)-1,16,dtype=int).tolist();values=[];past_nonzero=0
            with torch.no_grad():
                for j in cases:
                    index=len(pool)+j;item=bank.get(index)
                    past_nonzero+=int(bool(torch.count_nonzero(item['history_norm'])))
                    if policy.history_mode=='masked_zero':assert not torch.count_nonzero(item['history_norm'])
                    noise=torch.randn((1,16,7),device='cuda',dtype=torch.bfloat16,generator=torch.Generator(device='cuda').manual_seed(2026110300+j))
                    values.append(batched.predict(bank,[index],noise)[0])
            values=np.asarray(values);np.savez_compressed(run/'INITIAL_PROBE16.npz',prediction=values,case_indices=cases)
            if plan['branch']=='candidate':
                reference=read(Path(plan['control_run'])/'INITIAL_GPU_STATE.json')
                assert reference['semantic_sha256']==actual_initial,'Matched initial parameters/master/empty Adam differ'
                with np.load(Path(plan['control_run'])/'INITIAL_PROBE16.npz') as ref:
                    assert np.array_equal(ref['case_indices'],cases) and np.array_equal(ref['prediction'],values),'Initial history-zero projection failed GPU equality'
                assert past_nonzero>0,'Actual branch must really provide past history on non-reset cases'
                reference_folder=Path(plan['control_run'])/'evaluation/trial_000000'
                assert read(Path(plan['control_run'])/'INITIAL_FUNCTION_CHECK.json')['exact']
                assert read(reference_folder/'selection.json')==eval_meta
                write(run/'BASELINE_ARTIFACT_REUSE.json',dict(reference=str(reference_folder),prediction_sha256=sha(reference_folder/'predictions.npz'),same_initial_GPU_semantic_state=True,new_candidate_baseline_GPU_cases=16,new_candidate_full_baseline_GPU_cases=0,scope='Zero history projection and same forward weights;16 actual GPU paired outputs exact, not a second1001-case evaluation'))
            else:
                assert past_nonzero==0
                evaluate()
            write(run/'INITIAL_FUNCTION_CHECK.json',dict(status='passed_matched_initial_GPU16_and_zero_history_projection',exact=True,history_mode=policy.history_mode,actual_GPU_probe_cases=16,nonzero_history_cases=past_nonzero))
        with (run/'training_history.jsonl').open('a',encoding='utf-8',buffering=1) as f:
            while step<plan['trial_updates']:
                if (run/'STOP_AFTER_UPDATE').exists():save('explicit_stop');publish(stage='stopped_after_update',training_currently_running=False);return
                loss,norm,seconds=update(step);step+=1
                f.write(json.dumps(dict(step=step,optimizer_global_step=plan['parent_step']+step,loss=loss,grad_norm=norm,update_seconds=seconds,anchors=32,microbatch=8,gradient_accumulation=4))+'\n')
                if step%16==0:publish(stage='training',trial_updates=step,optimizer_global_step=plan['parent_step']+step,loss=loss,update_seconds=seconds)
                if step in [64,512,1024,2048]:save('planned_checkpoint')
                if step==64:
                    loss65,norm65,_=update(64);write(run/'NEXT_UPDATE_REFERENCE.json',dict(checkpoint_sha256=read(run/'latest_checkpoint.json')['sha256'],semantic_sha256=semantic(),loss65=loss65,preview_not_counted=True));publish(stage='planned_reload_check_pause',trial_updates=64,training_currently_running=False);return
                if step==65 and args.resume:
                    ref=read(run/'NEXT_UPDATE_REFERENCE.json');actual=semantic();assert actual==ref['semantic_sha256'] and loss==ref['loss65']
                    write(run/'STRICT_NEXT_UPDATE_RELOAD_CHECK.json',dict(status='passed_strict_model_masters_Adam_next_update',step=65,semantic_sha256=actual,optimizer_reset=False))
                if step==512:
                    evaluate();publish(stage='planned_first512_task_review',trial_updates=step,training_currently_running=False);return
                if step in [1024,2048]:evaluate()
        publish(stage='complete_finite2048_resampled_full572_block',trial_updates=step,training_currently_running=False)
    except Exception as exc:
        if consistent:save('exception_last_complete_update')
        publish(stage='failed_needs_analysis',error=repr(exc),traceback=traceback.format_exc(),training_currently_running=False);raise
    finally:bank.end_epoch_inputs()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--execute',action='store_true');ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    plan,pool=validate(args.plan)
    if args.execute:execute(args,plan,pool)
    else:print(json.dumps(dict(status='CPU_plan_validated_NOT_training',anchors=len(pool),microbatch=8,effective_batch=32)))
