"""Finite clean451 broad training; user-confirmed121 excluded; one-factor micro16 sidecar.

Default validates CPU inputs only. --execute explicitly loads the GPU model.
Batch32 continues the measured small-set compute profile, not a claim of old BF16 equivalence.
"""
from pathlib import Path
import argparse, collections, datetime, hashlib, json, math, os, sys, time, traceback
W=Path('./workspace/b601_isaac_workflow');P=W/'posttraining_preparation';D=P/'A_clean451_broad_20261105';RD=Path(__file__).resolve().parent;S=P/'task_start_sanity_20261102'
sys.path[:0]=[str(RD),str(D),str(P/'full572_wide_two_epochs_20261103'),str(S),str(P/'history_multi_epoch_20261031'),str(P/'resource_guard_continuation_20261102'),str(P/'throughput_qualification_20261102'),str(P/'frozen_visual_batch_20261102'),str(P/'cpu_prefetch_20261102'),str(W),'./workspace/T-Rex']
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
    plan=read(path)
    assert plan.get('formal_profile_bound_after_quality') is True, 'Compute quality result not bound; no GPU admission'
    assert plan.get('continuation_cpu_contract_bound') is True, 'Continuation CPU contract not bound'
    assert plan['parent_step']==27980 and plan['trial_updates'] in (512,8192)
    assert plan['microbatch'] in (8,16) and plan['gradient_accumulation']==32//plan['microbatch'] and plan['effective_batch']==32
    assert plan['restore_parent_optimizer'] and not plan['fresh_Adam_contract']
    if plan['use_exact_latent_cut']:
        cut=read(plan['latent_cut_qualification'])
        assert cut['useful_speed'] and cut['strict_new_process_reload'] and cut['exact_forward_all121_gradients_model_masters_Adam']
    assert plan['history_mode']=='measured_state_only' and plan['normalization_variant']=='unclipped_affine'
    assert plan['attention_backend']=='default' and plan['action_dtype']=='BF16' and plan['frozen_RGB_batch']==8
    assert not plan['teleoperation_included'] and not plan['tactile']
    assert sha(plan['parent_checkpoint'])==plan['parent_checkpoint_sha256']
    assert sha(D/'fit_native7_clean451.py')==plan['entry_sha256'] and sha(plan['cpu_contract'])==plan['cpu_contract_sha256']
    assert sha(plan['continuation_contract'])==plan['continuation_contract_sha256']
    cpu=read(plan['cpu_contract']);assert cpu['status']=='passed_CPU_clean451_contract'
    assert sha(plan['sampling_manifest'])==cpu['sampling_manifest_sha256']
    assert sha(plan['compute_decision'])==plan['compute_decision_sha256']
    decision=read(plan['compute_decision'])
    allowed=['qualified_micro16_compute_profile_ready_for_matching_finite_continuation',
             'matched_quality_or_useful_speed_rejected_keep_original_profile',
             'actual_task_retention_rejected_keep_original_profile']
    assert decision['status'] in allowed
    if plan['microbatch']==16:
        assert plan.get('experimental_layout') is True and plan['trial_updates']==512
        assert plan['gradient_accumulation']==2 and not plan.get('production_profile_qualified',False)
    else:
        assert plan['microbatch']==8 and plan['gradient_accumulation']==4
    proof=read(plan['parent_interface_result'])
    assert proof['checkpoint_sha256']==plan['parent_checkpoint_sha256'] and proof['max_abs_error']<=1e-6
    assert proof['fresh_GPU_cases_run']==16
    for path,digest in plan['bound_files'].items():assert sha(path)==digest,path
    pool=read(plan['sampling_manifest'])
    assert len(pool)==plan['trial_updates']*32 and all(x['split']=='train' for x in pool)
    assert len({x['episode_id'] for x in pool})==451
    excluded=set(read(plan['exclusion_manifest'])['episode_ids'])
    assert not excluded.intersection(x['episode_id'] for x in pool)
    assert all(not 50000<=x['seed']<=50119 for x in pool)
    assert plan['evaluation_milestones']==([512] if plan['trial_updates']==512 else [512,2048,4096,8192])
    assert plan['anchor_epoch_boundaries']==[plan['trial_updates']]
    import transition_pair_data
    assert Path(transition_pair_data.__file__).resolve()==(P/'full572_wide_two_epochs_20261103/transition_pair_data.py').resolve()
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
        assert parent['optimizer_steps']==plan['parent_step'] and parent['history_contract']['mode']=='measured_state_only'
        assert len(parent['optimizer']['state'])==121 and all(int(v['step'])==plan['parent_step'] for v in parent['optimizer']['state'].values())
        parent['history_contract']=dict(parent['history_contract'],mode='measured_state_only',past_command_input=False)
        parent.update(state_normalization_mode='affine_q01q99_unclipped',normalization_variant='unclipped_affine',trial_updates=0,full_batch_plan_sha256=plan_sha,stage_index=18,legacy_parent_checkpoint=parent.get('parent_checkpoint'),parent_checkpoint=plan['parent_checkpoint'],parent_checkpoint_sha256=plan['parent_checkpoint_sha256'],parent_optimizer_steps=plan['parent_step'])
        checkpoint=run/'input_adapter.pt';torch.save(parent,checkpoint);del parent
    initial=torch.load(checkpoint,map_location='cpu',weights_only=True)
    loaded_CPU_semantic=__import__('masked_fit_helpers').checkpoint_semantic(initial)
    step=int(initial.get('trial_updates',0));assert initial['full_batch_plan_sha256']==plan_sha and initial['optimizer_steps']==plan['parent_step']+step
    status=dict(stage='loading',run=str(run),plan_sha256=plan_sha,trial_updates=step,parent_step=plan['parent_step'],training_currently_running=False)
    def publish(**kw):status.update(at=datetime.datetime.now().isoformat(),**kw);write(run/'status.json',status);write(D/'FULL_DATA_BATCH_ACTIVE.json',status)
    publish()
    policy=HistoryPolicy(checkpoint);model=policy.model
    names=initial['trainable_names'];named=dict(model.named_parameters())
    for n,p in named.items():p.requires_grad_(n in names)
    cut_handles=__import__('native7_frozen_latent_cut').install(model.model) if plan['use_exact_latent_cut'] else []
    params={n:named[n] for n in names};assert sum(p.numel() for p in params.values())==6825991
    masters={n:torch.nn.Parameter(initial['fp32_master_state_dict'][n].cuda().float().clone()) for n in names}
    groups=[]
    for label,lr,selected in [('boundary_state',1e-5,[n for n in names if '.lora_' not in n]),('action_lora',3e-6,[n for n in names if '.lora_' in n])]:
        groups.append(dict(params=[masters[n] for n in selected],lr=lr,initial_lr=lr,group_name=label))
    opt=torch.optim.AdamW(groups,betas=(.9,.999),eps=1e-8,weight_decay=.01);opt.load_state_dict(initial['optimizer'])
    for g in opt.param_groups:g['initial_lr']=3e-6 if g['group_name']=='action_lora' else 1e-5
    assert all(int(v['step'])==plan['parent_step']+step for v in opt.state.values())
    from segmented_prefetch import SegmentedHistoryBank as FullBank
    assert policy.history_mode==plan['history_mode']
    eval_meta=read(plan['evaluation_metadata']);metadata=pool+eval_meta
    bank=FullBank(policy,ROOT,metadata,segment_updates=[513]+list(range(1024,8193,512)))
    schedule=np.arange(len(pool),dtype=np.int64).reshape(len(pool)//32,32)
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
        out.update(optimizer_steps=plan['parent_step']+step,trial_updates=step,cumulative_optimizer_steps=plan['parent_step']+step,parent_optimizer_steps=plan['parent_step'],
                   full_batch_plan_sha256=plan_sha,full_training_plan_sha256=plan_sha,full_training_run=str(run),
                   normalization_variant=plan['normalization_variant'],state_normalization_mode='affine_q01q99_unclipped',
                   training_scope=plan['training_scope'],
                   state_dict={n:p.detach().cpu().clone() for n,p in params.items()},fp32_master_state_dict={n:p.detach().cpu().clone() for n,p in masters.items()},optimizer=opt.state_dict())
        f=folder/'adapter.pt';tmp=folder/'adapter.tmp';torch.save(out,tmp);os.replace(tmp,f)
        write(folder/'RECOVERY_SOURCE_LINEAGE.json',dict(recovery_entry_sha256=sha(__file__),recovery_contract_sha256=sha(RD/'RECOVERY_CONTRACT.json'),original_plan_sha256=plan_sha,parent512_sha256='bcf8cacdb1c13e823c41bfb30b45883136d33a0396063553460f944d0d5f1ba2'))
        item=dict(path=str(f),sha256=sha(f),step=step,optimizer_global_step=plan['parent_step']+step,reason=reason,plan_sha256=plan_sha)
        write(run/'latest_checkpoint.json',item);last_saved=step;publish(latest_checkpoint=item)
    def update(local):
        nonlocal consistent
        started=time.perf_counter();indices=schedule[local % len(schedule)].tolist();gen=torch.Generator(device='cuda').manual_seed(20261102+plan['parent_step']+local)
        noises=[];taus=[]
        for _ in indices:
            noises.append(torch.randn((1,16,7),device='cuda',dtype=torch.bfloat16,generator=gen));taus.append(torch.rand((1,),device='cuda',generator=gen).clamp(.05,.95).to(torch.bfloat16))
        for g in opt.param_groups:g['lr']=g['initial_lr']*factor(plan['parent_step']+local)*__import__('masked_fit_helpers').multiplier(local,plan)
        model.zero_grad(set_to_none=True);opt.zero_grad(set_to_none=True);total=0.
        for start in range(0,32,plan['microbatch']):
            for encoder_start in range(start,start+plan['microbatch'],8):
                bank.begin_train_update(indices[encoder_start:encoder_start+8])
            mse=__import__('prefix_loss').losses(bank,indices[start:start+plan['microbatch']],torch.cat(noises[start:start+plan['microbatch']]),torch.cat(taus[start:start+plan['microbatch']]),prefix_weight=plan['executed_prefix_loss_multiplier'])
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
                    gen=torch.Generator(device='cuda').manual_seed(2026110500+eval_meta[offset+j]['evaluation_noise_index'])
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
        fit_metrics=__import__('masked_fit_helpers').scalar_train_fit(policy,plan,ROOT,folder/'train_fit')
        target_metrics=__import__('masked_fit_helpers').scalar_train_fit(policy,dict(plan,fit_metadata=plan['target_fit_metadata']),ROOT,folder/'target_fit')
        publish(latest_evaluation=metrics,latest_scalar_TRAIN_fit=fit_metrics,latest_dense_target_fit=target_metrics)
    try:
        if args.resume and step>1:
            actual_restored=semantic();assert actual_restored==loaded_CPU_semantic,'Full model/masters/Adam restore differs from own saved checkpoint'
            write(run/('RESTORE_SEMANTIC_'+str(step)+'.json'),dict(status='passed_CPU_saved_vs_GPU_restored_model_masters_Adam',step=step,semantic_sha256=actual_restored,optimizer_reset=False))
        if step==0:
            assert policy.history_mode=='measured_state_only' and bool(torch.isfinite(model.history_embedder.weight).all())
            actual_initial=semantic();assert actual_initial==plan['parent_semantic_sha256'],'Inherited model/master/Adam differs from saved parent'
            write(run/'INITIAL_GPU_STATE.json',dict(semantic_sha256=actual_initial,parent_checkpoint_sha256=plan['parent_checkpoint_sha256'],optimizer_global_step=plan['parent_step'],optimizer_reset=False,history_mode='measured_state_only'))
            write(run/'INITIAL_FUNCTION_CHECK.json',dict(status='fresh_parent_saved_GPU_semantic_passed_interface_certificate_bound_not_rerun',parent_SHA=plan['parent_checkpoint_sha256'],parent_interface=plan['parent_interface_result'],fresh_GPU_interface_cases=0))
        assert args.resume and step==512, 'Only saved512 recovery, not an experiment restart'
        assert semantic()==loaded_CPU_semantic
        if args.recovery_mode=='evaluate_preview':
            assert not (run/'STOP_AFTER_UPDATE').exists() and not (D/'STOP_WORKFLOW').exists()
            publish(stage='recovering_missing_saved512_evaluation',training_currently_running=False)
            evaluate()
            folder=run/'evaluation/trial_000512'
            required=['metrics.json','predictions.npz','selection.json','train_fit/predictions.npz','target_fit/predictions.npz']
            write(RD/'EVALUATION512_COMPLETED.json',dict(at=datetime.datetime.now().isoformat(),checkpoint_sha256=sha(checkpoint),original_plan_sha256=plan_sha,files={x:sha(folder/x) for x in required},new_optimizer_updates=0))
            loss_next,norm_next,_=update(512)
            write(RD/'NEXT_UPDATE513_REFERENCE.json',dict(checkpoint_sha256=sha(checkpoint),semantic_sha256=semantic(),loss=loss_next,grad_norm=norm_next,preview_not_counted=True))
            publish(stage='planned_recovery_preview513_exit',trial_updates=512,training_currently_running=False)
            return
        receipt=read(RD/'EVALUATION512_COMPLETED.json')
        assert receipt['checkpoint_sha256']==sha(checkpoint) and receipt['original_plan_sha256']==plan_sha
        for rel,digest in receipt['files'].items():assert sha(run/'evaluation/trial_000512'/rel)==digest
        reference=read(RD/'NEXT_UPDATE513_REFERENCE.json');assert reference['checkpoint_sha256']==sha(checkpoint)
        with (run/'training_history.jsonl').open('a',encoding='utf-8',buffering=1) as f:
            while step<plan['trial_updates']:
                if (run/'STOP_AFTER_UPDATE').exists() or (D/'STOP_WORKFLOW').exists():save('explicit_stop');publish(stage='stopped_after_update',training_currently_running=False);return
                loss,norm,seconds=update(step);step+=1
                f.write(json.dumps(dict(step=step,optimizer_global_step=plan['parent_step']+step,loss=loss,grad_norm=norm,update_seconds=seconds,anchors=32,microbatch=plan['microbatch'],gradient_accumulation=32//plan['microbatch']))+'\n')
                if step==513:
                    actual=semantic()
                    assert actual==reference['semantic_sha256'] and loss==reference['loss'] and norm==reference['grad_norm'], 'Recovery513 semantic mismatch'
                    save('recovery513_strict_verified')
                    write(RD/'STRICT_RECOVERY513.json',dict(status='passed_model_FP32masters_Adam_next_update_exact',step=513,optimizer_global_step=28493,semantic_sha256=actual,optimizer_reset=False,history512_replayed=False))
                if step%16==0:publish(stage='training' ,trial_updates=step,optimizer_global_step=plan['parent_step']+step,loss=loss,update_seconds=seconds)
                if step==1 or step%plan['save_every_updates']==0 or step in plan['anchor_epoch_boundaries']:save('planned_checkpoint')
                if step==1:
                    loss65,norm65,_=update(1);write(run/'NEXT_UPDATE_REFERENCE.json',dict(checkpoint_sha256=read(run/'latest_checkpoint.json')['sha256'],semantic_sha256=semantic(),loss_next_update=loss65,preview_not_counted=True));publish(stage='planned_reload_check_pause',trial_updates=1,training_currently_running=False);return
                if step==2 and args.resume:
                    ref=read(run/'NEXT_UPDATE_REFERENCE.json');actual=semantic();assert actual==ref['semantic_sha256'] and loss==ref['loss_next_update']
                    write(run/'STRICT_NEXT_UPDATE_RELOAD_CHECK.json',dict(status='passed_strict_model_masters_Adam_next_update',step=2,semantic_sha256=actual,optimizer_reset=False))
                    write(run/'SHORT_ADMISSION_RESULT.json',dict(status='passed_actual_own_parent1_newprocess2_strict',parent_SHA=plan['parent_checkpoint_sha256'],plan_SHA=plan_sha,actual2_semantic=actual,optimizer_reset=False))
                if step in plan['evaluation_milestones']:
                    publish(stage='evaluating_saved_milestone',trial_updates=step,optimizer_global_step=plan['parent_step']+step,training_currently_running=False);evaluate()
                    if step==plan['trial_updates']:
                        publish(stage='complete_finite_clean451_continuation',trial_updates=step,optimizer_global_step=plan['parent_step']+step,training_currently_running=False);return
                    publish(stage='training',trial_updates=step,training_currently_running=True)
        publish(stage='complete_finite_clean451_continuation',trial_updates=step,training_currently_running=False)
    except Exception as exc:
        if consistent:save('exception_last_complete_update')
        publish(stage='failed_needs_analysis',error=repr(exc),traceback=traceback.format_exc(),training_currently_running=False);raise
    finally:
        bank.end_epoch_inputs()
        for handle in cut_handles:handle.remove()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--execute',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--recovery-mode',choices=['evaluate_preview','continue'],required=True);args=ap.parse_args()
    c=read(RD/'RECOVERY_CONTRACT.json')
    assert sha(__file__)==c['entry_sha256'] and sha(RD/'segmented_prefetch.py')==c['bank_sha256']
    assert sha(args.plan)==c['original_plan_sha256'] and args.resume
    assert not (D/'STOP_WORKFLOW').exists() and not (Path(c['run'])/'STOP_AFTER_UPDATE').exists()
    plan,pool=validate(args.plan)
    assert read(RD/'CPU_RECOVERY_PREFLIGHT.json')['status']=='passed'
    current=read(Path(c['run'])/'latest_checkpoint.json')
    assert current['step']==512 and current['sha256']==c['checkpoint512_sha256'] and sha(current['path'])==current['sha256']
    if args.execute:execute(args,plan,pool)
    else:print(json.dumps(dict(status='CPU_plan_validated_NOT_training',anchors=len(pool),microbatch=plan['microbatch'],effective_batch=32)))
