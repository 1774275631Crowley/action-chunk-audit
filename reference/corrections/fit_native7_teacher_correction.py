"""Finite full572 anchor pass with explicit reviewed8 retention replay.

Default validates CPU inputs only. --execute explicitly loads the GPU model.
Batch32 continues the measured small-set compute profile, not a claim of old BF16 equivalence.
"""
from pathlib import Path
import argparse, collections, datetime, hashlib, json, math, os, sys, time, traceback
W=Path('./workspace/b601_isaac_workflow');P=W/'posttraining_preparation';D=Path(__file__).resolve().parent;S=P/'task_start_sanity_20261102'
sys.path[:0]=[str(D),str(P/'full572_wide_two_epochs_20261103'),str(S),str(P/'history_multi_epoch_20261031'),str(P/'resource_guard_continuation_20261102'),str(P/'throughput_qualification_20261102'),str(P/'frozen_visual_batch_20261102'),str(P/'cpu_prefetch_20261102'),str(W),'./workspace/T-Rex']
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

def validate(path,require_execution=False):
    plan=read(path)
    assert plan['experiment']=='A_teacher_correction_matched512_v1' and plan['branch'] in ['control','candidate']
    assert plan['parent_step']==21625 and plan['trial_updates']==512
    assert plan['microbatch']==8 and plan['gradient_accumulation']==4 and plan['effective_batch']==32
    assert plan['restore_parent_optimizer'] and not plan['fresh_Adam_contract']
    assert plan['history_mode']=='measured_state_only' and plan['normalization_variant']=='unclipped_affine'
    assert plan['attention_backend']=='default' and plan['action_dtype']=='BF16' and plan['frozen_RGB_batch']==8
    assert plan['executed_prefix_loss_multiplier']==3 and plan['max_LR_multiplier']==1 and plan['LR_ramp_updates']==128
    assert plan['use_exact_latent_cut'] and not plan['teleoperation_included'] and not plan['tactile']
    assert sha(__file__)==plan['entry_sha256'] and sha(plan['cpu_contract'])==plan['cpu_contract_sha256']
    cpu=read(plan['cpu_contract']);assert cpu['status']=='passed_CPU_matched_teacher_trainer_contract'
    assert cpu['old_update_AST_sha256']==cpu['new_update_AST_sha256']=='7c86ada10b2665c779426f0d36cd070c7c8aaaf33efa969897408421d8e4c762'
    for f,digest in plan['bound_files'].items():assert sha(f)==digest,f
    lineage=read(plan['lineage_receipt']);assert lineage['sha256']==plan['parent_checkpoint_sha256']
    assert Path(plan['parent_checkpoint']).stat().st_size==lineage['bytes']
    pool=read(plan['sampling_manifest']);assert len(pool)==16384 and all(x['split']=='train' for x in pool)
    teacher_id=read(plan['teacher_anchor_manifest'])['episode_id']
    allowed=set(read(plan['teacher_anchor_manifest'])['allowed_frame_indices'])
    tc=0
    for start in range(0,len(pool),32):
        block=pool[start:start+32];teacher=[m for m in block if m['episode_id']==teacher_id]
        assert len(teacher)==(2 if plan['branch']=='candidate' else 0)
        assert all(m['frame'] in allowed and 15<=m['frame']<=303 for m in teacher)
        tc+=len(teacher)
    assert tc==(1024 if plan['branch']=='candidate' else 0)
    assert len({m['episode_id'] for m in pool if m['episode_id']!=teacher_id})==572
    assert plan['evaluation_milestones']==[512] and plan['anchor_epoch_boundaries']==[512]
    assert Path(plan['dataset_root']).resolve()==(P/'A_teacher_mixed_bank_preparation_20261104/CPU_union_reader_view').resolve()
    rows=[json.loads(s) for s in (Path(plan['dataset_root'])/'episodes.jsonl').read_text(encoding='utf-8').splitlines()]
    oldrows=[json.loads(s) for s in (P/'history_multi_epoch_20261031/episodes.jsonl').read_text(encoding='utf-8').splitlines()]
    assert rows[:715]==oldrows and len(rows)==716 and rows[-1]['episode_id']==teacher_id and rows[-1]['frames']==304
    assert read(plan['evaluation_metadata'])==read(P/'full572_wide_two_epochs_20261103/evaluation_metadata.json')
    import transition_pair_data
    assert Path(transition_pair_data.__file__).resolve()==(P/'full572_wide_two_epochs_20261103/transition_pair_data.py').resolve()
    if require_execution:
        scope=read(D/'SCOPED_DATA_ADMISSION.json')
        assert scope['status']=='admitted_only_for_matched512x2' and scope['source_admitted_for_this_experiment'] is True
        assert scope['training_updates_per_branch']==512 and scope['maximum_teacher_per_batch']==2
        assert scope['parent_checkpoint_sha256']==plan['parent_checkpoint_sha256']
        assert scope['teacher_episode_id']==teacher_id and scope['allowed_teacher_frames']==list(range(15,304))
        assert scope['manifest_sha256'][plan['branch']]==sha(plan['sampling_manifest'])
        assert scope['quarantine_contract_sha256']==sha(plan['quarantine_contract'])
        auth=read(D/'ROOT_EXECUTION_ADMISSION.json')
        assert auth['approved'] is True and auth['entry_sha256']==sha(__file__)
        assert sha(path) in auth['allowed_plan_sha256']
        assert sha(plan['parent_checkpoint'])==plan['parent_checkpoint_sha256']
        assert not (Path(plan['run'])/'STOP_AFTER_UPDATE').exists(),'Unknown/user/quality/owned STOP is never consumed here'
        # Actual capacity for one complete atomic checkpoint, not a reserve floor.
        import shutil
        assert shutil.disk_usage(Path(plan['run']).anchor).free>2*lineage['bytes']+16*2**20
    return plan,pool


def execute(args,plan,pool):
    import numpy as np,torch,shutil
    ROOT=Path(plan['dataset_root'])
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
        parent.update(state_normalization_mode='affine_q01q99_unclipped',normalization_variant='unclipped_affine',trial_updates=0,full_batch_plan_sha256=plan_sha,stage_index=19,legacy_parent_checkpoint=parent.get('parent_checkpoint'),parent_checkpoint=plan['parent_checkpoint'],parent_checkpoint_sha256=plan['parent_checkpoint_sha256'],parent_optimizer_steps=plan['parent_step'])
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
    from history_factor_bank import HistoryFactorBank as FullBank
    assert policy.history_mode==plan['history_mode']
    eval_meta=read(plan['evaluation_metadata']);metadata=pool+eval_meta
    bank=FullBank(policy,ROOT,metadata)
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
        fit_metrics=__import__('masked_fit_helpers').scalar_train_fit(policy,plan,ROOT,folder/'train_fit')
        target_metrics=__import__('masked_fit_helpers').scalar_train_fit(policy,dict(plan,fit_metadata=plan['target_fit_metadata']),ROOT,folder/'target_fit')
        teacher_metrics=__import__('masked_fit_helpers').scalar_train_fit(policy,dict(plan,fit_metadata=plan['teacher_fit_metadata']),ROOT,folder/'teacher_fit')
        write(folder/'TEACHER_FIT_CONTEXT.json',dict(source='quarantined_recovery_289_anchors',parent_training_seen=False,branch_training_seen=plan['branch']=='candidate',exact_seen_metadata_refers_to_parent=True,not_physical_success=True))
        publish(latest_evaluation=metrics,latest_scalar_TRAIN_fit=fit_metrics,latest_dense_target_fit=target_metrics,latest_teacher_fit=teacher_metrics)
    try:
        if args.resume and step>1:
            actual_restored=semantic();assert actual_restored==loaded_CPU_semantic,'Full model/masters/Adam restore differs from own saved checkpoint'
            write(run/('RESTORE_SEMANTIC_'+str(step)+'.json'),dict(status='passed_CPU_saved_vs_GPU_restored_model_masters_Adam',step=step,semantic_sha256=actual_restored,optimizer_reset=False))
        if step==0:
            assert policy.history_mode=='measured_state_only' and bool(torch.isfinite(model.history_embedder.weight).all())
            actual_initial=semantic();assert actual_initial==plan['parent_semantic_sha256'],'Inherited model/master/Adam differs from saved parent'
            write(run/'INITIAL_GPU_STATE.json',dict(semantic_sha256=actual_initial,parent_checkpoint_sha256=plan['parent_checkpoint_sha256'],optimizer_global_step=plan['parent_step'],optimizer_reset=False,history_mode='measured_state_only'))
            write(run/'INITIAL_FUNCTION_CHECK.json',dict(status='fresh_parent_saved_GPU_semantic_passed_interface_certificate_bound_not_rerun',parent_SHA=plan['parent_checkpoint_sha256'],parent_interface=plan['parent_interface_result'],fresh_GPU_interface_cases=0))
        with (run/'training_history.jsonl').open('a',encoding='utf-8',buffering=1) as f:
            while step<plan['trial_updates']:
                if (run/'STOP_AFTER_UPDATE').exists():save('explicit_stop');publish(stage='stopped_after_update',training_currently_running=False);return
                loss,norm,seconds=update(step);step+=1
                f.write(json.dumps(dict(step=step,optimizer_global_step=plan['parent_step']+step,loss=loss,grad_norm=norm,update_seconds=seconds,anchors=32,microbatch=plan['microbatch'],gradient_accumulation=32//plan['microbatch']))+'\n')
                if step%16==0:publish(stage='training',trial_updates=step,optimizer_global_step=plan['parent_step']+step,loss=loss,update_seconds=seconds)
                if step==1 or step%plan['save_every_updates']==0 or step in plan['anchor_epoch_boundaries']:save('planned_checkpoint')
                if step==1:
                    loss65,norm65,_=update(1);write(run/'NEXT_UPDATE_REFERENCE.json',dict(checkpoint_sha256=read(run/'latest_checkpoint.json')['sha256'],semantic_sha256=semantic(),loss_next_update=loss65,preview_not_counted=True));publish(stage='planned_reload_check_pause',trial_updates=1,training_currently_running=False);return
                if step==2 and args.resume:
                    ref=read(run/'NEXT_UPDATE_REFERENCE.json');actual=semantic();assert actual==ref['semantic_sha256'] and loss==ref['loss_next_update']
                    write(run/'STRICT_NEXT_UPDATE_RELOAD_CHECK.json',dict(status='passed_strict_model_masters_Adam_next_update',step=2,semantic_sha256=actual,optimizer_reset=False))
                    write(run/'SHORT_ADMISSION_RESULT.json',dict(status='passed_actual_own_parent1_newprocess2_strict',parent_SHA=plan['parent_checkpoint_sha256'],plan_SHA=plan_sha,actual2_semantic=actual,optimizer_reset=False))
                if step in plan['evaluation_milestones']:
                    publish(stage='evaluating_saved_milestone',trial_updates=step,optimizer_global_step=plan['parent_step']+step,training_currently_running=False);evaluate()
                    if step==plan['anchor_epoch_boundaries'][0]:
                        publish(stage='planned_task_review_pause',trial_updates=step,optimizer_global_step=plan['parent_step']+step,training_currently_running=False);return
                    if step==plan['trial_updates']:
                        publish(stage='complete_finite_full572_replay_continuation',trial_updates=step,optimizer_global_step=plan['parent_step']+step,training_currently_running=False);return
                    publish(stage='training',trial_updates=step,training_currently_running=True)
        publish(stage='complete_finite_full572_replay_continuation',trial_updates=step,training_currently_running=False)
    except Exception as exc:
        if consistent:save('exception_last_complete_update')
        publish(stage='failed_needs_analysis',error=repr(exc),traceback=traceback.format_exc(),training_currently_running=False);raise
    finally:
        bank.end_epoch_inputs()
        for handle in cut_handles:handle.remove()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--execute',action='store_true');ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    plan,pool=validate(args.plan,require_execution=args.execute)
    if args.execute:execute(args,plan,pool)
    else:print(json.dumps(dict(status='CPU_plan_validated_NOT_training',anchors=len(pool),microbatch=plan['microbatch'],effective_batch=32)))
