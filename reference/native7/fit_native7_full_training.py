"""Prepared full-data trainer. DEFAULT IS VALIDATION ONLY; --execute is required."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import os
import sys
import time
import traceback

W=Path('./workspace/b601_isaac_workflow');P=W/'posttraining_preparation'
sys.path[:0]=[str(W),'./workspace/T-Rex']

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(path,value):
    path=Path(path);temp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    for attempt in range(8):
        try:temp.replace(path);return
        except PermissionError:
            if attempt==7:raise
            time.sleep(.1*(attempt+1))

def validate_plan(path):
    plan=read(path);root=Path(path).parent
    assert plan['status']=='prepared_not_started' and plan['first_stage_full_passes']==1
    assert plan['train_episodes']==572 and plan['validation_episodes']==143
    assert plan['action_dim']==7 and plan['gradient_accumulation']==8
    assert plan['trainable_parameters']==6733831 and plan['loss_weights']==[1,1,1,1,1,1,3]
    assert not plan['fitted_debug_weights_used'] and not plan['teleoperation_included'] and not plan['mujoco_training_data_included']
    assert sha(plan['initial_adapter'])==plan['initial_adapter_sha256']
    for name,h in plan['source_metadata_sha256'].items():assert sha(root/name)==h
    for name,h in plan.get('prepared_artifact_sha256',{}).items():assert sha(root/name)==h,'Prepared artifact changed: '+name
    for name,h in plan.get('source_code_sha256',{}).items():assert sha(name)==h,'Prepared source changed: '+name
    train=read(root/'training_anchors.json');val=read(root/'validation_anchors.json')
    assert len(train)==plan['train_anchors'] and len(val)==plan['validation_anchors']
    assert all(m['split']=='train' for m in train) and all(m['split']=='validation' for m in val)
    assert not {m['episode_id'] for m in train}&{m['episode_id'] for m in val}
    assert math.ceil(len(train)/8)==plan['total_optimizer_steps']
    return plan,train,val

def execute(args,plan,train,val):
    # No model, CUDA, optimizer or background task is constructed on the default path.
    from native7_run_guard import require_exclusive_model_run
    gate=require_exclusive_model_run()
    import ctypes
    import shutil
    import numpy as np
    import torch
    from native7_policy_runtime import Native7Policy
    from native7_streaming_bank import StreamingFeatureBank
    prepared=Path(args.plan).parent;plan_hash=sha(args.plan)
    if args.resume:
        run=Path(args.resume).resolve();assert run.parent==P.resolve() and run.name.startswith('native7_full_training_')
        assert sha(run/'training_plan.json')==plan_hash
        latest=read(run/'latest_checkpoint.json');checkpoint=Path(latest['path'])
        assert checkpoint.resolve().is_relative_to((run/'checkpoints').resolve())
        assert sha(checkpoint)==latest['sha256'],'Resume checkpoint checksum mismatch'
    else:
        run=P/('native7_full_training_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'));run.mkdir(exist_ok=False)
        (run/'training_plan.json').write_bytes(Path(args.plan).read_bytes());checkpoint=Path(plan['initial_adapter'])
    assert shutil.disk_usage(run.drive+'/').free/2**30>=plan['starting_free_disk_gib']
    lock=(run/'training.lock').open('a+b')
    import msvcrt
    lock.seek(0)
    if lock.read(1)==b'':lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    started=time.perf_counter();status=dict(status='loading',run=str(run),prepared_directory=str(prepared),
        plan_sha256=plan_hash,training_started=False,optimizer_steps=0,resource_gate=gate)
    def publish(**extra):
        status.update(updated_at=datetime.datetime.now().isoformat(),**extra)
        write(run/'status.json',status);write(P/'FULL_NATIVE7_TRAINING_ACTIVE.json',status)
    publish()
    def memory_status():
        class Memory(ctypes.Structure):
            _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),
                ('total_phys',ctypes.c_ulonglong),('avail_phys',ctypes.c_ulonglong),
                ('total_commit',ctypes.c_ulonglong),('avail_commit',ctypes.c_ulonglong),
                ('total_virtual',ctypes.c_ulonglong),('avail_virtual',ctypes.c_ulonglong),('avail_extended',ctypes.c_ulonglong)]
        value=Memory();value.length=ctypes.sizeof(Memory)
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value))
        return dict(free_ram_gib=value.avail_phys/2**30,free_commit_gib=value.avail_commit/2**30)
    try:
        if 'source_checkpoint_sha256' in plan:
            assert sha(plan['source_checkpoint'])==plan['source_checkpoint_sha256'],'Original midtrain checkpoint changed'
        for line in (prepared/'episodes.jsonl').read_text(encoding='utf-8').splitlines():
            row=json.loads(line)
            for source_key,hash_key in [('trajectory','trajectory_sha256'),('frame_paths','frame_paths_sha256'),('audit_path','audit_sha256')]:
                assert sha(row[source_key])==row[hash_key],'Audited source changed: '+row['episode_id']
            assert sha(Path(row['run'])/'config.json')==row['source_config_sha256']
        initial=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if args.resume:assert initial['full_training_plan_sha256']==plan_hash
        policy=Native7Policy(checkpoint);model=policy.model
        names=initial['trainable_names'];named=dict(model.named_parameters())
        assert set(names)==set(initial['fp32_master_state_dict'])
        for n,p in model.named_parameters():p.requires_grad_(n in names)
        parameters={n:named[n] for n in names}
        masters={n:torch.nn.Parameter(initial['fp32_master_state_dict'][n].cuda().float().clone()) for n in names}
        groups=[]
        for label,lr,selected in [('boundary_state',plan['boundary_state_lr'],[n for n in names if '.lora_' not in n]),
                                  ('action_lora',plan['lora_lr'],[n for n in names if '.lora_' in n])]:
            groups.append(dict(params=[masters[n] for n in selected],lr=lr,initial_lr=lr,group_name=label))
        optimizer=torch.optim.AdamW(groups,betas=tuple(plan['optimizer']['betas']),eps=plan['optimizer']['eps'],weight_decay=plan['optimizer']['weight_decay'])
        step=int(initial.get('optimizer_steps',0));start_step=step
        weights_consistent_with_step=True
        if args.resume:optimizer.load_state_dict(initial['optimizer'])
        bank=StreamingFeatureBank(policy,prepared,train+val,plan['cpu_feature_cache_entries'],plan['gpu_feature_cache_entries'])
        weights=torch.tensor(plan['loss_weights'],device='cuda',dtype=torch.float32)
        episode_lengths={k:v['frames'] for k,v in read(prepared/'episode_label_coverage.json').items()}
        covered={k:np.zeros(n,bool) for k,n in episode_lengths.items()}
        for meta in train[:step*8]:covered[meta['episode_id']][meta['frame']:meta['frame']+16]=True
        source_stat=(policy.source_path.stat().st_size,policy.source_path.stat().st_mtime_ns)
        last_checkpoint=step if args.resume else -1
        history=run/'training_history.jsonl'
        def save_checkpoint(reason):
            nonlocal last_checkpoint
            if step==last_checkpoint:return
            folder=run/'checkpoints'/f'step_{step:06d}'
            if folder.exists():
                # Preserve a partial directory left by a crashed write.
                folder=run/'checkpoints'/(f'step_{step:06d}_retry_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            folder.mkdir(parents=True,exist_ok=False)
            adapter={k:v for k,v in initial.items() if k not in ['optimizer','state_dict','fp32_master_state_dict']}
            adapter.update(optimizer_steps=step,full_training_plan_sha256=plan_hash,
                full_training_run=str(run),state_dict={n:p.detach().cpu().clone() for n,p in parameters.items()},
                fp32_master_state_dict={n:p.detach().cpu().clone() for n,p in masters.items()},optimizer=optimizer.state_dict(),
                training_scope='572train episodes only; one frozen full-label pass',loss_weights=plan['loss_weights'])
            target=folder/'adapter.pt';temp=folder/'adapter.pt.tmp';torch.save(adapter,temp);temp.replace(target)
            item=dict(path=str(target),step=step,sha256=sha(target),plan_sha256=plan_hash,reason=reason)
            write(folder/'checkpoint.json',item);write(run/'latest_checkpoint.json',item);last_checkpoint=step
            # Only own registered adapter files are pruned. Original and external paths are never traversed.
            ckpts=sorted((run/'checkpoints').glob('step_*/checkpoint.json'))
            for f in ckpts[:-2]:
                old=read(f);n=int(old['step'])
                if n%1024==0 or n==plan['total_optimizer_steps']:continue
                target=Path(old['path']).resolve()
                assert target.parent.parent==(run/'checkpoints').resolve() and old['plan_sha256']==plan_hash
                if target.exists():target.unlink()
            publish(latest_checkpoint=item)
        def evaluate():
            folder=run/'validation'/f'step_{step:06d}';folder.mkdir(parents=True,exist_ok=False)
            preds=[];truth=[];masks=[];states=[];losses=[]
            with torch.no_grad():
                gen=torch.Generator(device='cuda').manual_seed(20261031)
                for j,meta in enumerate(val):
                    i=len(train)+j;c=bank.get(i)
                    noise=torch.randn((1,16,7),device='cuda',dtype=torch.bfloat16,generator=gen)
                    preds.append(bank.predict(i,noise));truth.append(c['raw']);masks.append(c['mask'][0,:,0].cpu().numpy());states.append(c['state_raw'])
                    losses.append(bank.losses(i,noise,torch.tensor([.5],device='cuda',dtype=torch.bfloat16)).cpu().numpy())
            predicted=np.asarray(preds);expert=np.asarray(truth);valid=np.asarray(masks);error=(predicted-expert)[valid]
            result=dict(step=step,anchors=len(val),joint_rmse_rad=float(np.sqrt((error[:,:6]**2).mean())),
                gripper_slider_command_mae_mm=float(np.abs(error[:,6]).mean()*7),flow_channel_mse=np.asarray(losses).mean(0).tolist(),
                validation_for_reporting_only=True,task_success_evaluated=False)
            np.savez_compressed(folder/'decoded_chunks.npz',predicted_action_raw=predicted[:,None],expert_action_raw=expert,
                valid=valid,current_state_raw=np.asarray(states));write(folder/'evaluation.json',result)
            write(folder/'sample_selection.json',val);publish(latest_validation=result)
        total=plan['total_optimizer_steps'];publish(status='training',training_started=True,training_currently_running=True,
            optimizer_steps=step,total_optimizer_steps=total)
        with history.open('a',encoding='utf-8',buffering=1) as log:
            while step<total:
                if (run/'STOP_AFTER_UPDATE').exists():save_checkpoint('requested_stop');publish(status='stopped_after_update',training_currently_running=False);break
                if step%16==0:
                    assert shutil.disk_usage(run.drive+'/').free/2**30>=plan['minimum_free_disk_gib'],'Disk below reserved floor'
                    memory=memory_status()
                    assert memory['free_ram_gib']>=12 and memory['free_commit_gib']>=16,'RAM/commit below runtime reserve'
                    assert bank.counters()['cpu_entries']<=plan['cpu_feature_cache_entries']
                warmup=plan['warmup_updates']
                factor=(step+1)/warmup if step<warmup else plan['min_lr_factor']+(1-plan['min_lr_factor'])*.5*(1+math.cos(math.pi*(step-warmup)/max(1,total-warmup-1)))
                for group in optimizer.param_groups:group['lr']=group['initial_lr']*factor
                model.zero_grad(set_to_none=True);optimizer.zero_grad(set_to_none=True)
                generator=torch.Generator(device='cuda').manual_seed(20261030+step)
                indices=range(step*8,min((step+1)*8,len(train)));count=len(indices);value=0.;channel=np.zeros(7)
                for i in indices:
                    assert train[i]['split']=='train'
                    noise=torch.randn((1,16,7),device='cuda',dtype=torch.bfloat16,generator=generator)
                    tau=torch.rand((1,),device='cuda',generator=generator).clamp(.05,.95).to(torch.bfloat16)
                    mse=bank.losses(i,noise,tau);loss=(mse*weights).sum()/weights.sum();assert torch.isfinite(loss)
                    (loss/count).backward();value+=float(loss.detach())/count;channel+=mse.detach().cpu().numpy()/count
                    m=train[i];covered[m['episode_id']][m['frame']:m['frame']+16]=True
                for n,p in parameters.items():
                    assert p.grad is not None and torch.isfinite(p.grad).all(),n
                    masters[n].grad=p.grad.float().clone()
                norm=torch.nn.utils.clip_grad_norm_(list(masters.values()),plan['optimizer']['gradient_clip_norm']);assert torch.isfinite(norm)
                weights_consistent_with_step=False
                optimizer.step()
                with torch.no_grad():
                    for n,p in parameters.items():p.copy_(masters[n].to(p.dtype))
                step+=1;weights_consistent_with_step=True
                log.write(json.dumps(dict(step=step,weighted_loss=value,channel_mse=channel.tolist(),grad_norm=float(norm),
                    learning_rates={g['group_name']:g['lr'] for g in optimizer.param_groups},elapsed_seconds=time.perf_counter()-started))+'\n')
                if step%16==0 or step==total:
                    done=min(step*8,len(train));elapsed=time.perf_counter()-started
                    publish(status='training',optimizer_steps=step,anchors_seen=done,
                        episodes_seen=sum(bool(c.any()) for c in covered.values()),unique_train_labels_seen=sum(int(c.sum()) for c in covered.values()),
                        last_weighted_loss=value,cache=bank.counters(),wall_seconds=elapsed,
                        memory=memory_status(),
                        rough_remaining_wall_seconds=elapsed/max(1,step-start_step)*(total-step))
                    print('FULL_TRAIN_UPDATE',step,total,value,flush=True)
                if step%plan['checkpoint_every_updates']==0 or step==total:save_checkpoint('periodic_or_final')
                if (run/'STOP_AFTER_UPDATE').exists():
                    save_checkpoint('requested_stop');publish(status='stopped_after_update',training_currently_running=False);break
                if step%plan['evaluate_every_updates']==0 or step==total:evaluate()
            else:
                assert sum(int(c.sum()) for c in covered.values())==771834
                publish(status='complete_one_full_pass',optimizer_steps=step,all_train_labels_covered=True,training_currently_running=False)
        assert source_stat==(policy.source_path.stat().st_size,policy.source_path.stat().st_mtime_ns)
        assert not policy.active_tactile_calls
    except Exception as ex:
        if 'save_checkpoint' in locals() and 'masters' in locals():
            try:
                if weights_consistent_with_step and all(torch.isfinite(p).all() for p in masters.values()):
                    save_checkpoint('exception_at_last_completed_update')
            except Exception as checkpoint_error:
                status['emergency_checkpoint_error']=repr(checkpoint_error)
        publish(status='failed_needs_analysis',error=repr(ex),traceback=traceback.format_exc(),training_currently_running=False)
        raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--resume',default=None);args=parser.parse_args();plan,train,val=validate_plan(args.plan)
    if not args.execute:
        assert args.resume is None,'Resume also requires explicit --execute'
        print(json.dumps(dict(status='plan_validated_training_NOT_started',train_episodes=572,validation_episodes=143,
            train_anchors=len(train),optimizer_updates_planned=plan['total_optimizer_steps'],optimizer_created=False,
            cuda_model_created=False,launch_requires_explicit_execute=True)),flush=True);return
    execute(args,plan,train,val)

if __name__=='__main__':main()
