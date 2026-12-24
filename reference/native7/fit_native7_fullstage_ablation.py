"""Bounded full-phase8-episode continuation, paired uniform/gripper-weight3."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import sys
import time
import traceback

os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',HF_HUB_DISABLE_TELEMETRY='1')
W=Path('./workspace/b601_isaac_workflow');P=W/'posttraining_preparation';DATA=P/'native7_20261030_v2'
PRE=P/'native7_action_representation_20261030_152707/current_joint_delta6_gripper_absolute/representation_adapter.pt'
OUT=P/('native7_fullstage_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'));OUT.mkdir(exist_ok=False)
sys.path[:0]=[str(W),'./workspace/T-Rex']


def write(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


report=dict(status='starting',directory=str(OUT),predecessor=str(PRE),train_episodes=8,validation_episodes=8,
    full_dataset_training=False,task_success_evaluated=False,steps_each=1024,action_output_dim=7)
write(OUT/'report.json',report)
try:
    from native7_run_guard import require_exclusive_model_run
    report['resource_gate']=require_exclusive_model_run()
    import numpy as np
    import torch
    from native7_policy_runtime import Native7Policy
    from native7_state_dataset import Native7StateIndex
    from native7_feature_bank import FeatureBank
    started=time.perf_counter();plan=json.loads((P/'NATIVE7_FULLSTAGE_PLAN.json').read_text())
    write(OUT/'frozen_plan.json',plan)
    policy=Native7Policy(PRE);model=policy.model
    predecessor=torch.load(PRE,map_location='cpu',weights_only=True)
    trainable=set(predecessor['trainable_names'])
    for n,p in model.named_parameters():p.requires_grad_(n in trainable)
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    common={n:predecessor['fp32_master_state_dict'][n].clone() for n in parameters}
    source_stat=(policy.source_path.stat().st_size,policy.source_path.stat().st_mtime_ns)
    indexes={s:Native7StateIndex(DATA,s) for s in ['train','validation']}
    lookup={s:{r['episode_id']:i for i,r in enumerate(x.base.rows)} for s,x in indexes.items()}
    bank=FeatureBank(policy,limit=48)
    report.update(status='caching_current_observations',frozen_plan=str(P/'NATIVE7_FULLSTAGE_PLAN.json'),
        cached_observations_planned=len(plan['metadata']),train_anchors=len(plan['training_indices']),
        evaluation_anchors=len(plan['evaluation_indices']),phase_labels_are_model_inputs=False,
        train_unique_source_frames=plan['train_unique_source_frames'],loss_branches=plan['loss_branches'])
    write(OUT/'report.json',report)
    for i,meta in enumerate(plan['metadata']):
        index=indexes[meta['split']];ri=lookup[meta['split']][meta['episode_id']]
        sample=index[(index.base.ends[ri-1] if ri else 0)+meta['frame']]
        bank.add(sample,meta)
        if (i+1)%128==0:
            report['observations_cached']=i+1;write(OUT/'report.json',report)
            print('FULLSTAGE_CACHE',i+1,len(plan['metadata']),time.perf_counter()-started,flush=True)
    eval_indices=plan['evaluation_indices'];eval_meta=[plan['metadata'][i] for i in eval_indices]
    write(OUT/'sample_selection.json',eval_meta)
    np.save(OUT/'selected_current_measured_states.npy',np.stack([bank.cpu[i]['state_raw'] for i in eval_indices]))
    gen=torch.Generator(device='cuda').manual_seed(20261031)
    noises=[torch.randn((1,16,7),device='cuda',dtype=torch.bfloat16,generator=gen).cpu() for i in eval_indices]
    np.save(OUT/'evaluation_noises.npy',np.stack([n.float().numpy()[0] for n in noises]))

    def evaluate(label):
        folder=OUT/label;folder.mkdir();predictions=[];flows=[];start=time.perf_counter()
        with torch.no_grad():
            for j,(i,noise) in enumerate(zip(eval_indices,noises)):
                noise=noise.cuda()
                flows.append(bank.losses(i,noise,torch.tensor([.5],device='cuda',dtype=torch.bfloat16)).cpu().numpy())
                predictions.append(bank.predict(i,noise)[None])
                if (j+1)%128==0:print('FULLSTAGE_EVALUATING',label,j+1,len(eval_indices),flush=True)
        predicted=np.stack(predictions);expert=np.stack([bank.cpu[i]['raw'] for i in eval_indices])
        valid=np.stack([bank.cpu[i]['mask'][0,:,0].numpy() for i in eval_indices]);states=np.stack([bank.cpu[i]['state_raw'] for i in eval_indices])
        np.savez_compressed(folder/'decoded_chunks.npz',predicted_action_raw=predicted,expert_action_raw=expert,valid=valid,
            current_state_raw=states,flow_mse_channels=np.stack(flows))
        result=dict(status='complete',fixed_noise_draws_per_anchor=1,summaries={},seconds=time.perf_counter()-start,
            validation_scope='same8held-out episodes, full-stage anchors; report only')
        phases=sorted({r['phase_for_selection_only'] for r in eval_meta})
        for split in ['train','validation']:
            for phase in ['all']+phases:
                selected=[j for j,r in enumerate(eval_meta) if r['split']==split and (phase=='all' or r['phase_for_selection_only']==phase)]
                if not selected:continue
                errors=[];closed_errors=[];decisions=[];row_rmse=[]
                for j in selected:
                    truth=expert[j][valid[j]];prediction=predicted[j][:,valid[j],:]
                    error=prediction-truth[None];errors.append(error.reshape(-1,7));row_rmse.append(float(np.sqrt((error[:,:,:6]**2).mean())))
                    closed=truth[:,6]==0
                    if closed.any():closed_errors.extend((np.abs(error[:,:,6][:,closed])*7).ravel().tolist())
                    decisions.extend(((prediction[:,:,6]>=.008/.007)==(truth[None,:,6]>=.008/.007)).ravel().tolist())
                error=np.concatenate(errors,axis=0)
                result['summaries'][split+'/'+phase]=dict(anchors=len(selected),joint_rmse_rad=float(np.mean(row_rmse)),
                    gripper_slider_command_mae_mm=float(np.abs(error[:,6]).mean()*7),
                    gripper_open_closed_accuracy=float(np.mean(decisions)),closed_command_frames=len(closed_errors),
                    closed_command_slider_mae_mm=float(np.mean(closed_errors)) if closed_errors else None,
                    closed_command_within1mm_fraction=float(np.mean(np.asarray(closed_errors)<=1)) if closed_errors else None,
                    fixed_tau05_channel_mse=np.stack(flows)[selected].mean(0).tolist())
        write(folder/'evaluation.json',result)
        print('FULLSTAGE_EVALUATION',label,json.dumps({s:result['summaries'][s+'/all'] for s in ['train','validation']}),flush=True)
        return result

    report['baseline']=evaluate('before')
    outcomes={}
    for branch,weights in plan['loss_branches'].items():
        with torch.no_grad():
            for n,p in parameters.items():p.copy_(common[n].to(p.device,p.dtype))
        masters={n:torch.nn.Parameter(v.cuda().clone()) for n,v in common.items()}
        optimizer=torch.optim.AdamW(list(masters.values()),lr=.0003,weight_decay=.01)
        loss_weights=torch.tensor(weights,device='cuda',dtype=torch.float32)
        generator=torch.Generator(device='cuda').manual_seed(424242)
        history=[];start=time.perf_counter();report.update(status='training',active_branch=branch)
        write(OUT/'report.json',report)
        for step in range(1024):
            assert time.perf_counter()-start<1200,'20minute branch wall cap'
            model.zero_grad(set_to_none=True);optimizer.zero_grad(set_to_none=True);value=0.;channel=np.zeros(7)
            for micro in range(2):
                index=plan['training_draw_indices'][2*step+micro]
                noise=torch.randn((1,16,7),device='cuda',dtype=torch.bfloat16,generator=generator)
                tau=torch.rand((1,),device='cuda',generator=generator).clamp(.05,.95).to(torch.bfloat16)
                losses=bank.losses(index,noise,tau);loss=(losses*loss_weights).sum()/loss_weights.sum();assert torch.isfinite(loss)
                (loss/2).backward();value+=float(loss.detach())/2;channel+=losses.detach().cpu().numpy()/2
            for n,p in parameters.items():
                assert p.grad is not None and torch.isfinite(p.grad).all(),n
                masters[n].grad=p.grad.float().clone()
            norm=torch.nn.utils.clip_grad_norm_(list(masters.values()),1.);assert torch.isfinite(norm)
            optimizer.step()
            with torch.no_grad():
                for n,p in parameters.items():p.copy_(masters[n].to(p.dtype))
            history.append(dict(step=step+1,weighted_loss=value,unweighted_channel_mse=channel.tolist(),grad_norm=float(norm)))
            if (step+1)%128==0:
                report.setdefault('optimizer_steps_by_branch',{})[branch]=step+1;write(OUT/'report.json',report)
                print('FULLSTAGE_UPDATE',branch,step+1,value,time.perf_counter()-start,flush=True)
        model.zero_grad(set_to_none=True);fit_seconds=time.perf_counter()-start
        result=evaluate(branch+'_after');folder=OUT/branch;folder.mkdir()
        adapter={k:v for k,v in predecessor.items() if k not in ['optimizer','state_dict','fp32_master_state_dict']}
        adapter.update(state_dict={n:p.detach().cpu().clone() for n,p in parameters.items()},
            fp32_master_state_dict={n:p.detach().cpu().clone() for n,p in masters.items()},optimizer=optimizer.state_dict(),
            optimizer_steps=1024,predecessor_adapter=str(PRE),predecessor_adapter_sha256=hashlib.sha256(PRE.read_bytes()).hexdigest(),
            fullstage_training_scope='same8train episodes,10820unique source frames covered by sampled16-step labels',
            loss_weights=weights,frozen_fullstage_plan=str(P/'NATIVE7_FULLSTAGE_PLAN.json'))
        checkpoint=folder/'adapter.pt';torch.save(adapter,checkpoint);write(folder/'training_history.json',history)
        outcomes[branch]=dict(status='complete',checkpoint=str(checkpoint),evaluation=result,fit_seconds=fit_seconds)
        write(folder/'report.json',outcomes[branch]);report['outcomes']=outcomes;write(OUT/'report.json',report)
        del optimizer,masters,adapter
        model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    assert not policy.active_tactile_calls
    assert source_stat==(policy.source_path.stat().st_size,policy.source_path.stat().st_mtime_ns)
    report.update(status='complete',active_branch=None,all_training_stopped=True,original_checkpoint_unchanged=True,
        total_seconds=time.perf_counter()-started,completed_at=datetime.datetime.now().isoformat())
    write(OUT/'report.json',report);print('FULLSTAGE_COMPLETE',OUT,flush=True)
except Exception as error:
    report.update(status='failed',error=repr(error),traceback=traceback.format_exc());write(OUT/'report.json',report)
    traceback.print_exc();raise
