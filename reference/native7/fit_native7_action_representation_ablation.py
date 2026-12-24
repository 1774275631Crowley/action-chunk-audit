"""Matched bounded absolute-vs-joint-residual flow experiment, Native7 execution.

Both branches see actual current state. Boundary layers reset identically;
all other adapter tensors start from the same completed native-state adapter.
"""
from pathlib import Path
import datetime
import hashlib
import json
import os
import sys
import time
import traceback

os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',HF_HUB_DISABLE_TELEMETRY='1')
W=Path('./workspace/b601_isaac_workflow')
DATA=W/'posttraining_preparation/native7_20261030_v2'
PRE=W/'posttraining_preparation/native7_native_state_ablation_20261030_144952'
CHECKPOINT=PRE/'actual/state_adapter.pt'
OUT=W/'posttraining_preparation'/('native7_action_representation_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
OUT.mkdir(exist_ok=False)
sys.path[:0]=[str(W),'./workspace/T-Rex']


def write(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


report=dict(status='starting',directory=str(OUT),train_episodes=8,validation_episodes=8,
    steps_each=512,full_dataset_training=False,task_success_evaluated=False,
    output_action_dim=7,current_measured_state_both_branches=True,
    validation_use='fixed reporting only; no early stopping/model selection')
write(OUT/'report.json',report)
try:
    from native7_run_guard import require_exclusive_model_run
    report['resource_gate']=require_exclusive_model_run()
    import numpy as np
    import torch
    from PIL import Image
    from native7_action_codec import encode,decode,check_roundtrip,MODES
    from native7_policy_runtime import Native7Policy,BOUNDARY,SCHEMA
    from prepare_isaac_native7 import Native7Index
    from qwen_vla import split_slow_fast_embeds,extend_position_ids_for_flare
    assert check_roundtrip()
    began=time.perf_counter()
    policy=Native7Policy(CHECKPOINT)
    model=policy.model
    predecessor=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    original_stat=(policy.source_path.stat().st_size,policy.source_path.stat().st_mtime_ns)
    trainable=set(predecessor['trainable_names'])
    for name,p in model.named_parameters():p.requires_grad_(name in trainable)
    parameters={name:p for name,p in model.named_parameters() if p.requires_grad}
    assert set(parameters)==trainable
    # Reset all action boundary tensors with one common seed, independently of
    # each branch's units. Preserve the same warm-started LoRA and state encoder.
    torch.manual_seed(31416)
    common={}
    for name,p in parameters.items():
        if name in BOUNDARY:
            value=torch.empty(p.shape,dtype=torch.float32)
            torch.nn.init.xavier_uniform_(value) if value.ndim>=2 else torch.nn.init.zeros_(value)
            common[name]=value
        else:
            common[name]=predecessor['fp32_master_state_dict'][name].clone()
    common_hash={n:hashlib.sha256(v.numpy().tobytes()).hexdigest() for n,v in common.items()}
    stats=json.loads((W/'posttraining_preparation/NATIVE7_ACTION_REPRESENTATION_STATISTICS.json').read_text())
    assert stats['validation_used'] is False
    selection=json.loads((PRE/'sample_selection.json').read_text())
    write(OUT/'sample_selection.json',selection)
    write(OUT/'normalization_by_representation.json',stats)
    caches=[]
    indexes={s:Native7Index(DATA,s) for s in ['train','validation']}
    lookup={s:{r['episode_id']:i for i,r in enumerate(x.rows)} for s,x in indexes.items()}
    generator=torch.Generator(device='cuda').manual_seed(20261030)
    extras=torch.Generator(device='cuda').manual_seed(20261101)
    for item in selection:
        index=indexes[item['split']];i=lookup[item['split']][item['episode_id']]
        sample=index[(index.ends[i-1] if i else 0)+item['frame']]
        images=[Image.open(sample['images'][v]).convert('RGB') for v in ['global','wrist']]
        content=[{'type':'image'},{'type':'text','text':sample['instruction']},{'type':'image'}]
        text=policy.processor.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
        batch=policy.processor(text=text,images=images,return_tensors='pt',padding=False)
        ids,attention,grid=batch.input_ids.cuda(),batch.attention_mask.cuda(),batch.image_grid_thw.cuda()
        with torch.no_grad():
            embedded=model.prepare_inputs_embeds(input_ids=ids,pixel_values=batch.pixel_values.cuda().to(torch.bfloat16),image_grid_thw=grid)
            merge=model.visual.spatial_merge_size;nt=int(grid[0,0]*(grid[0,1]//merge)*(grid[0,2]//merge))
            slow,fast=split_slow_fast_embeds(embedded,ids,model.image_token_id,nt)
            pos,_=model.get_rope_index(input_ids=ids,image_grid_thw=grid,attention_mask=attention)
            pos=pos[:,:,:slow.shape[1]]
            slow=torch.cat([slow,model.flare_queries.expand(1,-1,-1)],dim=1)
            pos=extend_position_ids_for_flare(pos,model.n_flare_tokens)
        state=np.asarray(sample['audit_only']['state_raw'],dtype=np.float64)
        state_norm=np.clip(2*(state-policy.state_lo)/(policy.state_hi-policy.state_lo+1e-8)-1,-1,1)
        raw=sample['action_raw']
        clean={}
        for mode in MODES:
            lo,hi=[np.asarray(stats[mode][k]) for k in ['q01','q99']]
            target=encode(raw,state,mode)
            clean[mode]=torch.tensor(2*(target-lo)/(hi-lo+1e-8)-1,device='cuda',dtype=torch.bfloat16)[None]
        caches.append(dict(metadata=item,slow=slow.detach(),fast=fast.detach(),pos=pos,attention=attention,
            raw=raw,state_raw=state,state_norm=torch.tensor(state_norm,device='cuda',dtype=torch.bfloat16)[None],
            mask=torch.tensor(sample['action_valid_mask'],device='cuda')[None,:,None],clean=clean,
            noises=[torch.randn((1,16,7),generator=generator,device='cuda',dtype=torch.bfloat16)]+
                   [torch.randn((1,16,7),generator=extras,device='cuda',dtype=torch.bfloat16) for _ in range(2)]))
    np.save(OUT/'selected_current_measured_states.npy',np.stack([c['state_raw'] for c in caches]))
    train=[c for c in caches if c['metadata']['split']=='train'];assert len(train)==32 and len(caches)==64

    def token(c):return model.state_embedder(c['state_norm']).unsqueeze(1)

    def velocity(c,noise,tau,mode):
        full=torch.cat([c['slow'],c['fast'],token(c),model.t_embedder(tau.expand(1)).unsqueeze(1),
            model.x_embedder((1-tau)*c['clean'][mode]+tau*noise)],dim=1)
        ln=c['slow'].shape[1]
        output=model.model(inputs_embeds=full,position_ids=c['pos'],attention_mask=c['attention'],use_cache=False,
            latent_indexes=torch.arange(ln,device='cuda'),action_indexes=torch.arange(ln,full.shape[1],device='cuda'),
            tactile_indexes=torch.arange(0,0,device='cuda'))
        return model.final_layer(output.last_hidden_state[:,-16:])

    def loss_channels(c,noise,tau,mode):
        error=(velocity(c,noise,tau,mode).float()-(noise-c['clean'][mode]).float())**2
        return (error*c['mask']).sum((0,1))/c['mask'].sum()

    def evaluate(mode,label):
        folder=OUT/label;folder.mkdir()
        predictions=[];flows=[]
        with torch.no_grad():
            for c in caches:
                flows.append(loss_channels(c,c['noises'][0],torch.tensor([.5],device='cuda',dtype=torch.bfloat16),mode).cpu().numpy())
                lo,hi=[np.asarray(stats[mode][k]) for k in ['q01','q99']]
                row=[]
                for noise in c['noises']:
                    x=model.forward_flow_action_full(inputs_embeds=c['slow'],position_ids=c['pos'],noise=noise.clone(),
                        attention_mask=c['attention'],fast_embeds=c['fast'],state_embeds=token(c),num_steps=10)
                    internal=.5*(x.float().cpu().numpy()[0]+1)*(hi-lo+1e-8)+lo
                    row.append(decode(internal,c['state_raw'],mode))
                predictions.append(np.stack(row))
        predicted=np.stack(predictions);expert=np.stack([c['raw'] for c in caches]);valid=np.stack([c['mask'][0,:,0].cpu().numpy() for c in caches])
        np.savez_compressed(folder/'decoded_chunks.npz',predicted_action_raw=predicted,expert_action_raw=expert,
            valid=valid,current_state_raw=np.stack([c['state_raw'] for c in caches]),flow_mse_channels=np.stack(flows))
        result=dict(mode=mode,decoding_noise_repeats=3,summaries={},flow_metrics_not_comparable_across_normalizations=True)
        for split in ['train','validation']:
            for phase in ['all','grasp','lift','insert','retract_open']:
                selected=[i for i,c in enumerate(caches) if c['metadata']['split']==split and (phase=='all' or c['metadata']['phase_for_selection_only']==phase)]
                values=[]
                for i in selected:
                    error=predicted[i][:,valid[i],:]-expert[i][valid[i]][None]
                    values.append(dict(joint_rmse_rad=float(np.sqrt((error[:,:,:6]**2).mean())),
                        gripper_slider_command_mae_mm=float(np.abs(error[:,:,6]).mean()*7),
                        gripper_open_closed_accuracy=float(((predicted[i][:,valid[i],6]>=.008/.007)==(expert[i][valid[i],6][None]>=.008/.007)).mean()),
                        predicted_gripper_raw_mean=float(predicted[i][:,valid[i],6].mean()),
                        expert_gripper_raw_mean=float(expert[i][valid[i],6].mean())))
                result['summaries'][split+'/'+phase]=dict(anchors=len(selected),fixed_tau05_flow_mse=float(np.stack(flows)[selected].mean()),
                    **{k:float(np.mean([v[k] for v in values])) for k in values[0]})
        write(folder/'evaluation.json',result)
        print('REPRESENTATION_EVALUATION',mode,json.dumps({s:result['summaries'][s+'/all'] for s in ['train','validation']}),flush=True)
        return result

    report.update(status='training',common_boundary_reset_seed=31416,common_initial_sha256=common_hash,
        trainable_parameter_count=sum(p.numel() for p in parameters.values()),
        action_normalization='per-representation train-only affine, no clipping; same absolute gripper scale',
        experimental_change='joint residual parameterization plus matching train-fitted residual scale; decoded physical errors are primary',
        input_state_mode='actual',initial_state_and_lora_shared=True,no_tactile=True)
    outcomes={}
    for mode,label in zip(MODES,['absolute_after','current_delta6_after']):
        branch=OUT/mode;branch.mkdir()
        with torch.no_grad():
            for n,p in parameters.items():p.copy_(common[n].to(p.device,p.dtype))
        masters={n:torch.nn.Parameter(v.cuda().clone()) for n,v in common.items()}
        optimizer=torch.optim.AdamW(list(masters.values()),lr=.0003,weight_decay=.01)
        rng=np.random.default_rng(424242);noisegen=torch.Generator(device='cuda').manual_seed(424242)
        order=rng.permutation(32).tolist();history=[];start=time.perf_counter()
        report.update(active_branch=mode);write(OUT/'report.json',report)
        for step in range(512):
            assert time.perf_counter()-start<1200,'20 minute branch wall cap'
            model.zero_grad(set_to_none=True);optimizer.zero_grad(set_to_none=True);value=0.
            for micro in range(2):
                flat=2*step+micro
                if flat and flat%32==0:order=rng.permutation(32).tolist()
                c=train[order[flat%32]]
                noise=torch.randn((1,16,7),device='cuda',dtype=torch.bfloat16,generator=noisegen)
                tau=torch.rand((1,),device='cuda',generator=noisegen).clamp(.05,.95).to(torch.bfloat16)
                loss=loss_channels(c,noise,tau,mode).mean();assert torch.isfinite(loss)
                (loss/2).backward();value+=float(loss.detach())/2
            for n,p in parameters.items():
                assert p.grad is not None and torch.isfinite(p.grad).all(),n
                masters[n].grad=p.grad.float().clone()
            norm=torch.nn.utils.clip_grad_norm_(list(masters.values()),1.);assert torch.isfinite(norm)
            optimizer.step()
            with torch.no_grad():
                for n,p in parameters.items():p.copy_(masters[n].to(p.dtype))
            history.append(dict(step=step+1,loss=value,grad_norm=float(norm)))
            if (step+1)%64==0:
                report.setdefault('optimizer_steps_by_branch',{})[mode]=step+1
                write(OUT/'report.json',report)
                print('REPRESENTATION_UPDATE',mode,step+1,value,time.perf_counter()-start,flush=True)
        model.zero_grad(set_to_none=True)
        evaluated=evaluate(mode,label)
        adapter={k:v for k,v in predecessor.items() if k not in ['optimizer','state_dict','fp32_master_state_dict']}
        adapter.update(format='b601.native7.state_action_representation_adapter.v4',action_representation=mode,
            executor_action_schema=SCHEMA,normalization=stats[mode],state_input_mode='actual',optimizer_steps=512,
            common_boundary_reset_seed=31416,predecessor_adapter=str(CHECKPOINT),
            state_dict={n:p.detach().cpu().clone() for n,p in parameters.items()},
            fp32_master_state_dict={n:p.detach().cpu().clone() for n,p in masters.items()},optimizer=optimizer.state_dict())
        checkpoint=branch/'representation_adapter.pt';torch.save(adapter,checkpoint)
        write(branch/'training_history.json',history)
        outcomes[mode]=dict(status='complete',checkpoint=str(checkpoint),evaluation=evaluated,training_seconds=time.perf_counter()-start)
        report['outcomes']=outcomes;write(OUT/'report.json',report)
        del optimizer,masters,adapter
        model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    assert not policy.active_tactile_calls
    assert original_stat==(policy.source_path.stat().st_size,policy.source_path.stat().st_mtime_ns)
    report.update(status='complete',active_branch=None,all_training_stopped=True,
        original_checkpoint_unchanged=True,total_seconds=time.perf_counter()-began,completed_at=datetime.datetime.now().isoformat())
    write(OUT/'report.json',report)
    print('REPRESENTATION_COMPLETE',OUT,flush=True)
except Exception as error:
    report.update(status='failed',error=repr(error),traceback=traceback.format_exc())
    write(OUT/'report.json',report)
    traceback.print_exc()
    raise
