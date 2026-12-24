"""Freeze all eligible sources and a clean adapter; NEVER optimize or launch training."""
from pathlib import Path
import collections
import datetime
import hashlib
import json
import math
import sys
import time
import numpy as np

W=Path('./workspace/b601_isaac_workflow');P=W/'posttraining_preparation';DATA=P/'native7_20261030_v2'
sys.path[:0]=[str(W),'./workspace/T-Rex']
OUT=P/('native7_full_training_prepared_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
OUT.mkdir(exist_ok=False)
started=time.perf_counter()
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
report=dict(status='preparing_not_training',directory=str(OUT),training_started=False,
    optimizer_created=False,optimizer_steps=0,scheduled_task_registered=False)
write(OUT/'preparation_status.json',report)
write(P/'FULL_TRAINING_PREPARATION_ACTIVE.json',dict(report,plan=str(OUT/'training_plan.json')))
rows=[json.loads(l) for l in (DATA/'episodes.jsonl').read_text().splitlines()]
assert len(rows)==715 and collections.Counter(r['split'] for r in rows)=={'train':572,'validation':143}
seen_seed=set();seen_id=set();train=[];validation=[];coverage={};count=collections.Counter();source_hashes={}
all_eval=[]
for i,r in enumerate(rows):
    assert r['seed'] not in seen_seed and r['episode_id'] not in seen_id
    assert not 50000<=r['seed']<=50119 and abs(r['material_EI_multiplier']-.8)>1e-9
    seen_seed.add(r['seed']);seen_id.add(r['episode_id'])
    for key,field in [('trajectory','trajectory_sha256'),('frame_paths','frame_paths_sha256'),('audit_path','audit_sha256')]:
        assert sha(r[key])==r[field],(r['episode_id'],field)
    assert sha(Path(r['run'])/'config.json')==r['source_config_sha256']
    audit=json.loads(Path(r['audit_path']).read_text());result=json.loads((Path(r['audit_path']).parent/'result.json').read_text())
    assert all(audit.get(k) is True for k in ['passed','full_task_verified','synchronization_verified','images_verified'])
    assert result['success'] and result['training_eligible'] and not result.get('qualification_only',False)
    assert result['grasp_arclength_from_end_m']<=.1+1e-12
    with np.load(r['trajectory'],allow_pickle=False) as z:
        phases=z['phase'].copy();n=len(phases)
        assert n==r['frames'] and z['action'].shape==z['state'].shape==(n,7)
        assert np.isfinite(z['action']).all() and np.isfinite(z['state']).all()
    starts=np.r_[0,np.flatnonzero(phases[1:]!=phases[:-1])+1];ends=np.r_[starts[1:],n]
    meta=dict(episode_id=r['episode_id'],seed=r['seed'],split=r['split'],shape_family=r['shape_family'],
              material_EI_multiplier=r['material_EI_multiplier'],acceptance_policy_id=r['acceptance_policy_id'])
    count[(r['split'],r['material_EI_multiplier'],r['shape_family'])]+=1
    if r['split']=='train':
        frames=set(range(0,n,16))
        for a,b in zip(starts,ends):frames.update([int(a),(int(a)+int(b)-1)//2,int(b)-1])
        covered=np.zeros(n,bool);ep=[]
        for frame in sorted(frames):
            covered[frame:min(n,frame+16)]=True
            ep.append(dict(meta,frame=frame,phase_for_selection_only=str(phases[frame])))
        assert covered.all()
        train.append(ep);coverage[r['episode_id']]=dict(frames=n,anchors=len(ep),unique_labels_covered=int(covered.sum()))
    else:
        validation.append(r)
        for phase in ['insert','release']:
            selection=np.flatnonzero(phases==phase);assert len(selection)>0
            frame=int(selection[len(selection)//2]);all_eval.append(dict(meta,frame=frame,phase_for_selection_only=phase))
    if (i+1)%100==0:print('FULL_PREPARATION_SOURCE_AUDIT',i+1,len(rows),flush=True)

# Every training anchor is visited once. Episode round-robin provides early scene coverage
# while preserving the complete source label coverage of the epoch.
rng=np.random.default_rng(20261030)
for ep in train:rng.shuffle(ep)
positions=[0]*len(train);draws=[]
while any(p<len(ep) for p,ep in zip(positions,train)):
    for i in rng.permutation(len(train)):
        if positions[i]<len(train[i]):draws.append(train[i][positions[i]]);positions[i]+=1
assert len({(r['episode_id'],r['frame']) for r in draws})==len(draws)
assert len({r['episode_id'] for r in draws[:572]})==572
assert sum(v['frames'] for v in coverage.values())==771834
for name in ['episodes.jsonl','statistics_train_only.json','schema.json']:
    (OUT/name).write_bytes((DATA/name).read_bytes());source_hashes[name]=sha(DATA/name)
write(OUT/'training_anchors.json',draws);write(OUT/'validation_anchors.json',all_eval);write(OUT/'episode_label_coverage.json',coverage)
write(OUT/'material_shape_counts.json',[dict(split=k[0],material_EI_multiplier=k[1],shape_family=k[2],episodes=v) for k,v in sorted(count.items())])

# Template supplies ONLY names/shapes/contracts. No fitted parameter or optimizer survives.
import torch
from torch import nn
from qwen_vla.diffusion import ActionEmbedder
template_path=P/'native7_fullstage_20261030_161611/gripper_weight3/adapter.pt'
template=torch.load(template_path,map_location='cpu',weights_only=True)
keys=['format','source_checkpoint','source_checkpoint_size','source_checkpoint_mtime_ns','schema',
      'fresh_initialization_seed','trainable_names','declared_fresh_keys','removed_tactile_prefixes',
      'action_lora_config','lora_initialization_seed','state_adapter_config','state_input_mode',
      'state_normalization','state_normalization_mode','observation_schema','action_representation','executor_action_schema']
adapter={k:template[k] for k in keys}
residual=json.loads((P/'NATIVE7_ACTION_REPRESENTATION_STATISTICS.json').read_text())['current_joint_delta6_gripper_absolute']
# Older diagnostic sidecars inherited absolute mean/std/min/max after replacing quantiles.
# Only the actually used, correctly scoped quantiles belong in this new action contract.
adapter['normalization']={k:residual[k] for k in ['q01','q99','fit_scope','residual_arm_pairs','gripper_representation']}
adapter['normalization'].update(mask=[True]*7,representation=adapter['action_representation'])
adapter['initialization_recipe']=dict(source='official midtrain plus fresh target parameters',fitted_debug_weights_used=False,
    template_names_and_shapes_only=str(template_path),boundary_seed=42,lora_seed=20261030,state_seed=31415)
masters={n:torch.empty_like(v,dtype=torch.float32,device='cpu') for n,v in template['state_dict'].items()}
boundary=['x_embedder.mlp.fc1.weight','x_embedder.mlp.fc1.bias','final_layer.mlp.fc2.weight','final_layer.mlp.fc2.bias']
g=torch.Generator(device='cpu').manual_seed(42)
for n in boundary:
    nn.init.xavier_uniform_(masters[n],generator=g) if masters[n].ndim>=2 else nn.init.zeros_(masters[n])
g=torch.Generator(device='cpu').manual_seed(20261030)
for target in adapter['action_lora_config']['targets']:
    nn.init.normal_(masters[target+'.lora_A'],std=.02,generator=g);nn.init.zeros_(masters[target+'.lora_B'])
torch.manual_seed(31415);encoder=ActionEmbedder(7,2048)
for module in encoder.modules():
    if isinstance(module,nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:nn.init.zeros_(module.bias)
for n,v in encoder.state_dict().items():masters['state_embedder.'+n]=v.clone()
assert set(masters)==set(adapter['trainable_names'])
assert all(torch.isfinite(t).all() for t in masters.values())
assert all(torch.count_nonzero(v)==0 for n,v in masters.items() if n.endswith('.lora_B'))
adapter.update(optimizer_steps=0,state_dict={n:v.to(torch.bfloat16) for n,v in masters.items()},fp32_master_state_dict=masters)
assert 'optimizer' not in adapter
initial=OUT/'initial_adapter.pt';torch.save(adapter,initial)
assert sum(v.numel() for v in masters.values())==6733831
write(OUT/'normalization.json',dict(action=adapter['normalization'],state=adapter['state_normalization'],
    state_affine_clipped=True,action_affine_clipped=False,validation_used=False))
source=Path(adapter['source_checkpoint'])
assert (source.stat().st_size,source.stat().st_mtime_ns)==(adapter['source_checkpoint_size'],adapter['source_checkpoint_mtime_ns'])

steps=math.ceil(len(draws)/8)
plan=dict(status='prepared_not_started',created_at=datetime.datetime.now().isoformat(),directory=str(OUT),
    start_authorized_now=False,training_started=False,optimizer_steps=0,initial_adapter=str(initial),initial_adapter_sha256=sha(initial),
    source_checkpoint=adapter['source_checkpoint'],fitted_debug_weights_used=False,
    dataset_root=str(OUT),source_dataset_root=str(DATA),source_metadata_sha256=source_hashes,
    train_episodes=572,validation_episodes=143,train_frames=771834,validation_frames=192369,
    train_anchors=len(draws),validation_anchors=len(all_eval),unique_train_label_coverage=771834,
    first572_draws_include_all_train_episodes=True,
    first_stage_full_passes=1,total_optimizer_steps=steps,gradient_accumulation=8,
    boundary_state_lr=1e-4,lora_lr=3e-5,warmup_updates=200,min_lr_factor=.1,
    optimizer=dict(type='AdamW_FP32_masters',betas=[.9,.999],eps=1e-8,weight_decay=.01,gradient_clip_norm=1.),
    precision='BF16 model; FP32 trainable masters and optimizer',trainable_parameters=6733831,
    trainable_components=['7D action boundary','native7 measured-state encoder','rank8 final8 action-expert LoRA'],
    visual_and_other_backbone_frozen=True,action_dim=7,action_chunk=16,control_hz=30,
    current_measured_state=True,tactile=False,history=False,phase_and_material_are_policy_inputs=False,
    action_representation=adapter['action_representation'],loss_weights=[1,1,1,1,1,1,3],
    checkpoint_every_updates=256,evaluate_every_updates=1024,
    retain_checkpoints='latest2 plus every1024 update milestone and final; never delete original or external checkpoints',
    evaluation_scope='All143validation episodes, fixed insert/release midpoint anchors; report-only initial pass, no control tuning',
    source_types=['audited Isaac'],teleoperation_included=False,mujoco_training_data_included=False,
    output_budget_gib=5,minimum_free_disk_gib=30,starting_free_disk_gib=40,
    cpu_feature_cache_entries=128,gpu_feature_cache_entries=16,
    startup_ram_gib=20,startup_commit_gib=32,
    mujoCo_independent_of_offline_training=True,
    pause_causes=['nonfinite loss/gradients','source/contract mismatch','insufficient RAM/commit/disk','checkpoint write failure'],
    user_instruction='Prepare overall plan and prerequisites only; do not start',
    further_passes='Review first full-pass losses, phase-specific errors and checkpoint integrity before configuring continuation',
    source_test_seeds_untouched=[50000,50119])
write(OUT/'training_plan.json',plan)
write(OUT/'source_audit.json',dict(status='passed',episodes=715,audit_flags_verified=True,source_hashes_verified=True,
    unique_seeds=True,split_preserved=True,grasp_distance_policy_verified=True,EI080_excluded=True,
    test_seeds_excluded=True,original_sources_modified=False))
report.update(status='prepared_not_started',plan=str(OUT/'training_plan.json'),train_anchors=len(draws),
    total_optimizer_steps=steps,all_source_audits_passed=True,clean_adapter_prepared=True,
    fitted_debug_weights_used=False,seconds=time.perf_counter()-started)
write(OUT/'preparation_status.json',report);write(P/'FULL_TRAINING_PREPARATION_ACTIVE.json',report)
print('FULL_TRAINING_PREPARED_NOT_STARTED',json.dumps(report),flush=True)
