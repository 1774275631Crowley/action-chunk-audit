"""One-shot quarantine export of two completed live-teacher suffixes. No model/GPU."""
from pathlib import Path
import collections,datetime,hashlib,json,shutil,sys
import numpy as np
import torch
W=Path('./workspace/b601_isaac_workflow');P=W/'posttraining_preparation';D=Path(__file__).resolve().parent
OLD=P/'A_teacher_recovery_quarantine_20261104';ROOT=P/'history_multi_epoch_20261031'
CP='ccd1566c5a1c2116bd947ddfaf579b8c24a32502bc093caae5c8653f5a71627e'
CASES=[('p015',15,304,'635b053faee0437b24de7c59eda89ab731b3230194cf576018d25eb62c8ad832'),
       ('p599',599,963,'6bac280a18bc6283d563e116ceaa599e35dcf0645cfb05760895278580dc1a71')]
sys.path[:0]=[str(D),str(W),str(P/'task_start_sanity_20261102')]
from quarantine_teacher_reader import QuarantineTeacherIndex
from native7_action_codec import encode
from prepare_isaac_native7 import SCHEMA
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
def lines(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def native(q):return np.stack([np.r_[-r[:6],np.mean(r[6:])/.007] for r in np.asarray(q)])

def export_case(tag,prefix,total,plan_sha):
    T=P/f'A_teacher_candidate22137_{tag}_20261105';R=Path(f'./workspace/b601_sim_dataset_stage2/runs/A_teacher_candidate22137_{tag}_20261105')
    Q=D/tag;assert not Q.exists(),'Preserve incomplete export for diagnosis';Q.mkdir()
    result=read(T/'TEACHER_TAKEOVER_RESULT.json');prefixproof=read(T/'PREFIX_STATE_REPLAY_AUDIT.json')
    assert sha(T/'TAKEOVER_PLAN.json')==plan_sha
    assert result['actual_same_segment_grasp_lift1s'] is True and result['training_eligible'] is False
    assert result['source_prefix_checkpoint_sha256']==CP and result['prefix_frames']==prefix
    assert result['both_nonzero_same_segment_held_lift']['longest_ticks']>=480
    assert prefixproof['actual_prefix_matches_recorded_source_exact'] and prefixproof['teacher_snapshot_all_fields_exact']
    rows=lines(R/'control_trace.jsonl');ta=lines(R/'teacher_control_audit.jsonl');diag=read(R/'diagnostic_result.json');audit=read(R/'independent_diagnostic_audit.json')
    assert len(rows)==total and len(ta)==total-prefix
    assert diag['failure'] is None and audit['images_verified'] and audit['synchronization_verified']
    owners=np.array([r['command_owner'] for r in rows]);labels=np.array([r['teacher_metadata']['teacher_label_valid'] for r in rows],dtype=bool)
    assert np.array_equal(labels,np.arange(total)>=prefix)
    assert (owners[:prefix]=='replayed_recorded_policy_prefix').all() and (owners[prefix:]=='teacher').all()
    assert all(r['frame']==i and r['physics_step']==i*16 and r['image_order']=='before_action' and abs(r['timestamp']-i/30)<1e-12 for i,r in enumerate(rows))
    action=np.array([r['applied_command'] for r in rows],dtype=np.float64);state=np.array([r['state'] for r in rows],dtype=np.float64)
    cmd=np.array([r['command_isaac'] for r in rows],dtype=np.float64);request=np.array([r['requested_action_raw'] for r in rows],dtype=np.float64)
    desired=np.array([r['desired_command_isaac'] for r in rows],dtype=np.float64)
    assert np.isfinite(action).all() and np.isfinite(state).all()
    assert np.array_equal(action,request) and np.array_equal(cmd,desired) and np.array_equal(cmd[:,6],cmd[:,7]) and np.array_equal(action,native(cmd))
    with np.load(R/'physics_trace.npz',allow_pickle=False) as z:
        assert np.array_equal(z['tick'],np.arange(1,total*16+1));qpre=z['q'][np.arange(16,total*16,16)-1].copy()
    assert np.array_equal(state[1:],native(qpre))
    with np.load(T/'reference/source_state.npz',allow_pickle=False) as z:assert np.array_equal(state[0],z['state'])
    terminal='same_tick_same_segment_bilateral_and_segment_lift3cm_nearTCP2cm_for1s'
    for i,t in enumerate(ta):
        assert t['frame']==i+prefix and t['teacher_label_valid']
        assert t['abstain_reason'] is None or (i==len(ta)-1 and t['stage']=='observed_same_segment_grasp_lift' and t['abstain_reason']==terminal)
        assert np.array_equal(t['actual_q'],qpre[prefix-1+i]) and np.array_equal(t['teacher_endpoint'],cmd[prefix+i])
    norm=read(OLD/'FROZEN_A_NORMALIZATION.json')
    assert norm['state_normalization']==read(ROOT/'statistics_train_only.json')['state']
    assert norm['history_contract']['mode']=='measured_state_only' and norm['action_representation']=='current_joint_delta6_gripper_absolute'
    for name in ['statistics_train_only.json','FROZEN_A_NORMALIZATION.json']:shutil.copyfile(OLD/name,Q/name)
    np.savez_compressed(Q/'candidate_trajectory_context.npz',action=action,state=state,command_isaac=cmd,
        recorded_state_isaac=qpre,recorded_state_frame_indices=np.arange(1,total),timestamp=np.arange(total,dtype=np.float64)/30,
        physics_step=np.arange(total)*16,teacher_label_valid=labels,command_owner=owners)
    framepaths=[];images=[]
    for i,r in enumerate(rows):
        f=dict(frame_index=i,timestamp=r['timestamp'],physics_step=r['physics_step'],observation_order='before_action',teacher_label_valid=bool(labels[i]),command_owner=str(owners[i]),phase_for_audit_only=r['teacher_metadata'].get('stage','model_prefix_context_only'))
        for view in ('global','wrist'):
            rel=f'observations/{view}/{i:06d}.jpg';p=R/rel;assert p.is_file();f[view]=rel
            images.append(dict(frame=i,view=view,path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
        framepaths.append(f)
    write(Q/'frame_paths.json',framepaths)
    write(Q/'IMAGE_REFERENCE_MANIFEST.json',dict(images=images,copied_images=0,new_image_decoding=False,
        existing_full_decode_audit=str(R/'independent_diagnostic_audit.json'),existing_full_decode_audit_sha256=sha(R/'independent_diagnostic_audit.json'),source_before_action_capture=True))
    eid=f'TRAIN30005_6mm_A22137_prefix{prefix}_live_teacher_recovery_20261105'
    ep=dict(episode_id=eid,split='train',source='quarantined_live_geometry_teacher_after_policy_prefix',source_seed=30005,frames=total,
        dataset_root=str(R),trajectory=str(Q/'candidate_trajectory_context.npz'),frame_paths=str(Q/'frame_paths.json'),
        trajectory_sha256=sha(Q/'candidate_trajectory_context.npz'),frame_paths_sha256=sha(Q/'frame_paths.json'),
        control_hz=30,action_chunk=16,finger_m_per_raw_unit=.007,wire_diameter_m=.006,training_eligible=False,
        label_frames=total-prefix,context_only_frames=prefix,original_episode_unmodified=True,privileged_teacher=True,privileged_geometry_policy_input=False,schema=SCHEMA)
    with (Q/'episodes.jsonl').open('x',encoding='utf-8') as f:f.write(json.dumps(ep,ensure_ascii=False)+'\n')
    anchors=list(range(prefix,total));past0=(prefix-np.array([15,8,1])).tolist()
    write(Q/'teacher_anchor_manifest.json',dict(status='quarantined_not_training_admitted',episode_id=eid,full_context_frames=total,
        allowed_frame_indices=anchors,anchors=anchors,context_only_frame_indices=list(range(prefix)),consecutive_teacher_ownership=[prefix,total-1],
        future_horizon=16,valid_label_elements=sum(min(16,total-i) for i in anchors),unique_teacher_actions=total-prefix,
        tail='repeat final stored action but mask excludes padding',history_lags=[15,8,1],history_command_block='21:42zero',
        history_at_first_teacher_anchor=past0,history_context_may_include_prefix_states=True,prefix_is_never_supervised=True,training_eligible=False))
    source_files=[R/n for n in ['control_trace.jsonl','teacher_control_audit.jsonl','physics_trace.npz','diagnostic_result.json','independent_diagnostic_audit.json','TEACHER_HANDOFF.json']]+[T/n for n in ['reference/source_state.npz','INITIAL_ACTUAL_INPUT_REVIEW.json','TEACHER_TAKEOVER_RESULT.json','PREFIX_STATE_REPLAY_AUDIT.json','TAKEOVER_PLAN.json','learned_isaac_rollout.py','takeover_teacher.py']]+[ROOT/'statistics_train_only.json',OLD/'FROZEN_A_NORMALIZATION.json',W/'prepare_isaac_native7.py',W/'native7_state_dataset.py',W/'native7_action_codec.py',P/'task_start_sanity_20261102/sanity8_data_contract.py']
    contract=dict(status='candidate_source_alignment_verified_no_training_admission',training_eligible=False,candidate_episode=ep,
        source_files={str(p):sha(p) for p in source_files},model_prefix_checkpoint_sha256=CP,
        pre_action_alignment='frame f>=1 state equals physics q tick16f, frame0 actual native feedback equals source-state/image check; image f saved before same action',
        units=dict(arm='native radians=-Isaac radians',gripper='mean slider metres/.007',command_mapping='each slider target=raw*.007m',net_inner_gap_calibrated=False),
        requested_applied_max_abs=0.0,pre_action_state_max_abs=0.0,teacher_audit_q_and_endpoint_exact=True,
        teacher_labels=dict(valid=total-prefix,invalid_prefix=prefix,reason='Live state/wire IK and continuous servo, requested=applied, no abstention, independently verified fixed same segment bilateral nonzero held lift>=1s',
            terminal_reason_field='Last success frame shares abstain_reason storage; explicitly qualified by actual stage and independent success, preserved original field.',
            limitation='TRAIN30005-derived6mm recovery; no insertion/release labels; not independent unseen task or real-hardware success'),
        normalization='Frozen original572 state/current-delta stats reused; no refit/clipping',raw_sources_modified=False,
        source_video=str(R/'dual_rgb.mp4'),source_video_copied=False,future_training_requires='Root scoped admission bound to exact source/allowlist/union/manifest and finite plan; export grants none')
    write(Q/'QUARANTINE_SOURCE_CONTRACT.json',contract)
    reader=QuarantineTeacherIndex(Q);lo,hi=[np.asarray(norm['state_normalization'][k]) for k in ('q01','q99')];alo,ahi=[np.asarray(norm['normalization'][k]) for k in ('q01','q99')]
    stages=collections.Counter()
    for ordinal,frame in enumerate(anchors):
        s=reader[ordinal];idx=np.arange(frame,frame+16);valid=idx<total;pad=np.minimum(idx,total-1)
        assert s['metadata']['frame_index']==frame and s['metadata']['episode_id']==eid
        assert np.array_equal(s['current_state_raw'],state[frame]) and np.array_equal(s['action_targets']['raw'],action[pad].astype(np.float32)) and np.array_equal(s['action_targets']['valid_mask'],valid)
        current=2*(state[frame]-lo)/(hi-lo+1e-8)-1;past=frame-np.array([15,8,1]);pn=2*(state[past]-lo)/(hi-lo+1e-8)-1
        hist=np.r_[(pn-current).reshape(-1),np.zeros(21),np.ones(3)].astype(np.float32)
        clean=2*(encode(action[pad].astype(np.float32),state[frame],norm['action_representation'])-alo)/(ahi-alo+1e-8)-1
        for got,want in [(s['model_inputs']['state_normalized'],current.astype(np.float32)),(s['model_inputs']['history_normalized'],hist),(s['action_targets']['normalized'],clean)]:
            assert np.array_equal(got,want) and torch.equal(torch.as_tensor(got,dtype=torch.bfloat16),torch.as_tensor(want,dtype=torch.bfloat16))
        for view in ('global','wrist'):assert Path(s['model_inputs']['images'][view])==R/framepaths[frame][view]
        assert set(s['model_inputs'])=={'images','instruction','state_normalized','history_normalized'}
        stages[rows[frame]['teacher_metadata']['stage']]+=1
    for forbidden in [0,prefix-1,total]:
        try:reader.get_frame(forbidden)
        except ValueError:pass
        else:raise AssertionError('context/outside anchor allowed')
    assert reader[0]['audit_only']['history_frame_indices']==past0 and reader[len(reader)-1]['action_targets']['valid_mask'].sum()==1
    reader.valid_label[prefix+1]=False
    try:reader.get_frame(prefix)
    except ValueError:pass
    else:raise AssertionError('ownership gap accepted')
    assert not torch.cuda.is_initialized()
    cpu=dict(status='passed_all_teacher_anchors_CPU_reader_and_production_expression_exact',anchors=len(anchors),source_context_frames=total,
        context_only_prefix_labels=0,pre_action_q_verified_against_physics=True,requested_applied_exact=True,
        raw_current_state_future_chunk_validmask_history_state_clean_target_BF16_exact=True,measured_state_only_command_block_zero=True,
        first_teacher_past_frames=past0,last_valid_count=1,total_valid_future_action_pairs=sum(min(16,total-i) for i in anchors),stage_counts=dict(stages),
        model_constructed=False,CUDA_initialized=False,optimizer_updates=0,training_eligible=False,source_and_reader_contract_sha256=sha(Q/'QUARANTINE_SOURCE_CONTRACT.json'))
    write(Q/'CPU_QUARANTINE_READER_RESULT.json',cpu)
    write(Q/'EXPORT_COMPLETE.json',dict(status='completed_quarantine_export_CPU_only',at=datetime.datetime.now().isoformat(),files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in Q.iterdir() if p.is_file()},teacher_anchors=len(anchors),training_eligible=False,original_sources_modified=False))
    return dict(root=str(Q),episode_id=eid,allowed_frame_indices=anchors,anchor_manifest=str(Q/'teacher_anchor_manifest.json'),
        quarantine_contract=str(Q/'QUARANTINE_SOURCE_CONTRACT.json'),cpu_reader_proof=str(Q/'CPU_QUARANTINE_READER_RESULT.json'),
        previously_seen_by_parent=False,stage_counts=dict(stages),context_frames=total,context_only_frames=prefix,source_video=str(R/'dual_rgb.mp4'))

def main():
    assert not (D/'THREE_TEACHER_POOL.json').exists(),'Completed pool immutable'
    assert sha(OLD/'QUARANTINE_SOURCE_CONTRACT.json')=='7656da40e67a06a19ae8970e47bffd2aafcf2833f49a5ec1947a9dec1d590053'
    oldep=lines(OLD/'episodes.jsonl')[0];oldanchor=read(OLD/'teacher_anchor_manifest.json');oldcpu=read(OLD/'CPU_QUARANTINE_READER_RESULT.json')
    sources=[dict(root=str(OLD),episode_id=oldep['episode_id'],allowed_frame_indices=oldanchor['allowed_frame_indices'],anchor_manifest=str(OLD/'teacher_anchor_manifest.json'),quarantine_contract=str(OLD/'QUARANTINE_SOURCE_CONTRACT.json'),cpu_reader_proof=str(OLD/'CPU_QUARANTINE_READER_RESULT.json'),previously_seen_by_parent=True,stage_counts=oldcpu['stage_counts'],context_frames=304,context_only_frames=15,source_video=read(OLD/'QUARANTINE_SOURCE_CONTRACT.json')['source_video'])]
    for c in CASES:sources.append(export_case(*c))
    for s in sources:
        s['anchor_manifest_sha256']=sha(s['anchor_manifest']);s['quarantine_contract_sha256']=sha(s['quarantine_contract']);s['cpu_reader_proof_sha256']=sha(s['cpu_reader_proof'])
    write(D/'THREE_TEACHER_POOL.json',dict(status='three_source_quarantine_pool_CPU_verified_PENDING_scoped_admission',teacher_sources=sources,
        unique_teacher_anchors=942,new_teacher_anchors=653,already_parent_seen_teacher_anchors=289,total_context_frames=1571,context_only_frames=629,
        total_valid_future_action_pairs=14712,source_episode_independence='Three correlated recovery rollouts of sameTRAIN30005-derived6mm geometry; not942 independent trials',
        insertion_release_labels=0,training_eligible=False,statistics_refit=False,original_raw_modified=False,images_copied=0,CUDA_initialized=False))
    print(json.dumps(dict(status='exported_two_new_teacher_suffixes',new_anchors=653,total_pool=942,training_eligible=False)))
if __name__=='__main__':main()
