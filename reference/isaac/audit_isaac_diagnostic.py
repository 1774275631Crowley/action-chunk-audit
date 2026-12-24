"""Independent CPU scoring from saved 480Hz physical trace and 30Hz images."""
from pathlib import Path
import argparse, json, sys
import numpy as np
from scipy.spatial.transform import Rotation
W=Path('./workspace/b601_isaac_workflow');sys.path.insert(0,str(W))
from wire_insertion_math import endpoint, physical_lengths, tip_metrics, capsule_surface_clearance, joint_gap

def longest_true(values):
    best=now=0
    for v in values:
        now=now+1 if v else 0;best=max(now,best)
    return best

def evaluate_physics(z,params,result):
    n=len(z['tick']);assert n>0 and np.array_equal(z['tick'],np.arange(1,n+1))
    for k in ['q','v','wire_position','wire_quaternion','tcp','penetration_m','joint_gap_m']:
        assert len(z[k])==n and np.isfinite(z[k]).all(),k
    maxima=dict(arm_velocity_rad_s=float(np.max(np.abs(z['v'][:,:6]))),
        finger_velocity_m_s=float(np.max(np.abs(z['v'][:,6:]))),
        contact_penetration_m=float(z['penetration_m'].max()),wire_joint_gap_m=float(z['joint_gap_m'].max()))
    quality=maxima['arm_velocity_rad_s']<=2.000001 and maxima['finger_velocity_m_s']<=.040001 and maxima['contact_penetration_m']<=.0005 and maxima['wire_joint_gap_m']<=.00025
    lengths=np.asarray(params['lengths']);phy=physical_lengths(params);initial=z['initial_wire_positions']
    grasp_count=insert_count=retained_count=0;grasp=False;inserted=False;released=False;success=False
    best_lift=0.;best_depth=-99.;best_retained_depth=-99.;end=None;release_tcp=None;front_seen=[False,False]
    max_gap_checked=0.;grasp_index=None;stage='approach_or_grasp';final_required=.01 if params['shape_family']=='arc' else .015
    events=[];best_grasp=best_insert=best_retained=0
    for i in range(n):
        q=z['q'][i];centers=z['wire_position'][i];quats=z['wire_quaternion'][i]
        matrices=Rotation.from_quat(quats[:,[1,2,3,0]]).as_matrix();tcp=z['tcp'][i]
        gap=joint_gap(centers,matrices,lengths);max_gap_checked=max(max_gap_checked,gap)
        if gap>.00025:quality=False
        nearest=int(np.argmin(np.linalg.norm(centers-tcp,axis=1)))
        near=float(np.linalg.norm(centers[nearest]-tcp))<.02
        arc0=float(lengths[:nearest].sum()+lengths[nearest]/2);arc1=float(lengths[nearest+1:].sum()+lengths[nearest]/2)
        near_end=min(arc0,arc1)<=.1+1e-12
        region=slice(max(0,nearest-1),min(len(centers),nearest+2))
        lift=float(np.median(centers[region,2]-initial[region,2]));best_lift=max(best_lift,lift)
        grasp_now=bool(z['bilateral'][i] and near and near_end and lift>=.03)
        grasp_count=grasp_count+1 if grasp_now else 0;best_grasp=max(best_grasp,grasp_count)
        if not grasp and grasp_count>=480:
            grasp=True;grasp_index=nearest;end=0 if arc0<=arc1 else 1;stage='transport_or_alignment'
            events.append(dict(event='physical_grasp_and_lift_1s',tick=i+1,index=nearest,end=end))
        metrics=[]
        for side in [0,1]:
            tip,tangent=endpoint(centers,matrices,phy,side);metric=tip_metrics(tip,tangent,params)
            front_seen[side]|=metric['depth_m']<0.;metrics.append(metric)
        if not grasp:continue
        metric=metrics[end];best_depth=max(best_depth,metric['depth_m'])
        inside=False
        if metric['depth_m']>=min(.015,final_required):
            inside=capsule_surface_clearance(centers,matrices,params,end)['capsule_surface_inside_clearance']
        inserted_now=bool(front_seen[end] and metric['depth_m']>=.015 and metric['axis_error_deg']<=2.
            and inside and z['bilateral'][i] and near)
        insert_count=insert_count+1 if inserted_now else 0;best_insert=max(best_insert,insert_count)
        if not inserted and insert_count>=480:
            inserted=True;stage='release_and_retract';events.append(dict(event='held_inserted_15mm_1s',tick=i+1,end=end))
        if not inserted:continue
        if not released and min(q[6:])>=.012:
            released=True;release_tcp=tcp.copy();events.append(dict(event='jaws_physically_open',tick=i+1))
        if not released:continue
        withdrawal=float((release_tcp-tcp)@np.asarray(params['axis_into_fixture']))
        retained_now=bool(min(q[6:])>=.012 and withdrawal>=.03 and metric['depth_m']>=final_required and inside)
        retained_count=retained_count+1 if retained_now else 0;best_retained=max(best_retained,retained_count)
        if retained_now:best_retained_depth=max(best_retained_depth,metric['depth_m'])
        if retained_count>=480:
            success=True;stage='full_task_complete';events.append(dict(event='released_retracted_retained_1s',tick=i+1));break
    full=bool(success and result['status']=='bounded_rollout_complete')  # Task events, no velocity/penetration admission gate.
    return dict(full_task_verified=full,historical_reference_limits_within=quality,physical_limits_used_as_gate=False,maxima=maxima,
        independently_recomputed_max_joint_gap_m=max_gap_checked,final_required_depth_m=final_required,
        grasp_and_lift_verified=grasp,insertion_held_verified=inserted,jaws_open_after_insertion=released,
        longest_grasp_hold_s=best_grasp/480,longest_insert_hold_s=best_insert/480,longest_retained_hold_s=best_retained/480,
        max_lift_m=best_lift,max_tip_depth_after_grasp_m=best_depth,max_released_retained_depth_m=best_retained_depth,
        last_completed_stage=stage,events=events,success_criteria='physical grasp/lift1s, front insertion15mm1s, open jaws/retract30mm, retained arc10mm/others15mm1s, capsule surface containment, original quality limits')

def audit(run):
    import cv2
    result=json.loads((run/'diagnostic_result.json').read_text());params=json.loads((run/'parameters.json').read_text())
    rows=[json.loads(x) for x in (run/'control_trace.jsonl').read_text().splitlines()]
    with np.load(run/'physics_trace.npz',allow_pickle=False) as data:z={k:data[k] for k in data.files}
    physics=evaluate_physics(z,params,result)
    assert all(r['frame']==i and r['physics_step']==16*i and abs(r['timestamp']-i/30)<1e-9 for i,r in enumerate(rows))
    assert all(r['image_order']=='before_action' and np.isfinite(np.r_[r['state'],r['applied_command'],r['command_isaac']]).all() for r in rows)
    for i in range(result['frames']):
        for view in ['global','wrist']:
            im=cv2.imread(str(run/'observations'/view/f'{i:06d}.jpg'))
            assert im is not None and im.shape==(384,384,3)
    assert len(rows)==result['frames']
    sync=len(z['tick'])<=16*len(rows) and len(z['tick'])>16*(len(rows)-1)
    assert sync,'Physical trace does not match captured commands'
    value=dict(status='independent_audit_complete',passed=physics['full_task_verified'] and sync,
        **physics,synchronization_verified=sync,images_verified=True,decoded_images=2*len(rows),
        diagnostic_valid=result['status'] in ['bounded_rollout_complete','physical_quality_gate'],
        failure=result.get('failure'),trial_index=result['trial_index'],seed=result['seed'],
        checkpoint_sha256=result['checkpoint_sha256'],training_eligible=False,source_split='train',
        rate_scope='Free simulation task observation; dynamics maxima reported independently; not unseen or real-hardware success rate',passed_scope='task_events_only_no_physical_gate')
    path=run/'independent_diagnostic_audit.json';path.write_text(json.dumps(value,indent=2),encoding='utf-8')
    print(json.dumps(value));return value
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run');args=parser.parse_args();audit(Path(args.run))
