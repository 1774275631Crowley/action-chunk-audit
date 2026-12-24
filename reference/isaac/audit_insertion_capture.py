"""Independent saved-pose, image/action synchronization audit for one episode."""
from pathlib import Path
import json
import numpy as np
from task_acceptance_policy import final_retained_depth
from task_kinematics import rotation
from wire_insertion_math import endpoint,physical_lengths,tip_metrics,joint_gap,capsule_surface_clearance


def audit_episode(episode_folder, diagnostic_folder, config):
    import cv2
    folder=Path(episode_folder);diagnostic=Path(diagnostic_folder)
    result={'passed':False,'full_task_verified':False,'synchronization_verified':False,
            'images_verified':False,'scope':'saved actual PhysX poses and pre-action frames; not learned-policy evaluation'}
    try:
        entry=json.loads((folder/'result.json').read_text());r=json.loads((diagnostic/'result.json').read_text())
        p=json.loads((diagnostic/'parameters.json').read_text());data=np.load(folder/'trajectory.npz')
        physical=np.load(diagnostic/'trajectory.npz');trace=physical['trace'];phases=physical['phase']
        centers=physical['wire_centers'];quats=physical['wire_quaternions'];n=len(trace)
        assert r['success'] and entry['candidate_for_training'] and n>=30,'not a completed successful candidate'
        assert not (diagnostic.parent/'EXCLUDED_FROM_TRAINING.json').exists(),'run excluded'
        assert data['action'].shape==data['state'].shape==(n,7)
        assert data['command_isaac'].shape==data['state_isaac'].shape==(n,8)
        for name in ['action','state','command_isaac','state_isaac','timestamp']:
            assert np.isfinite(data[name]).all(),'nonfinite training data'
        assert np.allclose(data['timestamp'],np.arange(n)/30,rtol=0,atol=1e-10)
        assert np.allclose(data['timestamp'],trace[:,0],rtol=0,atol=1e-10)
        assert np.array_equal(data['phase'],phases)
        assert np.array_equal(data['physics_step'],r['physics_clock_start']+np.arange(n)*r['physics_substeps'])
        assert np.allclose(data['command_isaac'],trace[:,1:9],rtol=0,atol=1e-10),'action command misalignment'
        assert np.allclose(data['state_isaac'][1:],trace[:-1,9:17],rtol=0,atol=1e-8),'observation is not pre-action'
        scale=config['policy']['finger_m_per_raw_unit']
        assert np.allclose(data['action'][:,:6],-data['command_isaac'][:,:6],rtol=0,atol=1e-10)
        assert np.allclose(data['action'][:,6]*scale,data['command_isaac'][:,6:].mean(1),rtol=0,atol=1e-10)
        assert np.allclose(data['state'][:,:6],-data['state_isaac'][:,:6],rtol=0,atol=1e-10)
        assert np.allclose(data['state'][:,6]*scale,data['state_isaac'][:,6:].mean(1),rtol=0,atol=1e-8)
        velocity=np.abs(np.diff(data['command_isaac'],axis=0))*30
        assert velocity[:,:6].max()<=config['simulation']['joint_velocity_rad_s']+1e-7
        assert velocity[:,6:].max()<=config['simulation']['finger_velocity_m_s']+1e-7
        result['synchronization_verified']=True
        paths=json.loads((folder/'frame_paths.json').read_text());assert len(paths)==n
        dataset=folder.parent.parent
        for i,row in enumerate(paths):
            assert row['frame_index']==i and row['observation_order']=='before_action'
            assert row['physics_step']==int(data['physics_step'][i]) and abs(row['timestamp']-i/30)<1e-10
            for view in ['global','wrist']:
                path=(dataset/row[view]).resolve();assert path.is_relative_to(dataset.resolve())
                image=cv2.imread(str(path));assert image is not None and image.shape==(384,384,3),'missing or wrong-size frame'
        result['images_verified']=True
        needed={'closed_approach','open_near_wire','grasp','lift','align','insert','hold_inserted','release','retract_open','hold_released'}
        assert needed.issubset(set(phases.tolist())),'incomplete task phases'
        depth=[];radial=[];inside={};gaps=[]
        hold_indices=set(np.flatnonzero(np.isin(phases,['hold_inserted','hold_released'])).tolist())
        for i,(c,q) in enumerate(zip(centers,quats)):
            matrices=np.array([rotation(value) for value in q]);point,tangent=endpoint(c,matrices,physical_lengths(p),r['end'])
            m=tip_metrics(point,tangent,p);depth.append(m['depth_m']);radial.append(m['radial_error_m'])
            gaps.append(joint_gap(c,matrices,p['lengths']))
            if i in hold_indices:inside[i]=capsule_surface_clearance(c,matrices,p,r['end'])['capsule_surface_inside_clearance']
        depth=np.asarray(depth);radial=np.asarray(radial);gaps=np.asarray(gaps)
        assert np.max(abs(depth-trace[:,23]))<1e-8 and np.max(abs(radial-trace[:,24]))<1e-8
        assert np.max(abs(gaps-trace[:,26]))<1e-9
        assert gaps.max()<=config['insertion']['joint_gap_limit_m'],'excessive joint separation'
        assert max(r.get('max_penetration_m',{}).values(),default=0.)<=config['insertion']['contact_penetration_limit_m'],'excessive penetration'
        entered=any(depth[i-1]<0<=depth[i] and phases[i]=='insert' and radial[i]<=(p['bore_diameter_m']-p['diameter_m'])/2+.0001 for i in range(1,n))
        assert entered and r['grasp_verified'] and r['aligned_before_entry'],'grasp or entry invalid'
        contacts=json.loads((diagnostic/'contacts.json').read_text());ticks={'left':[],'right':[]}
        for contact in contacts:
            if contact['category']=='wire_robot':
                for side in ticks:
                    if any('gripper_'+side in actor for actor in contact['actors']):ticks[side].append(contact['physics_step'])
        ticks={side:np.array(sorted(set(values)),dtype=int) for side,values in ticks.items()};holds={}
        for name in ['hold_inserted','hold_released']:
            selected=np.flatnonzero(phases==name)[-30:];assert len(selected)==30
            required_depth=final_retained_depth(config,p) if name=='hold_released' else p['required_depth_m']
            assert np.all(depth[selected]>=required_depth) and all(inside[int(i)] for i in selected)
            if name=='hold_inserted':
                for i in selected:
                    now=r['physics_clock_start']+(int(i)+1)*r['physics_substeps']
                    for side,values in ticks.items():
                        j=np.searchsorted(values,now,side='left')-1
                        assert j>=0 and now-values[j]<=round(.25*r['physics_hz']),'bilateral hold missing'
                    assert np.linalg.norm(centers[i]-trace[i,17:20],axis=1).min()<.015
            else:
                assert np.all(trace[selected,15:17]>=config['collection']['open_finger_m']*.75),'jaws not physically open'
            holds[name]={'frames':30,'min_depth_m':float(depth[selected].min()),'required_depth_m':float(required_depth),'passed':True}
        a=np.flatnonzero(phases=='hold_inserted')[-1];b=np.flatnonzero(phases=='hold_released')[-1]
        retraction=float((trace[b,17:20]-trace[a,17:20])@np.array(p['axis_into_fixture']))
        assert retraction<=-.02,'actual open-gripper retraction insufficient'
        result.update(passed=True,full_task_verified=True,holds=holds,frames=n,
                      minimum_retained_depth_m=holds['hold_released']['min_depth_m'],
                      actual_tcp_retraction_along_hole_axis_m=retraction,max_joint_gap_m=float(gaps.max()))
    except Exception as ex:
        result['error']=str(ex) or repr(ex)
    (folder/'audit.json').write_text(json.dumps(result,indent=2))
    return result
