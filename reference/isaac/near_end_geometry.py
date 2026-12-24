"""Excluded near-end experiments: real-mesh front-plane separation gate.

This is conservative sampled geometry, not a continuous collision certificate.
Actual PhysX contact/penetration and saved-pose auditing remain authoritative.
"""
import copy,json
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(maxsize=1)
def hulls():
    path=Path(__file__).parent/'ROBOT_COLLIDER_SUPPORT_POINTS.json'
    return [{**m,'points':np.asarray(m['points'])} for m in json.loads(path.read_text())['meshes']]


def clearance(kin,q,entry,axis):
    poses=kin.forward(q);maximum=-float('inf')
    for mesh in hulls():
        t=poses[mesh['body']];points=mesh['points']@t[:3,:3].T+t[:3,3]
        maximum=max(maximum,float(np.max((points-entry)@axis)))
    return -maximum


def candidates(kin,params,centers,matrices,cfg,lo,hi,picker):
    from wire_insertion_math import endpoint,physical_lengths,solve_tip
    settings=copy.deepcopy(cfg['insertion'])
    settings['seating_extra_depth_m']=settings.get('seating_extra_depth_by_shape',{}).get(params['shape_family'],settings.get('seating_extra_depth_m',.004))
    cfg={**cfg,'insertion':settings}
    if not cfg['dataset_collection'].get('qualification_only'):
        proof=Path(settings.get('near_end_production_proofs',{}).get(params['shape_family'],''))
        assert proof.is_file(), 'Production requires independently audited qualification for this family'
        audit=json.loads(proof.read_text());entry=json.loads((proof.parent/'result.json').read_text())
        assert entry['qualification_only'] and entry['success'] and entry['shape_family']==params['shape_family'] and all(audit.get(k) is True for k in ['passed','full_task_verified','synchronization_verified','images_verified'])
        verified=json.loads((proof.parents[3]/'config.json').read_text())
        for section in ['simulation','robot','hole','cameras','randomization','board','collection']:
            assert cfg[section]==verified[section], 'Unqualified production settings: '+section
        for key,value in verified['cable'].items():
            if key!='material_status':assert cfg['cable'][key]==value, 'Unqualified cable setting: '+key
        ignored={'seeds','maximum_grasp_arclength_m','near_end_production_proofs'}
        def executed_settings(values):
            selected={k:v for k,v in values.items() if k not in ignored}
            # This optional branch is explicitly indexed by the active family.
            # A qualified S-only escape cannot alter the wavy controller.
            profiles=selected.pop('release_separation_by_shape',{})
            selected['active_release_separation']=profiles.get(params['shape_family'])
            release_times=selected.pop('release_seconds_by_shape',{})
            selected['active_release_seconds']=release_times.get(params['shape_family'],.8)
            seat_by_shape=selected.pop('seating_extra_depth_by_shape',{})
            selected['seating_extra_depth_m']=seat_by_shape.get(params['shape_family'],selected.get('seating_extra_depth_m',.004))
            return selected
        assert executed_settings(settings)==executed_settings(verified['insertion']), 'Unqualified controller settings'
        assert settings.get('maximum_grasp_arclength_m',1.)<=.1
    inner=copy.deepcopy(cfg);inner['insertion'].update(near_end_geometry_gate=False,
        minimum_tcp_front_clearance_m=-.02,prefilter_impossible_clearance_families=[],
        extended_pick_search_fallback_families=[])
    found=[];rejected=[];offset=np.asarray(cfg['robot']['grasp_scoring_tcp_offset_m'])
    axis=np.asarray(params['axis_into_fixture']);entry=np.asarray(params['entry_m'])
    seat_depth=params['required_depth_m']+settings.get('seating_extra_depth_m',.004)
    for distance_index in settings.get('near_end_distance_indices',[4,6,8]):
        inner['insertion']['explicit_pick_distance_indices']=[distance_index]
        plans,failures=picker(kin,params,centers,matrices,inner,lo,hi);rejected.extend(failures)
        for plan in plans:
            k=plan['index'];lengths=np.asarray(params['lengths'])
            arc=float(lengths[k]/2+(sum(lengths[k+1:]) if plan['end'] else sum(lengths[:k])))
            if arc>settings.get('near_end_max_arclength_m',.06):continue
            _,tangent=endpoint(centers,matrices,physical_lengths(params),plan['end'])
            direction=np.asarray(plan['R_pick']).T@tangent
            seat,pe,ae=solve_tip(kin,entry+axis*seat_depth,axis,np.asarray(plan['predicted_local_tip']),
                direction,np.asarray(plan['q_insert']),offset,lo,hi)
            position,orientation=kin.tcp(np.r_[seat,0.,0.],offset)
            back,bpe,bre=kin.solve(position-axis*.03,orientation,np.r_[seat,0.,0.],offset,lo,hi)
            if pe>.001 or ae>2 or bpe>.002 or bre>.15:continue
            opened=cfg['collection']['open_finger_m'];samples=[]
            for alpha in np.linspace(0,1,21):
                samples.append(np.r_[(1-alpha)*np.asarray(plan['q_mouth'])+alpha*seat,0.,0.])
                samples.append(np.r_[seat,alpha*opened,alpha*opened])
                samples.append(np.r_[(1-alpha)*seat+alpha*back,opened,opened])
            margin=min(clearance(kin,q,entry,axis) for q in samples)
            if margin<settings.get('near_end_mesh_margin_m',.002):
                rejected.append({'end':plan['end'],'index':k,'mesh_front_clearance_m':margin,
                                 'reason':'actual collider support points fail front-plane margin'})
                continue
            plan.update(candidate_search_mode='near_end_real_mesh_qualification',
                predicted_mesh_front_clearance_m=margin,arclength_from_end_m=arc,
                preferred_seat_depth_m=seat_depth,q_preferred_seat=seat.tolist())
            found.append(plan)
        if found:break
    return sorted(found,key=lambda p:(p['arclength_from_end_m'],p['score'])),rejected
