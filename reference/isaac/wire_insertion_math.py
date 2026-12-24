"""Geometry and scoring for a freely simulated wire, never pose attachments."""
import numpy as np
from scipy.spatial.transform import Rotation


def align_rotation(source, target):
    a=np.asarray(source)/np.linalg.norm(source);b=np.asarray(target)/np.linalg.norm(target)
    cross=np.cross(a,b);s=np.linalg.norm(cross);c=float(np.clip(a@b,-1,1))
    if s<1e-9:
        if c>0:return np.eye(3)
        axis=np.cross(a,[0.,0.,1.])
        if np.linalg.norm(axis)<1e-6:axis=np.cross(a,[0.,1.,0.])
        return Rotation.from_rotvec(np.pi*axis/np.linalg.norm(axis)).as_matrix()
    return Rotation.from_rotvec(np.arctan2(s,c)*cross/s).as_matrix()


def endpoint(centers, matrices, lengths, end):
    i=0 if end==0 else len(centers)-1;sign=-1 if end==0 else 1
    tangent=sign*matrices[i,:,0]
    return np.asarray(centers[i])+tangent*lengths[i]/2,tangent


def physical_lengths(params):
    # Match Capsule height=max(0.1mm, joint_spacing-diameter) in scene creation.
    return np.maximum(np.asarray(params['lengths']),params['diameter_m']+.0001)


def tip_metrics(point, tangent, params):
    axis=np.asarray(params['axis_into_fixture']);delta=np.asarray(point)-params['entry_m'];depth=float(delta@axis)
    return {'depth_m':depth,'radial_error_m':float(np.linalg.norm(delta-depth*axis)),
            'axis_error_deg':float(np.rad2deg(np.arccos(np.clip(np.asarray(tangent)@axis,-1,1))))}


def inside_centerline(centers, matrices, lengths, params, end=1):
    # Follow the connected leading prefix from the selected tip back to the
    # first mouth crossing. A distant loop outside the fixture is not in-bore.
    order=range(len(centers)-1,-1,-1) if end==1 else range(len(centers));sign=1 if end==1 else -1
    samples=np.concatenate([centers[i]+np.linspace(sign*lengths[i]/2,-sign*lengths[i]/2,7)[:,None]*matrices[i,:,0] for i in order])
    axis=np.asarray(params['axis_into_fixture']);delta=samples-params['entry_m'];depth=delta@axis
    if depth[0]<0.:
        return {'interior_samples':0,'max_interior_centerline_radial_m':None,'centerline_inside_clearance':False}
    outside=np.flatnonzero(depth<0.)
    if len(outside):
        i=int(outside[0]);fraction=depth[i-1]/(depth[i-1]-depth[i]);crossing=samples[i-1]+fraction*(samples[i]-samples[i-1])
        samples=np.vstack([samples[:i],crossing]);delta=samples-params['entry_m'];depth=delta@axis
    radial=np.linalg.norm(delta-depth[:,None]*axis,axis=1)
    margin=(params['bore_diameter_m']-params['diameter_m'])/2
    interior=(depth>=-1e-9)&(depth<=params.get('tube_length_m',.12))
    return {'interior_samples':int(interior.sum()),
            'max_interior_centerline_radial_m':float(radial[interior].max()) if interior.any() else None,
            'centerline_inside_clearance':bool(interior.any() and np.all(radial[interior]<=margin+.0001))}


def joint_gap(centers, matrices, lengths):
    right=centers[:-1]+matrices[:-1,:,0]*np.asarray(lengths[:-1])[:,None]/2
    left=centers[1:]-matrices[1:,:,0]*np.asarray(lengths[1:])[:,None]/2
    return float(np.linalg.norm(right-left,axis=1).max())


def capsule_surface_clearance(centers, matrices, params, end=1):
    """Check the actual round capsule ends, not an imaginary full-width tip.

    Surface angular/chord resolution is <10um for a 4-6mm diameter capsule.
    All contact penetration checks remain independent of this geometry check.
    """
    radius=params['diameter_m']/2;lengths=physical_lengths(params)
    order=list(range(len(centers)-1,-1,-1) if end==1 else range(len(centers)));sign=1 if end==1 else -1
    axis=np.asarray(params['axis_into_fixture']);entry=np.asarray(params['entry_m']);indices=[]
    for i in order:
        indices.append(i)
        back=centers[i]-sign*matrices[i,:,0]*lengths[i]/2
        if (back-entry)@axis<0.:break
    theta=np.arange(64)*2*np.pi/64;ring=np.column_stack([np.cos(theta),np.sin(theta)])
    maximum=-float('inf');count=0
    for i in indices:
        height=lengths[i]-params['diameter_m'];points=[]
        for x in np.linspace(-height/2,height/2,7):points.append(np.column_stack([np.full(64,x),radius*ring]))
        for side in [-1,1]:
            for phi in np.linspace(0,np.pi/2,13):
                points.append(np.column_stack([np.full(64,side*(height/2+radius*np.cos(phi))),radius*np.sin(phi)*ring]))
        points=np.concatenate(points)@matrices[i].T+centers[i];delta=points-entry;depth=delta@axis
        mask=(depth>=0.)&(depth<=params.get('tube_length_m',.12))
        if mask.any():
            radial=np.linalg.norm(delta[mask]-depth[mask,None]*axis,axis=1);maximum=max(maximum,float(radial.max()));count+=int(mask.sum())
    excess=maximum-params['bore_diameter_m']/2 if count else None
    return {'capsule_surface_inside_clearance':bool(count and excess<=.0001),'max_capsule_surface_radial_excess_m':excess,
            'interior_capsule_surface_samples':count,'capsule_surface_segment_indices':indices}


def solve_tip(kin, tip_goal, axis_goal, local_tip, local_direction, initial, offset, lo, hi):
    """Five task DOFs: tip position and tangent; wire-axis roll stays free."""
    from scipy.optimize import least_squares
    initial=np.clip(np.asarray(initial)[:6],lo[:6]+1e-6,hi[:6]-1e-6)
    def error(x):
        tcp,R=kin.tcp(np.r_[x,0,0],offset)
        return np.r_[(tcp+R@local_tip-tip_goal)*35.,(R@local_direction-axis_goal)*1.2,(x-initial)*.0002]
    solved=least_squares(error,initial,bounds=(lo[:6]+1e-7,hi[:6]-1e-7),max_nfev=350,xtol=1e-10,ftol=1e-10,gtol=1e-10)
    tcp,R=kin.tcp(np.r_[solved.x,0,0],offset)
    return solved.x,float(np.linalg.norm(tcp+R@local_tip-tip_goal)),float(np.rad2deg(np.arccos(np.clip((R@local_direction)@axis_goal,-1,1))))


def differential_tip_step(kin, actual, commanded, offset, local_tip, local_direction, delta, direction_goal, lo, hi, damping=.006, max_step=.015, axis_weight=.03):
    from scipy.optimize import lsq_linear
    epsilon=1e-5;actual=np.asarray(actual)[:6];commanded=np.asarray(commanded)[:6]
    def task(q):
        point,R=kin.tcp(np.r_[q,0.,0.],offset)
        return np.r_[point+R@local_tip,axis_weight*(R@local_direction)]
    base=task(actual);J=np.column_stack([(task(actual+np.eye(6)[j]*epsilon)-base)/epsilon for j in range(6)])
    _,R=kin.tcp(np.r_[actual,0.,0.],offset);error=np.r_[delta,axis_weight*(direction_goal-R@local_direction)]
    A=np.vstack([J,np.eye(6)*damping]);b=np.r_[error,np.zeros(6)]
    lower=np.maximum(-max_step,lo[:6]+1e-7-commanded);upper=np.minimum(max_step,hi[:6]-1e-7-commanded)
    if np.any(lower>=upper):raise ValueError('no differential joint margin remains')
    solved=lsq_linear(A,b,bounds=(lower,upper),tol=1e-10,max_iter=100)
    if not solved.success or not np.isfinite(solved.x).all():raise ValueError('bounded differential tip solve failed')
    return solved.x


def pick_candidates(kin, params, centers, matrices, cfg, lo, hi):
    if cfg['insertion'].get('near_end_geometry_gate',False):
        from near_end_geometry import candidates
        return candidates(kin,params,centers,matrices,cfg,lo,hi,pick_candidates)
    settings=cfg['insertion'];offset=np.asarray(cfg['robot']['grasp_scoring_tcp_offset_m']);N=len(centers)
    axis=np.asarray(params['axis_into_fixture']);entry=np.asarray(params['entry_m']);found=[];rejected=[]
    depth=params['required_depth_m'];lengths=np.asarray(params['lengths'])
    for end in settings.get('end_candidates',[0,1]):
        accumulated=np.cumsum(lengths if end==0 else lengths[::-1])
        desired=depth+settings['jaw_fixture_reserve_m']
        k=int(np.searchsorted(accumulated,desired));ks=sorted(set(max(3,k+extra) for extra in range(settings.get('extra_pick_index_search',5))))
        if settings.get('explicit_pick_distance_indices') is not None:
            ks=sorted({int(value) for value in settings['explicit_pick_distance_indices'] if 2<=int(value)<N-2})
        for k in ks:
            index=k if end==0 else N-1-k
            if not 2<=index<N-2:continue
            arc=float(lengths[index]/2+(sum(lengths[index+1:]) if end else sum(lengths[:index])))
            if arc>settings.get('maximum_grasp_arclength_m',float('inf'))+1e-12:continue
            point=np.asarray(centers[index-1:index+2]).mean(0)
            direction=centers[index+1]-centers[index-1];direction[2]=0.;direction/=np.linalg.norm(direction)
            tip,tangent=endpoint(centers,matrices,physical_lengths(params),end)
            if (params['shape_family'] in settings.get('prefilter_impossible_clearance_families',[])
                    and settings.get('orientation_mode')=='tip_axis_free_roll'):
                # Conservative upper bound for every accepted final tip pose:
                # <=2deg tangent error and <=1mm tip-position solve error.
                upper=float((tip-point)@tangent)+np.linalg.norm(tip-point)*2*np.sin(np.deg2rad(2.)/2)+.0011-depth
                if upper<settings['minimum_tcp_front_clearance_m']:
                    rejected.append({'end':end,'index':index,'geometric_clearance_upper_m':float(upper)});continue
            for tilt_deg,sign in [(tilt,sign) for tilt in settings.get('pick_tilt_candidates_deg',[settings.get('pick_tilt_deg',-20.)]) for sign in [1.,-1.]]:
                tilt=np.deg2rad(tilt_deg);down=np.array([0,0,-1.])*np.cos(tilt)+direction*np.sin(tilt)
                pinch=sign*np.cross(direction,[0,0,1.]);R=np.column_stack([down,pinch,np.cross(down,pinch)])
                qg,pe,re=kin.solve(point,R,np.r_[cfg['robot']['ik_initial_guess_isaac_rad'],0,0],offset,lo,hi)
                if pe>.0015 or re>.17:continue
                qa,ape,are=kin.solve(point+[0,0,settings['pick_lift_m']],R,np.r_[qg,0,0],offset,lo,hi)
                qm,mpe,mre=kin.solve(point+[0,0,cfg['collection']['opening_standoff_m']],R,np.r_[qg,0,0],offset,lo,hi)
                if max(ape,mpe)>.002 or max(are,mre)>.2:continue
                local_tip=R.T@(tip-point);base_R=align_rotation(tangent,axis)@R
                if settings.get('orientation_mode')=='tip_axis_free_roll':
                    local_direction=R.T@tangent
                    qh,hpe,ha=solve_tip(kin,entry-axis*settings['mouth_standoff_m'],axis,local_tip,local_direction,qa,offset,lo,hi)
                    qf,fpe,fa=solve_tip(kin,entry+axis*depth,axis,local_tip,local_direction,qh,offset,lo,hi)
                    final,final_R=kin.tcp(np.r_[qf,0,0],offset);reserve=-float((final-entry)@axis)
                    if max(hpe,fpe)<.001 and max(ha,fa)<2. and reserve>=settings['minimum_tcp_front_clearance_m']:
                        _,target_R=kin.tcp(np.r_[qh,0,0],offset)
                        score=float(np.linalg.norm(qh-qa))+max(0.,target_R[2,0]+.25)*5
                        found.append({'end':end,'index':index,'pick_tilt_deg':tilt_deg,'q_grasp':qg.tolist(),'q_above':qa.tolist(),'q_near':qm.tolist(),
                                      'R_pick':R.tolist(),'R_align':target_R.tolist(),'predicted_local_tip':local_tip.tolist(),
                                      'q_mouth':qh.tolist(),'q_insert':qf.tolist(),'roll_deg':None,'score':score,
                                      'predicted_tcp_front_clearance_m':reserve,'mouth_axis_error_deg':ha,'final_axis_error_deg':fa})
                    else:rejected.append({'end':end,'index':index,'mouth_ik_error_m':hpe,'final_ik_error_m':fpe,'final_axis_error_deg':fa,'predicted_tcp_front_clearance_m':reserve})
                    continue
                for roll in settings.get('alignment_roll_candidates_deg',[0,-30,30,-60,60,90,-90,180]):
                    target_R=Rotation.from_rotvec(axis*np.deg2rad(roll)).as_matrix()@base_R
                    # Predict both mouth approach and final insertion reachability.
                    position=entry-axis*settings['mouth_standoff_m']-target_R@local_tip
                    qh,hpe,hre=kin.solve(position,target_R,np.r_[qa,0,0],offset,lo,hi)
                    final=position+axis*(settings['mouth_standoff_m']+depth)
                    qf,fpe,fre=kin.solve(final,target_R,np.r_[qh,0,0],offset,lo,hi)
                    reserve=-float((final-entry)@axis)
                    if max(hpe,fpe)>.002 or max(hre,fre)>.2 or reserve<settings['minimum_tcp_front_clearance_m']:
                        rejected.append({'end':end,'index':index,'roll_deg':roll,'mouth_ik_error_m':hpe,'final_ik_error_m':fpe,'final_rotation_error_rad':fre,'predicted_tcp_front_clearance_m':reserve});continue
                    # Prefer above-table gripper bodies and limited joint travel.
                    score=float(np.linalg.norm(qh-qa))+.005*abs(roll)+max(0.,target_R[2,0]+.25)*8
                    found.append({'end':end,'index':index,'pick_tilt_deg':tilt_deg,'q_grasp':qg.tolist(),'q_above':qa.tolist(),'q_near':qm.tolist(),
                                  'R_pick':R.tolist(),'R_align':target_R.tolist(),'predicted_local_tip':local_tip.tolist(),
                                  'q_mouth':qh.tolist(),'q_insert':qf.tolist(),'roll_deg':roll,'score':score,
                                  'predicted_tcp_front_clearance_m':reserve})
            if found and any(v['end']==end for v in found):break
    if (not found and params['shape_family'] in settings.get('extended_pick_search_fallback_families',[])
            and settings.get('explicit_pick_distance_indices') is None):
        # The same clearance/IK requirements apply. Curved wires may require a
        # farther grasp point than their endpoint arc-length neighborhood.
        extended_settings={**settings,'explicit_pick_distance_indices':settings.get('extended_pick_distance_indices',[24,27,30,32])}
        extended_cfg={**cfg,'insertion':extended_settings}
        extended,extended_rejected=pick_candidates(kin,params,centers,matrices,extended_cfg,lo,hi)
        for plan in extended:plan['candidate_search_mode']='extended_after_default_failed'
        return extended,rejected+extended_rejected
    return sorted(found,key=lambda p:p['score']),rejected
