"""Physics-validated scripted grasp prefixes; no cable attachment or teleport grasp.

Privileged cable geometry is used by the demonstrator, never as a learned
policy input. Frames are observations BEFORE their corresponding action.
"""
from pathlib import Path
import json,math,time
import numpy as np

def collect(e):
 import cv2
 from omni.physx import get_physx_simulation_interface
 from omni.physx.bindings._physx import ContactEventType
 from pxr import PhysicsSchemaTools
 cfg=e['cfg'];run=e['run'];report=e['report'];save=e['save'];art=e['art'];kin=e['kin']
 lo=e['lo'];hi=e['hi'];N=e['N'];tcp_offset=e['tcp_offset'];board_z=e['board_z']
 settings=cfg['collection'];fps=cfg['simulation']['control_hz'];assert fps==30
 root=run/'dataset';root.mkdir();(root/'frames').mkdir();(root/'episodes').mkdir()
 report.update(task_scope='grasp_prefix_only',full_task_success=None,learned_policy_inputs=['global','wrist'],
               demonstration_controller='privileged geometry IK and contact scoring; not learned policy',episodes=[])
 save()
 contact_stats={};contact_records=[];collecting=False
 def record_contacts(headers,data):
  if not collecting:return
  for h in headers:
   if h.type==ContactEventType.CONTACT_LOST or not h.num_contact_data:continue
   pair=[str(PhysicsSchemaTools.intToSdfPath(h.actor0)),str(PhysicsSchemaTools.intToSdfPath(h.actor1))]
   if not any('gripper_left' in p or 'gripper_right' in p for p in pair):continue
   category='wire' if any('/Cable/seg_' in p for p in pair) else ('board' if any('/WhiteBoard' in p or '/Table' in p for p in pair) else 'other')
   contact_stats[category]=contact_stats.get(category,0)+1
   if e['clock']%e['substeps']==0 and len(contact_records)<5000:
    for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
     d=data[j]
     contact_records.append({'physics_step':e['clock'],'category':category,'actors':pair,
      'position':np.asarray(d.position).tolist(),'normal':np.asarray(d.normal).tolist(),
      'impulse':np.asarray(d.impulse).tolist(),'separation':float(d.separation)})
 contact_subscription=get_physx_simulation_interface().subscribe_contact_report_events(record_contacts)
 def raw(q):return np.r_[-q[:6],(q[6]+q[7])/2/cfg['policy']['finger_m_per_raw_unit']]
 def solve_candidates(params,initial,seed):
  rng=np.random.default_rng(seed+880001);indices=rng.permutation(settings.get('grasp_candidate_indices',np.arange(3,N-3,3)));found=[]
  if settings.get('prefer_raised_segments',False) and 'grasp_candidate_indices' not in settings:
   indices=sorted(range(3,N-3),key=lambda j:float(initial[j-1:j+2,2].mean()),reverse=True)
  for index in indices:
   point=initial[index-1:index+2].mean(0)+[0,0,settings.get('grasp_z_adjust_m',0.)];direction=initial[index+1]-initial[index-1]
   if settings.get('match_original_tangent',False):direction=np.array(params['nodes'][index+1])-params['nodes'][index]
   direction[2]=0
   if np.linalg.norm(direction)<1e-6:continue
   direction/=np.linalg.norm(direction)
   for sign in [1,-1]:
    pinch=sign*np.cross(direction,[0,0,1]);angle=np.deg2rad(settings.get('approach_tilt_deg',0.));down=np.array([0,0,-1.])*np.cos(angle)+direction*np.sin(angle);R=np.column_stack([down,pinch,np.cross(down,pinch)])
    qg,pe,re=kin.solve(point,R,np.r_[cfg['robot']['ik_initial_guess_isaac_rad'],0,0],tcp_offset,lo,hi)
    qa,ape,are=kin.solve(point+[0,0,settings['lift_m']],R,np.r_[qg,0,0],tcp_offset,lo,hi)
    qm=None;mpe=mre=0.
    if settings.get('open_near_wire',False):
     qm,mpe,mre=kin.solve(point+[0,0,settings['opening_standoff_m']],R,np.r_[qg,0,0],tcp_offset,lo,hi)
    if pe<.0015 and re<.17 and ape<.0025 and are<.25 and mpe<.0015 and mre<.17:
     found.append((index,np.r_[qg,0,0],np.r_[qa,settings['open_finger_m'],settings['open_finger_m']],pe,re,qm))
     break
   if found:break
  return found[0] if found else None
 def transition(start,end,seconds):
  # Cubic position profile, including the derivative peak in the duration.
  duration=max(seconds,1.5*float(np.max(abs(end[:6]-start[:6])))/cfg['simulation']['joint_velocity_rad_s'],
               1.5*float(np.max(abs(end[6:]-start[6:])))/cfg['simulation']['finger_velocity_m_s'])
  count=max(2,math.ceil(duration*fps))
  for t in np.linspace(0,1,count):yield start+(end-start)*(t*t*(3-2*t))
 cases=settings.get('diagnostic_cases',[{'seed':s} for s in settings['seeds']])[:e['a'].trials]
 original_settings=settings.copy()
 for case in cases:
  settings={**original_settings,**case};seed=case['seed'];stride=settings.get('capture_stride',1);assert isinstance(stride,int) and stride>0
  friction_static=settings.get('static_friction',cfg['cable']['finger_static_friction']);friction_dynamic=settings.get('dynamic_friction',cfg['cable']['finger_dynamic_friction'])
  e['pm'].GetStaticFrictionAttr().Set(friction_static);e['pm'].GetDynamicFrictionAttr().Set(friction_dynamic)
  if e.get('cable_contact_pm') is not None:
   e['cable_contact_pm'].GetStaticFrictionAttr().Set(friction_static);e['cable_contact_pm'].GetDynamicFrictionAttr().Set(friction_dynamic)
  if e.get('cable_compliance') is not None:
   e['cable_compliance'].GetCompliantContactStiffnessAttr().Set(settings.get('contact_stiffness',cfg['cable']['compliant_contact_stiffness']))
  if (run/'STOP_REQUESTED').exists():break
  params=e['parameters'](None if case.get('nominal_geometry',False) else seed);episode=f'isaac_grasp_seed_{seed:06}'+('_'+case['profile'] if 'profile' in case else '');folder=root/'episodes'/episode;folder.mkdir();contact_stats.clear();contact_records.clear()
  if e.get('live_views') is not None:e['live_views'].status(f'Collection | seed {seed} | {params["shape_family"]}')
  if 'approach_tilt_by_family' in settings:settings['approach_tilt_deg']=settings['approach_tilt_by_family'][params['shape_family']]
  if 'prefer_raised_by_family' in settings:settings['prefer_raised_segments']=settings['prefer_raised_by_family'][params['shape_family']]
  (folder/'parameters.json').write_text(json.dumps(params,indent=2))
  result={'episode_id':episode,'seed':seed,'shape_family':params['shape_family'],'task_scope':'grasp_prefix_only',
          'full_task_success':None,'success':False,'frames':0,'max_lift_m':0.,'max_hold_steps':0,'contact_events':0,
          'capture_stride':stride,'approach_tilt_deg':settings.get('approach_tilt_deg',0.),'grasp_z_adjust_m':settings.get('grasp_z_adjust_m',0.)}
  result.update(static_friction=friction_static,dynamic_friction=friction_dynamic)
  result['contact_stiffness']=settings.get('contact_stiffness',cfg['cable'].get('compliant_contact_stiffness',0))
  q0=np.r_[np.array(cfg['robot']['home_joint_positions_isaac_rad'])+params['joint_jitter'],0,0];q0=np.clip(q0,lo,hi)
  initial=e['reset'](params,q0)
  if not np.isfinite(initial).all() or initial[:,2].min()<board_z-.001:
   result['rejection_reason']='invalid settling'
  else:
   plan=solve_candidates(params,initial,seed)
   if plan is None:result['rejection_reason']='no feasible grasp IK'
   else:
    index,qg,qa,pe,re,qm=plan;result.update(grasp_segment_index=int(index),ik_position_error_m=float(pe),ik_rotation_error_rad=float(re))
    closed_finger=params['diameter_m']/2*settings.get('holding_gap_ratio',0.);qg[6:]=closed_finger
    # Re-initialize before capture so planning time does not alter state.
    initial=e['reset'](params,q0)
    contact_stats.clear();contact_records.clear()
    q_open=q0.copy();q_open[6:]=settings['open_finger_m'];q_down=qg.copy();q_down[6:]=settings['open_finger_m'];q_up=qa.copy();q_up[6:]=closed_finger
    commands=[]
    opening_start=0;opening_end=0
    if settings.get('open_near_wire',False):
     q_above_closed=qa.copy();q_above_closed[6:]=0.
     q_near_closed=np.r_[qm,0.,0.];q_near_open=q_near_closed.copy();q_near_open[6:]=settings['open_finger_m']
     commands+=list(transition(q0,q_above_closed,2.5))
     commands+=list(transition(q_above_closed,q_near_closed,1.8));opening_start=len(commands)
     commands+=list(transition(q_near_closed,q_near_open,.6));opening_end=len(commands)
     commands+=list(transition(q_near_open,q_down,1.2))
    else:
     commands+=list(transition(q0,q_open,.6));opening_end=len(commands)
     commands+=list(transition(q_open,qa,2.5));commands+=list(transition(qa,q_down,3.))
    close_start=len(commands)
    commands+=list(transition(q_down,qg,1.5));commands+=[qg.copy() for _ in range(round(settings.get('closing_settle_s',0.)*fps))];lift_start=len(commands)
    commands+=list(transition(qg,q_up,3.));hold_start=len(commands)
    commands+=[q_up.copy() for _ in range(math.ceil(settings['verification_hold_s']*fps))]
    result['motion_profile']='closed_approach_open_near_wire' if settings.get('open_near_wire',False) else 'legacy_startup_open'
    result['phase_frames']={'opening_start':opening_start,'opening_end':opening_end,'closing_start':close_start,'lift_start':lift_start,'hold_start':hold_start}
    result['opening_standoff_target_m']=settings.get('opening_standoff_m')
    result['wire_mechanics']=e['report'].get('wire_mechanics',{'model':cfg['cable'].get('bending_model','free_spherical_rope')})
    frames=root/'frames'/episode;frames.mkdir();video_writers={}
    for view in ['global','wrist']:
     v=cv2.VideoWriter(str(folder/(view+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),fps/stride,(960,540));assert v.isOpened();video_writers[view]=v
    observations=[];actions=[];states=[];trace=[];wire_history=[];held=0;first_success=None;previous=q0.copy();started=time.perf_counter()
    _,orientation_goal=kin.tcp(qg,tcp_offset);centered_arm=qg[:6].copy();lift_origin=None;lift_destination=None;camera_issues=0;render_retries=0;lift_point_origin=None;lift_bias=None;lift_arm=None
    collecting=True
    try:
     for i,command in enumerate(commands):
      if (run/'STOP_REQUESTED').exists():result['rejection_reason']='interrupted';break
      # Capture both views and actual joints from the same pre-action state.
      state=np.asarray(art.get_joint_positions()).copy();paths={'frame_index':i,'timestamp':i/fps}
      if i==opening_start:
       tool_origin,tool_rotation=e['tool_pose']();tcp_at_open=tool_origin+tool_rotation@tcp_offset;wire_at_open=e['positions']()
       result['opening_actual_tcp_to_target_height_m']=float(tcp_at_open[2]-wire_at_open[index-1:index+2,2].mean())
       result['opening_actual_tcp_to_nearest_segment_m']=float(np.linalg.norm(wire_at_open-tcp_at_open,axis=1).min())
       result['finger_wire_contact_events_before_opening']=contact_stats.get('wire',0)
       result['opening_actual_finger_positions_m']=state[6:].tolist()
      if settings.get('close_center_feedback',False):
       if close_start<=i<lift_start:
        if (i-close_start)%3==0:
         point_now=e['positions']()[index-1:index+2].mean(0)
         fraction=(i-close_start)/max(1,lift_start-close_start-1)
         point_now[2]=initial[index-1:index+2,2].mean()+settings.get('grasp_z_adjust_m',0.)+settings.get('closing_micro_lift_m',.002)*np.clip((fraction-.65)/.35,0,1)
         # Left opens toward tool -Y, right toward +Y; compensate their actual asymmetric opening.
         center_offset=tcp_offset+np.array([0,(state[7]-state[6])/2,0])
         centered_arm,cpe,cre=kin.solve(point_now,orientation_goal,previous,center_offset,lo,hi)
         if cpe>.002 or cre>.25:result['rejection_reason']='closing center IK failed';break
        command=np.r_[centered_arm,command[6:]]
       elif i>=lift_start:
        if lift_origin is None:
         lift_origin=previous.copy();point_now,_=kin.tcp(lift_origin,tcp_offset)
         high,lpe,lre=kin.solve(point_now+[0,0,settings['lift_m']],orientation_goal,lift_origin,tcp_offset,lo,hi)
         if lpe>.003 or lre>.30:result['rejection_reason']='centered lift IK failed';break
         lift_destination=np.r_[high,closed_finger,closed_finger]
         actual_origin,actual_R=e['tool_pose']();lift_point_origin=actual_origin+actual_R@tcp_offset
         commanded_origin,_=kin.tcp(previous,tcp_offset);lift_bias=np.clip(commanded_origin-lift_point_origin,-.005,.005);lift_arm=previous[:6].copy()
        fraction=np.clip((i-lift_start)/max(1,hold_start-lift_start-1),0,1);fraction=fraction*fraction*(3-2*fraction)
        command=lift_origin+(lift_destination-lift_origin)*fraction;command[6:]=closed_finger
        if settings.get('cartesian_lift',False):
         if (i-lift_start)%3==0:
          if i>lift_start:
           fprev=np.clip((i-1-lift_start)/max(1,hold_start-lift_start-1),0,1);fprev=fprev*fprev*(3-2*fprev)
           desired_prev=lift_point_origin+[0,0,settings['lift_m']*fprev];origin_now,rot_now=e['tool_pose']()
           lift_bias=np.clip(lift_bias+.25*(desired_prev-origin_now-rot_now@tcp_offset),-.005,.005)
          desired=lift_point_origin+[0,0,settings['lift_m']*fraction]
          lift_arm,lpe,lre=kin.solve(desired+lift_bias,orientation_goal,previous,tcp_offset,lo,hi)
          if lpe>.003 or lre>.30:result['rejection_reason']='Cartesian lift IK failed';break
         command=np.r_[lift_arm,closed_finger,closed_finger]
      if i%stride==0:
       images=e['render']()
       # RTX resources can be unavailable immediately after a scene reset.
       # render() uses delta_time=0: retry without moving the robot or cable.
       for warmup in range(5):
        invalid=[view for view in ['global','wrist'] if images[view].shape!=(540,960,3) or images[view].std()<=5]
        if not invalid:break
        images=e['render']();render_retries+=1
       for view in ['global','wrist']:
        img=images[view]
        if img.shape!=(540,960,3) or img.std()<=5:
         camera_issues+=1
         if stride==1:result['rejection_reason']='invalid camera frame';break
         if img.shape!=(540,960,3):continue
        if stride==1:
         name=f'image{i:06}_{view}.jpg';path=frames/name
         assert cv2.imwrite(str(path),cv2.resize(cv2.cvtColor(img,cv2.COLOR_RGB2BGR),(384,384)),[cv2.IMWRITE_JPEG_QUALITY,95])
         paths[view]=str(path.relative_to(root)).replace('\\','/')
        video_writers[view].write(cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
       if result.get('rejection_reason'):break
      # Enforce the exact same bounds and speed limits as the policy controller.
      vmax=np.r_[[cfg['simulation']['joint_velocity_rad_s']]*6,[cfg['simulation']['finger_velocity_m_s']]*2]/fps
      command=np.clip(np.clip(command,lo,hi),previous-vmax,previous+vmax)
      observations.append(paths);actions.append(raw(command));states.append(raw(state))
      e['step'](command);previous=command.copy();pos=e['positions']();origin,R=e['tool_pose']();tcp=origin+R@tcp_offset
      wire_history.append(pos.copy())
      region=slice(max(0,index-1),min(N,index+2));point=pos[region].mean(0);lift=float(np.median(pos[region,2]-initial[region,2]));distance=float(np.linalg.norm(tcp-point))
      bilateral=all(e['clock']-e['recent'][side]<=round(cfg['evaluation']['contact_memory_seconds']*cfg['simulation']['physics_hz']) for side in ['left','right'])
      holding=lift>=cfg['evaluation']['lift_threshold_m'] and bilateral and distance<cfg['evaluation']['max_tcp_to_grasp_region_m']
      held=held+1 if holding else 0;result['max_lift_m']=max(result['max_lift_m'],lift);result['max_hold_steps']=max(result['max_hold_steps'],held)
      if held>=fps and first_success is None:first_success=i
      trace.append(np.r_[i/fps,command,state,tcp,point,lift,bilateral,held])
      result['frames']=i+1
      if not np.isfinite(pos).all() or np.abs(pos).max()>3:result['rejection_reason']='unstable physics';break
      if tcp[2]<board_z-.002:result['rejection_reason']='tcp below board';break
      if i%60==0:
       print('COLLECTION_PROGRESS',episode,i,len(commands),'lift',round(lift,4),'held',held,flush=True)
       (folder/'progress.json').write_text(json.dumps({'frame':i,'planned_frames':len(commands),'lift_m':lift,'held_steps':held}))
    finally:
     collecting=False
     for v in video_writers.values():v.release()
    result['contact_events']=e['contact_events'];result['seconds']=time.perf_counter()-started
    result['surface_contact_events']=contact_stats.copy()
    result['camera_issues']=camera_issues;result['render_retries']=render_retries;result['close_center_feedback']=bool(settings.get('close_center_feedback',False))
    # Keep verification tail for audit, but exclude its redundant stationary labels.
    result['success']=first_success is not None and not result.get('rejection_reason')
    if not result.get('rejection_reason') and settings.get('open_near_wire',False) and (result.get('finger_wire_contact_events_before_opening',0)>0 or result.get('opening_actual_tcp_to_target_height_m',0.)<.02):
     result['success']=False;result['rejection_reason']='contact or insufficient clearance before near-wire opening'
    wire_penetration=max([max(0.,-v['separation']) for v in contact_records if v['category']=='wire'],default=0.)
    if 'max_wire_penetration' in e:
     wire_penetration=max(wire_penetration,float(e['max_wire_penetration']))
    result['max_recorded_wire_penetration_m']=wire_penetration
    if wire_penetration>params['diameter_m']/2:
     result['success']=False;result['rejection_reason']='excessive contact penetration'
    result['training_eligible']=result['success'] and stride==1
    result['training_frames']=(first_success+1) if result['training_eligible'] else 0
    if not result['success'] and not result.get('rejection_reason'):result['rejection_reason']='no verified lift and bilateral hold'
    np.savez_compressed(folder/'trajectory.npz',action=np.asarray(actions),state=np.asarray(states),trace=np.asarray(trace),wire_positions=np.asarray(wire_history),timestamp=np.arange(len(actions))/fps)
    (folder/'frame_paths.json').write_text(json.dumps(observations,indent=2))
  (folder/'result.json').write_text(json.dumps(result,indent=2));report['episodes'].append(result)
  (folder/'contact_records.json').write_text(json.dumps(contact_records),encoding='utf-8')
  report['accepted_episodes']=sum(t['success'] for t in report['episodes']);report['rejected_episodes']=sum(not t['success'] for t in report['episodes']);save()
  print('COLLECTION_RESULT',json.dumps(result),flush=True)
 report['status']='collection_complete' if not (run/'STOP_REQUESTED').exists() else 'collection_interrupted'
 report['dataset_root']=str(root);save()
 contact_subscription=None
