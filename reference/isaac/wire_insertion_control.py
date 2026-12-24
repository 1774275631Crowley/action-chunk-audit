"""Privileged-geometry insertion expert diagnostic. Only robot joints are driven.

All wire poses are read from PhysX. No attachment, endpoint pose command or moving
fixture is used. Optional full-task capture requires an independent audit.
"""
import json,math,time
from pathlib import Path
import numpy as np
from task_acceptance_policy import final_retained_depth
from scipy.spatial.transform import Rotation
from wire_insertion_math import endpoint,tip_metrics,inside_centerline,joint_gap,pick_candidates,solve_tip,align_rotation,physical_lengths,differential_tip_step,capsule_surface_clearance


class TrialRejected(RuntimeError):pass


def run(e):
 from qualified_legacy_planner import validate
 validate(e["cfg"])
 import cv2
 from pxr import UsdPhysics,PhysxSchema,PhysicsSchemaTools
 from omni.physx import get_physx_simulation_interface
 from omni.physx.bindings._physx import ContactEventType
 cfg=e['cfg'];settings=cfg['insertion'];base_settings=settings.copy();root=e['run'];report=e['report'];save=e['save'];kin=e['kin'];art=e['art']
 lo=e['lo'];hi=e['hi'];offset=e['tcp_offset'];fps=cfg['simulation']['control_hz'];stride=settings.get('capture_stride',6)
 collecting=e['a'].mode=='collect_insert'
 report.update(task_scope='wire_tip_insert_release_diagnostic',insertion_evaluated=True,learned_policy_evaluated=False,
               training_eligible=False,controller='privileged PhysX geometry IK; no tactile or image policy',insertion_trials=[])
 if collecting:
  report.update(task_scope='full_wire_insert_release_demonstration_candidates',dataset_root=str(root/'dataset'),episodes=[])
  (root/'dataset').mkdir()
  batch=cfg.get('dataset_collection',{});batch_start=time.perf_counter()
 for prim in e['stage'].Traverse():
  if str(prim.GetPath()).startswith('/World/reBotArm/') and prim.HasAPI(UsdPhysics.RigidBodyAPI):
   PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
 active=False;contact_counts={};penetration={};contact_samples=[];global_frame=0
 def contacts(headers,data):
  if not active:return
  for h in headers:
   if h.type==ContactEventType.CONTACT_LOST or not h.num_contact_data:continue
   pair=[e['actor_path'](h.actor0),e['actor_path'](h.actor1)]
   wire=any('/World/Cable/seg_' in p for p in pair);robot=any('/World/reBotArm/' in p for p in pair)
   fixture=any('/World/HorizontalFixture/' in p or '/World/FixtureSupport' in p for p in pair)
   category='wire_fixture' if wire and fixture else ('robot_fixture' if robot and fixture else ('wire_robot' if wire and robot else None))
   if category is None:continue
   contact_counts[category]=contact_counts.get(category,0)+1
   for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
    d=data[j];pen=max(0.,-float(d.separation));penetration[category]=max(pen,penetration.get(category,0.))
    # Keep the complete 30Hz audit evidence. A fixed 15000-row prefix
    # can discard the late bilateral hold of longer flexible-wire episodes.
    if e['clock']%e['substeps']==0:
     contact_samples.append({'physics_step':e['clock'],'category':category,'separation_m':float(d.separation),'impulse_norm':float(np.linalg.norm(np.asarray(d.impulse))),'position_m':np.asarray(d.position).tolist(),'actors':pair})
 subscription=get_physx_simulation_interface().subscribe_contact_report_events(contacts)
 for seed in base_settings['seeds'][:e['a'].trials]:
  if (root/'STOP_REQUESTED').exists():break
  if (root/'STOP_AFTER_EPISODE').exists():
   report['completion_reason']='graceful stop requested between episodes';break
  settings={**base_settings,**base_settings.get('per_seed_overrides',{}).get(str(seed),{})}
  active_family=cfg['cable']['shape_families'][seed%len(cfg['cable']['shape_families'])]
  settings['seating_extra_depth_m']=settings.get('seating_extra_depth_by_shape',{}).get(active_family,settings.get('seating_extra_depth_m',.004))
  if collecting:
   import shutil
   if shutil.disk_usage(root).free<batch.get('minimum_free_disk_gib',30)*1024**3:
    report['completion_reason']='minimum free disk reserve reached';break
   if time.perf_counter()-batch_start>batch.get('maximum_wall_hours',23.5)*3600:
    report['completion_reason']='wall time limit reached between episodes';break
   family=cfg['cable']['shape_families'][seed%len(cfg['cable']['shape_families'])];split=batch.get('seed_splits',{}).get(str(seed),'development')
   target=batch.get('accepted_per_family',{}).get(split)
   quota_episodes=report['episodes']
   if batch.get('shared_run_registry'):
    registry=json.loads(Path(batch['shared_run_registry']).read_text(encoding='utf-8'))
    quota_episodes=list(quota_episodes)
    for other in registry.get('runs',[]):
     other_root=Path(other)
     if other_root==root:continue
     other_report=other_root/'report.json'
     if other_report.exists():
      quota_episodes.extend(json.loads(other_report.read_text(encoding='utf-8')).get('episodes',[]))
    # Only committed, independently audited successes contribute to the shared quota.
    quota_episodes=list({(t['seed'],t['split']):t for t in quota_episodes if t.get('training_eligible')}.values())
   if batch.get('quota_material_multiplier') is not None:
    quota_episodes=[t for t in quota_episodes if abs(float(t.get('material_EI_multiplier',1.))-float(batch['quota_material_multiplier']))<1e-8]
   if target and sum(t.get('training_eligible',False) and t['shape_family']==family and t['split']==split for t in quota_episodes)>=target:
    report['quota_skipped_seeds']=report.get('quota_skipped_seeds',0)+1;continue
  folder=root/f'insertion_seed_{seed:06}';folder.mkdir();params=e['parameters'](seed)
  if settings.get('diagnostic_required_depth_m') is not None:
   params['sampled_required_depth_m']=params['required_depth_m'];params['required_depth_m']=settings['diagnostic_required_depth_m']
  params['tube_length_m']=cfg['hole']['body_length_m'];e['insertion_camera_params']=params
  if e.get('live_views') is not None:e['live_views'].status(f'Validation | seed {seed} | {params["shape_family"]} | planning')
  (folder/'parameters.json').write_text(json.dumps(params,indent=2))
  result={'seed':seed,'shape_family':params['shape_family'],'success':False,'grasp_verified':False,'aligned_before_entry':False,
          'inserted_while_grasped':False,'released_and_retained':False,'required_depth_m':params['required_depth_m'],'final_required_retained_depth_m':final_retained_depth(cfg,params),
          'max_tip_depth_m':-99.,'entered_from_front':False,'training_eligible':False,'steps':0,'phases':[],
          'physics_hz':cfg['simulation']['physics_hz'],'control_hz':fps,'physics_substeps':e['substeps']}
  report['insertion_trials'].append(result);save();q0=np.clip(np.r_[np.array(cfg['robot']['home_joint_positions_isaac_rad'])+params['joint_jitter'],0,0],lo,hi)
  e['reset'](params,q0);e['render']();started=time.perf_counter();rows=[];wires=[];quaternions=[];phase_names=[];video_frames=[];writers={}
  previous=q0.copy();phase='planning';end=1;index=0;current=None;prior_depth=None;phase_tick=0;last_tcp_bias=np.zeros(3);recorder=None;servo_error_filter=None;servo_previous_goal=None
  timing={'physics_and_drive':0.,'geometry_and_checks':0.,'diagnostics':0.,'planning':0.,'second_reset':0.}
  contact_counts.clear();penetration.clear();contact_samples.clear()
  def geometry():
   centers,quats=e['wire_poses']();matrices=np.array([e['rotation'](q) for q in quats])
   return centers,quats,matrices
  def phase_begin(name):
   nonlocal phase,phase_tick,last_tcp_bias,servo_error_filter,servo_previous_goal
   phase=name;phase_tick=0;last_tcp_bias=np.zeros(3);servo_error_filter=None;servo_previous_goal=None;result['phases'].append({'name':name,'first_frame':len(rows),'sim_time_s':len(rows)/fps});save()
   if e.get('live_views') is not None:e['live_views'].status(f'Validation | seed {seed} | {params["shape_family"]} | {name}')
   print('INSERT_PHASE',seed,name,'frame',len(rows),flush=True)
  def tick(command):
   nonlocal previous,global_frame,phase_tick,current,prior_depth
   if (root/'STOP_REQUESTED').exists():raise TrialRejected('interrupted by request')
   vmax=np.r_[[cfg['simulation']['joint_velocity_rad_s']]*6,[cfg['simulation']['finger_velocity_m_s']]*2]/fps
   command=np.clip(np.clip(command,lo,hi),previous-vmax,previous+vmax)
   if recorder is not None:
    try:recorder.record_pre_action(command,phase)
    except RuntimeError as error:raise TrialRejected('training observation capture failed: '+str(error))
   reuse_images=recorder is not None and batch.get('reuse_pre_action_diagnostic_images',False)
   if reuse_images:
    if current is not None:pre_metrics={k:current[k] for k in ['depth_m','radial_error_m','axis_error_deg']}
    else:
     pc,pq,pm=geometry();pt,pd=endpoint(pc,pm,physical_lengths(params),end);pre_metrics=tip_metrics(pt,pd,params)
   physics_started=time.perf_counter();e['step'](command);previous=command.copy()
   timing['physics_and_drive']+=time.perf_counter()-physics_started;geometry_started=time.perf_counter()
   centers,quats,matrices=geometry();point,tangent=endpoint(centers,matrices,physical_lengths(params),end)
   tcp,R=e['tool_pose']();tcp=tcp+R@offset;metrics=tip_metrics(point,tangent,params);containment=inside_centerline(centers,matrices,physical_lengths(params),params,end)
   surface=capsule_surface_clearance(centers,matrices,params,end) if metrics['depth_m']>=0 else {'capsule_surface_inside_clearance':False,'max_capsule_surface_radial_excess_m':None,'interior_capsule_surface_samples':0}
   gap=joint_gap(centers,matrices,params['lengths']);state=np.asarray(art.get_joint_positions()).copy()
   if prior_depth is not None and prior_depth<0<=metrics['depth_m']:
    result['entered_from_front']=metrics['radial_error_m']<=(params['bore_diameter_m']-params['diameter_m'])/2+.0001 and phase in ['insert','hold_inserted']
   prior_depth=metrics['depth_m'];result['max_tip_depth_m']=max(result['max_tip_depth_m'],metrics['depth_m'])
   current={'centers':centers,'quats':quats,'matrices':matrices,'tip':point,'tangent':tangent,'tcp':tcp,'R':R,**metrics,**containment,**surface,'joint_gap_m':gap}
   rows.append(np.r_[len(rows)/fps,command,state,tcp,point,metrics['depth_m'],metrics['radial_error_m'],metrics['axis_error_deg'],gap]);wires.append(centers);quaternions.append(quats);phase_names.append(phase)
   result['steps']=len(rows);result['max_joint_gap_m']=max(result.get('max_joint_gap_m',0.),gap)
   if not np.isfinite(centers).all() or np.abs(centers).max()>3:raise TrialRejected('unstable wire physics')
   if gap>settings['joint_gap_limit_m']:raise TrialRejected('wire joint separation exceeds quality limit')
   if penetration.get('wire_fixture',0.)>settings['contact_penetration_limit_m']:raise TrialRejected('wire penetrated fixture beyond quality limit')
   if penetration.get('robot_fixture',0.)>settings['contact_penetration_limit_m']:raise TrialRejected('robot contacted fixture beyond quality limit')
   if penetration.get('wire_robot',0.)>settings['contact_penetration_limit_m']:raise TrialRejected('wire penetrated finger beyond quality limit')
   if tcp[2]<e['board_z']-.002:raise TrialRejected('robot TCP below work mat')
   timing['geometry_and_checks']+=time.perf_counter()-geometry_started;diagnostics_started=time.perf_counter()
   if global_frame%stride==0 or phase_tick==0:
    if reuse_images:images=recorder.last_images
    else:
     images=e['render']()
     for _ in range(5):
      if all(images[v].shape==(540,960,3) and images[v].std()>5 for v in ['global','wrist']):break
      images=e['render']()
     if not all(images[v].shape==(540,960,3) and images[v].std()>5 for v in ['global','wrist']):raise TrialRejected('invalid policy camera render after bounded retries')
    if 'detail' in writers:
     if images['detail'].shape!=(540,960,3):images['detail']=np.zeros((540,960,3),dtype=np.uint8)
     if images['detail'].std()<=5:result['detail_low_information_frames']=result.get('detail_low_information_frames',0)+1
    pair=np.hstack([images['global'],images['wrist']]);banner=np.zeros((36,1920,3),np.uint8)
    view_metrics=pre_metrics if reuse_images else metrics
    observation_order='before_action' if reuse_images else 'after_action'
    cv2.putText(banner,f'SCRIPTED INSERTION | {observation_order} | {phase} | t={(len(rows)-1)/fps:.1f}s | depth {view_metrics["depth_m"]*1000:.2f} mm | radial {view_metrics["radial_error_m"]*1000:.2f} mm',(12,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,220,80),1,cv2.LINE_AA)
    if global_frame%stride==0:
     writers['pair'].write(cv2.cvtColor(np.vstack([banner,pair]),cv2.COLOR_RGB2BGR))
     if 'detail' in writers:writers['detail'].write(cv2.cvtColor(images['detail'],cv2.COLOR_RGB2BGR))
     video_frames.append({'video_frame':len(video_frames),'physics_control_frame':len(rows)-1,'time_s':(len(rows)-1)/fps,'phase':phase,'observation_order':observation_order,**view_metrics})
    if phase_tick==0:
     for view,img in images.items():e['receiver'].IsaacJointMirror._write_png_rgb(folder/f'{phase}_{view}.png',img)
   if phase_tick%30==0:
    print('INSERT_PROGRESS',seed,phase,phase_tick,'depth_mm',round(metrics['depth_m']*1000,2),'radial_mm',round(metrics['radial_error_m']*1000,2),'axis_deg',round(metrics['axis_error_deg'],2),flush=True)
    (folder/'progress.json').write_text(json.dumps({'phase':phase,'phase_tick':phase_tick,**metrics,'contact_counts':contact_counts,'penetration_m':penetration},indent=2))
   phase_tick+=1;global_frame+=1
   timing['diagnostics']+=time.perf_counter()-diagnostics_started
   return current
  def move(name,target,seconds):
   phase_begin(name);start=previous.copy();target=np.asarray(target)
   shaped=(settings.get('motion_profile_by_shape',{}).get(params['shape_family'])=='septic_transfer'
           and name in ['transfer_above_fixture','lower_to_mouth'])
   peak=2.1875 if shaped else 1.5
   duration=max(seconds,peak*np.max(abs(target[:6]-start[:6]))/cfg['simulation']['joint_velocity_rad_s'],peak*np.max(abs(target[6:]-start[6:]))/cfg['simulation']['finger_velocity_m_s'])
   count=max(2,math.ceil(duration*fps))
   for t in np.linspace(0,1,count):
    # Septic endpoints have zero velocity, acceleration, and jerk.
    fraction=t**4*(35+t*(-84+t*(70-20*t))) if shaped else t*t*(3-2*t)
    tick(start+(target-start)*fraction)
  def hold(name,seconds):
   phase_begin(name)
   for _ in range(math.ceil(seconds*fps)):tick(previous)
  def in_bore(c):
   return c['depth_m']>=(final_retained_depth(cfg,params) if phase=='hold_released' else params['required_depth_m']) and c['capsule_surface_inside_clearance'] and result['entered_from_front']
  def grasped():
   bilateral=all(e['clock']-e['recent'][side]<=round(cfg['evaluation']['contact_memory_seconds']*cfg['simulation']['physics_hz']) for side in ['left','right'])
   return bilateral and np.linalg.norm(current['centers']-current['tcp'],axis=1).min()<.015
  def insertion_direction_goal(c,axis,profile):
   if not profile.get('curvature_chord_alignment',False) or phase not in ['insert','hold_inserted'] or c['depth_m']<=.001:
    return np.asarray(axis),c['axis_error_deg']
   # Fit the secant of the physically simulated leading prefix to the bore.
   # This changes the robot's commanded orientation, never a wire body pose.
   centers=c['centers'] if end==0 else c['centers'][::-1]
   points=np.vstack([c['tip'],centers]);distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
   depth=min(c['depth_m'],.025)
   back=np.array([np.interp(depth,distance,points[:,j]) for j in range(3)])
   chord=c['tip']-back;chord/=np.linalg.norm(chord)
   direction=align_rotation(chord,axis)@c['tangent']
   angle=float(np.rad2deg(np.arccos(np.clip(chord@axis,-1,1))))
   result['curvature_chord_target_tip_axis_deg']=float(np.rad2deg(np.arccos(np.clip(direction@axis,-1,1))))
   result['curvature_chord_axis_error_deg']=angle
   return direction,angle
  def tip_servo(goal,axis):
   nonlocal servo_error_filter,servo_previous_goal
   c=current;profile=settings.get('tip_servo_by_shape',{}).get(params['shape_family'],{})
   gain=profile.get('gain',settings.get('servo_gain',.2));position_error=np.asarray(goal)-c['tip'];raw_position_error=position_error.copy()
   tracking_axis,_=insertion_direction_goal(c,axis,profile)
   axis_error=Rotation.from_matrix(align_rotation(c['tangent'],tracking_axis)).as_rotvec()
   tau=profile.get('error_filter_tau_s',0.)
   if tau>0.:
    # Filter only the expert feedback correction, never observations, clocks,
    # physical poses, or the independent acceptance checks. Curved free wire
    # has bending modes that an instantaneous rigid-tip Jacobian can excite.
    if servo_error_filter is None:servo_error_filter=np.zeros(6)
    alpha=-np.expm1(-1./(fps*tau))
    servo_error_filter+=alpha*(np.r_[position_error,axis_error]-servo_error_filter)
    position_error=servo_error_filter[:3];axis_error=servo_error_filter[3:]
   delta=position_error*gain;max_step=settings['lateral_correction_m_s']/fps
   # Follow the high-frequency tip displacement slightly to absorb bending
   # energy through real robot motion; never change the wire's material/pose.
   if tau>0.:delta+=profile.get('flex_mode_following_gain',0.)*(position_error-raw_position_error)
   if profile.get('goal_feedforward',False):
    if servo_previous_goal is not None:delta+=np.asarray(goal)-servo_previous_goal
    servo_previous_goal=np.asarray(goal).copy()
   if np.linalg.norm(delta)>max_step:delta*=max_step/np.linalg.norm(delta)
   rotation=axis_error*profile.get('axis_gain',gain);limit=np.deg2rad(settings.get('axis_correction_deg_s',18.))/fps
   if np.linalg.norm(rotation)>limit:rotation*=limit/np.linalg.norm(rotation)
   direction_goal=Rotation.from_rotvec(rotation).as_matrix()@c['tangent']
   local_tip=c['R'].T@(c['tip']-c['tcp']);local_direction=c['R'].T@c['tangent']
   actual=np.asarray(art.get_joint_positions()).copy()
   try:dq=differential_tip_step(kin,actual,previous,offset,local_tip,local_direction,delta,direction_goal,lo,hi,settings.get('servo_joint_damping_m_rad',.006),settings.get('servo_joint_step_rad',.015),axis_weight=profile.get('axis_weight_m',.03))
   except ValueError as ex:raise TrialRejected(str(ex))
   # Integrate bounded joint increments. Independently clipping a distant IK
   # solution destroys its coordinated path, especially near a singularity.
   q=previous[:6]+dq
   result['max_servo_joint_increment_rad']=max(result.get('max_servo_joint_increment_rad',0.),float(np.max(abs(dq))))
   return tick(np.r_[q,0.,0.])
  try:
   planning_started=time.perf_counter()
   centers,quats,matrices=geometry();initial=centers.copy();plans,rejected=pick_candidates(kin,params,centers,matrices,{**cfg,'insertion':settings},lo,hi)
   timing['planning']=time.perf_counter()-planning_started
   (folder/'plans.json').write_text(json.dumps({'feasible':plans,'rejected':rejected},indent=2))
   if not plans:raise TrialRejected('no reachable endpoint grasp and mouth pose')
   plan=plans[settings.get('plan_rank',0)];end=plan['end'];index=plan['index'];result.update(end=end,grasp_segment_index=index,plan_score=plan['score'],pick_tilt_deg=plan.get('pick_tilt_deg',settings['pick_tilt_deg']))
   resetting_started=time.perf_counter();e['reset'](params,q0);contact_counts.clear();penetration.clear();contact_samples.clear()
   timing['second_reset']=time.perf_counter()-resetting_started
   if collecting:
    from insertion_data_capture import InsertionEpisodeRecorder
    recorder=InsertionEpisodeRecorder(e,folder,seed,params)
   for name,size in [('pair',(1920,576))]+([('detail',(960,540))] if 'detail' in e['cameras'] else []):
    v=cv2.VideoWriter(str(folder/(name+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),fps/stride,size);assert v.isOpened();writers[name]=v
   result['physics_clock_start']=e['clock'];active=True
   qg=np.r_[plan['q_grasp'],0.,0.];qa=np.r_[plan['q_above'],0.,0.];qm=np.r_[plan['q_near'],0.,0.];qo=qm.copy();qo[6:]=cfg['collection']['open_finger_m'];qd=qg.copy();qd[6:]=cfg['collection']['open_finger_m']
   move('closed_approach',qa,2.5);move('near_wire_closed',qm,1.8)
   result['opening_tcp_to_pick_height_m']=float(current['tcp'][2]-current['centers'][index-1:index+2,2].mean());result['wire_contacts_before_open']=contact_counts.get('wire_robot',0)
   if result['opening_tcp_to_pick_height_m']<.02 or result['wire_contacts_before_open']:raise TrialRejected('insufficient opening clearance or premature contact')
   move('open_near_wire',qo,.6);move('descend_open',qd,1.2);move('grasp',qg,1.5);move('lift',qa,3.);hold('verify_grasp',1.)
   lift=float(np.median(current['centers'][index-1:index+2,2]-initial[index-1:index+2,2]));bilateral=all(e['clock']-e['recent'][side]<=round(cfg['evaluation']['contact_memory_seconds']*cfg['simulation']['physics_hz']) for side in ['left','right'])
   result['grasp_lift_m']=lift;result['grasp_verified']=bool(lift>=.03 and bilateral and np.linalg.norm(current['tcp']-current['centers'][index-1:index+2].mean(0))<.02)
   if not result['grasp_verified']:raise TrialRejected('endpoint grasp not verified')
   entry=np.asarray(params['entry_m']);axis=np.asarray(params['axis_into_fixture'])
   # Move the entire curved cable away from the housing before rotating it.
   qclear=None
   for retract,raise_m in [(settings.get('clear_retract_m',.10),settings.get('clear_raise_m',.15)),(.10,.12),(.07,.10)]:
    clear=current['tcp']-axis*retract+[0,0,raise_m]
    candidate,cpe,cre=kin.solve(clear,current['R'],previous,offset,lo,hi)
    if cpe<.002 and cre<.15:
     qclear=candidate;result['clear_pose_mode']='fixed_tool_rotation';break
    lp=current['R'].T@(current['tip']-current['tcp']);ld=current['R'].T@current['tangent']
    candidate,cpe,ca=solve_tip(kin,current['tip']-axis*retract+[0,0,raise_m],current['tangent'],lp,ld,previous,offset,lo,hi)
    if cpe<.002 and ca<3.:
     qclear=candidate;result['clear_pose_mode']='fixed_tip_tangent_free_roll';break
   if qclear is None:raise TrialRejected('no reachable retract-and-raise pose')
   move('retract_and_raise',np.r_[qclear,0.,0.],4.);hold('settle_clear',.5)
   if not grasped():raise TrialRejected('wire slipped while raising clear of fixture')
   local_tip=current['R'].T@(current['tip']-current['tcp']);local_direction=current['R'].T@current['tangent'];mouth=entry-axis*settings['mouth_standoff_m']
   qmouth,pe,ae=solve_tip(kin,mouth,axis,local_tip,local_direction,previous,offset,lo,hi)
   result['postlift_mouth_IK']={'position_error_m':pe,'axis_error_deg':ae}
   if pe>.002 or ae>3.:raise TrialRejected('measured lifted wire has no reachable aligned mouth pose')
   # Raise the tip above the fixture before lowering to the front of its mouth.
   # IK feasibility alone is not collision qualification; actual contacts and
   # cable connectivity are monitored at every physical control step.
   qhigh=None
   for height in settings.get('transfer_height_candidates_m',[.18,.15,.12]):
    candidate,hpe,ha=solve_tip(kin,mouth+[0,0,height],axis,local_tip,local_direction,qmouth,offset,lo,hi)
    if hpe<.002 and ha<3.:qhigh=candidate;result['transfer_height_m']=height;break
   if qhigh is None:raise TrialRejected('no reachable transfer pose above fixture')
   move('transfer_above_fixture',np.r_[qhigh,0.,0.],settings.get('transfer_s',6.))
   move('lower_to_mouth',np.r_[qmouth,0.,0.],3.);hold('settle_at_mouth',.5)
   result['transfer_grasp_verified']=bool(grasped())
   if not result['transfer_grasp_verified']:raise TrialRejected('wire slipped during transfer')
   phase_begin('align');stable=0
   for _ in range(round(settings['max_phase_sim_seconds']*fps)):
    c=tip_servo(mouth,axis)
    good=abs(c['depth_m']+settings['mouth_standoff_m'])<.0005 and c['radial_error_m']<.00035 and c['axis_error_deg']<1.5
    stable=stable+1 if good else 0
    if stable>=10:break
   else:raise TrialRejected('tip alignment timeout')
   result['aligned_before_entry']=True;result['alignment_metrics']={k:current[k] for k in ['depth_m','radial_error_m','axis_error_deg']};phase_begin('insert');advance=current['depth_m'];deep_stable=0
   seat_depth=params['required_depth_m']+settings.get('seating_extra_depth_m',.0004);result['commanded_seat_depth_m']=seat_depth
   seating_history=[];plateau_window=round(settings.get('seating_plateau_window_s',0.)*fps)
   insert_profile=settings.get('tip_servo_by_shape',{}).get(params['shape_family'],{})
   for _ in range(round(insert_profile.get('maximum_insert_sim_seconds',settings['max_phase_sim_seconds'])*fps)):
    profile=settings.get('tip_servo_by_shape',{}).get(params['shape_family'],{})
    if profile.get('gate_insertion_advance',False):
     c=current
     _,tracking_axis_error=insertion_direction_goal(c,axis,profile)
     aligned=(c['radial_error_m']<.00035 and tracking_axis_error<1.)
     if aligned:
      advance=min(advance+settings['tip_advance_m_s']/fps,seat_depth,c['depth_m']+.001)
     result['insertion_advance_paused_frames']=result.get('insertion_advance_paused_frames',0)+int(not aligned)
    else:advance=min(advance+settings['tip_advance_m_s']/fps,seat_depth)
    c=tip_servo(entry+axis*advance,axis);deep_stable=deep_stable+1 if in_bore(c) and c['depth_m']>=seat_depth-.0003 else 0
    if deep_stable>=10:break
    seating_history.append((c['depth_m'],bool(in_bore(c) and grasped())))
    if plateau_window and advance>=seat_depth and len(seating_history)>=plateau_window:
     window=seating_history[-plateau_window:];depths=[value[0] for value in window]
     if (all(value[1] for value in window)
         and min(depths)>=params['required_depth_m']+settings.get('minimum_seating_margin_m',.002)
         and max(depths)-min(depths)<=settings.get('seating_plateau_range_m',.00035)):
      result['seating_stop_reason']='stable physical depth plateau above required depth and margin'
      result['seating_plateau_min_depth_m']=min(depths);seat_depth=float(c['depth_m']);result['adaptive_hold_depth_m']=seat_depth
      break
   else:raise TrialRejected('insertion timeout or jam before target depth')
   phase_begin('hold_inserted');held=0
   for _ in range(round(settings['hold_inserted_s']*fps)):
    c=tip_servo(entry+axis*seat_depth,axis);held=held+1 if in_bore(c) and grasped() else 0
   result['inserted_while_grasped']=held>=round(settings['hold_inserted_s']*fps)
   if not result['inserted_while_grasped']:raise TrialRejected('target insertion depth not retained while grasped')
   if settings.get('release_after_insertion',True):
    release_seconds=float(settings.get('release_seconds_by_shape',{}).get(params['shape_family'],.8))
    if not .8<=release_seconds<=5.:raise TrialRejected('release duration outside qualified bounded range')
    opened=previous.copy();opened[6:]=cfg['collection']['open_finger_m'];move('release',opened,release_seconds)
    separation=settings.get('release_separation_by_shape',{}).get(params['shape_family'])
    if separation:
     # Optional near-end escape, qualified separately from the axial retreat.
     # Wire poses are never commanded; actual contact and final-depth gates apply.
     if not settings.get('near_end_geometry_gate'):
      from qualified_legacy_planner import validate_release_separation
      validate_release_separation(cfg)
     delta=np.asarray(separation['world_offset_m'],dtype=float)
     if delta.shape!=(3,) or not np.isfinite(delta).all() or np.linalg.norm(delta)>.05 or abs(float(delta@axis))>1e-6:
      raise TrialRejected('release separation must be bounded and perpendicular to hole axis')
     if np.min(np.asarray(art.get_joint_positions())[6:])<cfg['collection']['open_finger_m']*.75:
      raise TrialRejected('release separation requires physically open jaws')
     qseparate,pe,re=kin.solve(current['tcp']+delta,current['R'],previous,offset,lo,hi)
     if pe>.002 or re>.15:raise TrialRejected('release separation IK infeasible')
     move('release_separate',np.r_[qseparate,opened[6:]],float(separation.get('seconds',1.5)))
    qback,pe,re=kin.solve(current['tcp']-axis*.03,current['R'],previous,offset,lo,hi)
    if pe>.002 or re>.15:raise TrialRejected('release retraction IK infeasible')
    move('retract_open',np.r_[qback,opened[6:]],2.);phase_begin('hold_released');held=0
    for _ in range(round(settings['hold_released_s']*fps)):
     c=tick(previous);held=held+1 if in_bore(c) else 0
    result['released_and_retained']=held>=round(settings['hold_released_s']*fps)
   result['success']=bool(result['grasp_verified'] and result['aligned_before_entry'] and result['inserted_while_grasped'] and result['released_and_retained'])
   if not result['success']:result['rejection_reason']='wire did not remain at required depth after release'
  except TrialRejected as ex:
   result['rejection_reason']=str(ex)
  finally:
   active=False
   for v in writers.values():v.release()
   result.update(seconds=time.perf_counter()-started,contact_event_counts=contact_counts.copy(),max_penetration_m=penetration.copy())
   result['performance_seconds']=timing.copy()
   if recorder is not None:result['performance_seconds']['capture']=recorder.timing_seconds.copy()
   if e.get('actor_path_stats') is not None:result['contact_actor_path_cache']=e['actor_path_stats'].copy()
   if current is not None:result['final_metrics']={k:current[k] for k in ['depth_m','radial_error_m','axis_error_deg','interior_samples','max_interior_centerline_radial_m','centerline_inside_clearance','capsule_surface_inside_clearance','max_capsule_surface_radial_excess_m','interior_capsule_surface_samples','joint_gap_m']}
   if current is not None:
    try:
     for view,img in e['render']().items():e['receiver'].IsaacJointMirror._write_png_rgb(folder/f'final_{view}.png',img)
    except Exception as ex:result['final_snapshot_error']=repr(ex)
   np.savez_compressed(folder/'trajectory.npz',trace=np.asarray(rows),wire_centers=np.asarray(wires),wire_quaternions=np.asarray(quaternions),phase=np.asarray(phase_names))
   if recorder is not None:
    capture=recorder.finish(result,len(rows));result['training_capture']=capture;report['episodes'].append(capture)
   (folder/'video_frames.json').write_text(json.dumps(video_frames,indent=2))
   (folder/'contacts.json').write_text(json.dumps(contact_samples));(folder/'result.json').write_text(json.dumps(result,indent=2))
   if recorder is not None and result['success']:
    from audit_insertion_capture import audit_episode
    audit=audit_episode(recorder.folder,folder,cfg);capture['training_eligible']=bool(audit['passed'] and not batch.get('qualification_only',False));capture['requires_independent_audit']=not audit['passed']
    if batch.get('qualification_only',False):
     capture['candidate_for_training']=False;capture['training_exclusion_reason']='performance qualification only; duplicated development scene excluded'
     report['performance_validation_only']=True
    capture['audit_path']=str(recorder.folder/'audit.json')
    if not audit['passed']:
     capture['capture_audit_failure']=audit.get('error');report['capture_integrity_failure']=audit.get('error')
    else:report['capture_integration_verified']=True
    from training_eligibility import apply_policy
    apply_policy(capture,result,params)
    (recorder.folder/'result.json').write_text(json.dumps(capture,indent=2));(folder/'result.json').write_text(json.dumps(result,indent=2))
   if collecting:
    report['accepted_episodes']=sum(t.get('training_eligible',False) for t in report['episodes'])
    report['physics_successes']=sum(t['success'] for t in report['insertion_trials'])
    if str(result.get('rejection_reason','')).startswith('training observation capture failed'):
     report['capture_integrity_failure']=result['rejection_reason']
   save()
   print('INSERT_RESULT',json.dumps(result),flush=True)
  if collecting and report.get('capture_integrity_failure'):
   report['completion_reason']='capture integrity failure; stopped instead of accumulating misaligned data';break
 report['status']=('insertion_collection_complete' if collecting else 'insertion_diagnostic_complete') if not (root/'STOP_REQUESTED').exists() else 'insertion_interrupted';save();subscription=None
