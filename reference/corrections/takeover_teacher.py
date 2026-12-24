"""One live-state teacher qualification. No reset, model, physics stepping, or dataset admission."""
from pathlib import Path
import copy,json,re,time
import numpy as np
from scipy.spatial.transform import Rotation
from teacher_wire_math import pick_candidates

class Teacher:
 def __init__(self,e,params,initial,plan,run):
  self.e=e;self.params=params;self.initial=np.asarray(initial).copy();self.plan=plan;self.run=Path(run)
  with np.load(plan['prefix_file'],allow_pickle=False) as z:self.prefix=z['command_isaac'].copy();self.reference_q=z['expected_handoff_q'].copy();self.reference_wire=z['expected_handoff_wire'].copy()
  assert self.prefix.shape==(int(plan['prefix_frames']),8) and np.isfinite(self.prefix).all()
  self.cfg=copy.deepcopy(e['cfg']);self.cfg['insertion'].update(self.cfg['insertion'].get('per_seed_overrides',{}).get(str(params['seed']),{}))
  self.stage='replayed_recorded_policy_prefix';self.start_frame=0;self.stable=0;self.selected=None;self.handoff=None;self.events={};self.contact_streak=0;self.held_streak=0;self.max_held=0;self.max_contact=0
  self.done=False;self.reason=None;self.grasp_q=None;self.lift_goal=None;self.hold_R=None
  self.audit=(self.run/'teacher_control_audit.jsonl').open('x',encoding='utf8',buffering=65536)
  # Read authored final collider values once; no PhysX/material writes and no new gate.
  if 'stage' in e:
   rows=[]
   for prim in e['stage'].Traverse():
    path=str(prim.GetPath())
    if ('gripper_left' in path or 'gripper_right' in path) and ('collision' in path.lower() or prim.GetAttribute('physxCollision:contactOffset').IsValid()):
     values={}
     for name in ['physxCollision:contactOffset','physxCollision:restOffset']:
      attr=prim.GetAttribute(name);value=attr.Get() if attr.IsValid() else None;values[name]=None if value is None else float(value)
     rows.append(dict(path=path,**values))
   (self.run/'STARTUP_AUTHORED_FINGER_COLLIDER_OFFSETS.json').write_text(json.dumps(dict(status='read_only_authored_USD_values_after_scene_initialization',colliders=rows,physics_parameter_writes=0,note='Authored attribute snapshot, not a claim about undocumented runtime PhysX caches; missing values reported, not a physical early-stop gate.'),indent=2),encoding='utf8')
 def live(self):
  q=np.asarray(self.e['art'].get_joint_positions()).copy();v=np.asarray(self.e['art'].get_joint_velocities()).copy();centers,quats=self.e['wire_poses']();centers=np.asarray(centers).copy();quats=np.asarray(quats).copy();origin,R=self.e['tool_pose']();tcp=np.asarray(origin)+np.asarray(R)@self.e['tcp_offset']
  assert q.shape==(8,) and v.shape==(8,) and centers.shape==(48,3) and quats.shape==(48,4)
  assert np.isfinite(np.r_[q,v,centers.ravel(),quats.ravel(),tcp]).all()
  return q,v,centers,quats,tcp,np.asarray(R)
 def transition(self,stage,frame):self.stage=stage;self.start_frame=frame;self.stable=0
 def abstain(self,reason):self.reason=reason;self.stage='teacher_abstained';self.done=True
 def plan_from_live(self,frame,previous):
  q,v,centers,quats,tcp,R=self.live();cfg=copy.deepcopy(self.cfg);cfg['robot']['ik_initial_guess_isaac_rad']=q[:6].tolist()
  # The supported qualification is early tabletop/no existing held object, not arbitrary states.
  if self.contact_streak or np.max(centers[:,2]-self.initial[:,2])>.02:
   self.abstain('unsupported_existing_contact_or_lifted_wire_at_handoff');return
  if np.any(q[:6]<self.e['lo'][:6]) or np.any(q[:6]>self.e['hi'][:6]):
   self.abstain('actual_joint_state_outside_existing_IK_domain');return
  matrices=Rotation.from_quat(quats[:,[1,2,3,0]]).as_matrix()
  t=time.monotonic();plans,rejected=pick_candidates(self.e['kin'],self.params,centers,matrices,cfg,self.e['lo'],self.e['hi'])
  if not plans:self.abstain('no_live_geometry_reachable_grasp_plan');return
  # Prefer the least first-approach travel from actual q, then original source plan score.
  plans.sort(key=lambda x:(float(np.linalg.norm(np.asarray(x['q_above'])-q[:6])),x['score']))
  self.selected=plans[0];self.index=int(self.selected['index']);self.R_pick=np.asarray(self.selected['R_pick']);self.planned_point=centers[self.index-1:self.index+2].mean(0);self.planned_centers=centers.copy()
  self.handoff=dict(frame=frame,sim_seconds=frame/30,actual_q=q.tolist(),actual_qvel=v.tolist(),last_applied_command=np.asarray(previous).tolist(),wire_centers=centers.tolist(),wire_quaternions=quats.tolist(),tcp=tcp.tolist(),
   q_vs_original_prefix_max_abs=float(np.max(abs(q-self.reference_q))),wire_vs_original_prefix_max_abs=float(np.max(abs(centers-self.reference_wire))),source=f"actual live simulator after{self.plan['prefix_frames']} physically applied recordedpolicy commands",no_reset_or_teleport=True,IK_seconds=time.monotonic()-t,selected_live_plan=self.selected,feasible_plans=len(plans),rejected_plans=len(rejected))
  (self.run/'TEACHER_HANDOFF.json').write_text(json.dumps(self.handoff,indent=2,allow_nan=False),encoding='utf8');self.transition('approach_above',frame)
 def contact(self,tick,pair,impulses):
  cable=next((p for p in pair if '/Cable/seg_' in p),None)
  if cable is None:return
  idx=int(re.search(r'/Cable/seg_(\d+)',cable).group(1));row=self.events.setdefault(int(tick),{'left':set(),'right':set()})
  for side in ['left','right']:
   if any('gripper_'+side in p for p in pair):row[side].add(idx)
 def after_physics(self,tick,centers,tcp):
  # Callback tick t occurs during world_step, before raw trace increments to t+1.
  row=self.events.pop(int(tick)-1,{'left':set(),'right':set()});same=row['left']&row['right'];self.contact_streak=self.contact_streak+1 if same else 0;self.max_contact=max(self.max_contact,self.contact_streak)
  good=[i for i in same if centers[i,2]-self.initial[i,2]>=.03 and np.linalg.norm(centers[i]-tcp)<.02]
  self.held_streak=self.held_streak+1 if good else 0;self.max_held=max(self.max_held,self.held_streak)
  for old in list(self.events):
   if old<int(tick)-2:self.events.pop(old)
 def command(self,frame,previous):
  previous=np.asarray(previous,dtype=float)
  if frame<int(self.plan['prefix_frames']):return self.prefix[frame].copy(),dict(actor='replayed_recorded_policy_prefix',teacher_label_valid=False,original_control_frame=frame)
  if self.selected is None and not self.done:self.plan_from_live(frame,previous)
  if self.done:return previous.copy(),dict(actor='teacher',teacher_label_valid=False,stage=self.stage,abstain_reason=self.reason)
  q,v,centers,quats,tcp,R=self.live();point=centers[self.index-1:self.index+2].mean(0)
  # Refresh the live target and planar tangent before contact; never return to original params centers.
  direction=centers[self.index+1]-centers[self.index-1];direction[2]=0.;length=np.linalg.norm(direction)
  if length<1e-5:self.abstain('live_segment_tangent_degenerate');return previous.copy(),dict(actor='teacher',teacher_label_valid=False,stage=self.stage,abstain_reason=self.reason)
  direction/=length;tilt=np.deg2rad(self.selected.get('pick_tilt_deg',0));down=np.array([0.,0.,-1.])*np.cos(tilt)+direction*np.sin(tilt);pinch=np.cross(direction,[0.,0.,1.]);pinch*=1. if np.dot(pinch,self.R_pick[:,1])>=0 else -1.;live_R=np.column_stack([down,pinch,np.cross(down,pinch)])
  opened=float(self.cfg['collection']['open_finger_m']);finger_goal=opened;goal=point.copy();goal_R=live_R
  if self.stage=='approach_above':goal=point+[0,0,self.cfg['insertion']['pick_lift_m']];finger_goal=float(np.mean(previous[6:]))
  elif self.stage=='open_above':goal=point+[0,0,self.cfg['insertion']['pick_lift_m']]
  elif self.stage=='approach_near':goal=point+[0,0,self.cfg['collection']['opening_standoff_m']]
  elif self.stage=='descend_open':pass
  elif self.stage=='close_live_pose':goal=None;finger_goal=0.
  elif self.stage in ['lift_live_grasp','verify_live_lift']:goal=self.lift_goal;goal_R=self.hold_R;finger_goal=0.
  else:raise RuntimeError('Unknown teacher stage '+self.stage)
  if goal is not None:
   target,pe,re=self.e['kin'].solve(goal,goal_R,q,self.e['tcp_offset'],self.e['lo'],self.e['hi'])
   if not np.isfinite(target).all() or pe>.002 or re>.20:
    self.abstain('current_live_target_IK_unreachable');return previous.copy(),dict(actor='teacher',teacher_label_valid=False,stage=self.stage,IK_position_error_m=float(pe),IK_rotation_error_rad=float(re))
   actual_pe=float(np.linalg.norm(tcp-goal));actual_re=float(np.linalg.norm(Rotation.from_matrix(goal_R@R.T).as_rotvec()));arrived=actual_pe<.002 and actual_re<.15
  else:target=self.grasp_q[:6];pe=re=0.;actual_pe=float(np.linalg.norm(tcp-self.close_tcp));actual_re=0.;arrived=False
  # These are explicit teacher-generated servo targets, not clipping/early-stopping the learner.
  # The raw executor applies the generated endpoint unchanged and logs actual velocity independently.
  arm=previous[:6]+np.clip(np.asarray(target)-previous[:6],-.015,.015)
  fingers=previous[6:]+np.clip(finger_goal-previous[6:],-.0004,.0004)
  cmd=np.r_[arm,fingers];assert np.isfinite(cmd).all()
  self.stable=self.stable+1 if arrived else 0
  if self.stage=='approach_above' and self.stable>=3:self.transition('open_above',frame)
  elif self.stage=='open_above' and arrived and np.max(abs(q[6:]-opened))<.001:self.transition('approach_near',frame)
  elif self.stage=='approach_near' and self.stable>=3:self.transition('descend_open',frame)
  elif self.stage=='descend_open' and self.stable>=3:
   self.grasp_q=q.copy();self.close_tcp=tcp.copy();self.hold_R=R.copy();self.transition('close_live_pose',frame)
  elif self.stage=='close_live_pose':
   if self.contact_streak>=24:
    self.lift_goal=tcp+[0,0,.05];self.hold_R=R.copy();self.transition('lift_live_grasp',frame)
   elif frame-self.start_frame>=180:self.abstain('no_actual_same_segment_bilateral_after_bounded_close')
  elif self.stage=='lift_live_grasp' and self.stable>=3:self.transition('verify_live_lift',frame)
  if self.held_streak>=480:self.stage='observed_same_segment_grasp_lift';self.done=True;self.reason='same_tick_same_segment_bilateral_and_segment_lift3cm_nearTCP2cm_for1s'
  # Teacher qualification has a finite observation budget. This is not a speed/penetration test gate.
  if frame-self.start_frame>=600 and not self.done:self.abstain('teacher_phase_time_budget_without_progress')
  meta=dict(actor='teacher',teacher_label_valid=not self.done or self.stage=='observed_same_segment_grasp_lift',stage=self.stage,segment_index=self.index,live_target_m=None if goal is None else np.asarray(goal).tolist(),actual_TCP_error_m=actual_pe,actual_rotation_error_rad=actual_re,IK_position_error_m=float(pe),IK_rotation_error_rad=float(re),actual_same_segment_contact_ticks=self.contact_streak,actual_held_lift_ticks=self.held_streak,teacher_command_generator='liveIK_seed_actual_q_then_declared_.015rad_and_.0004m_endpoint_increments',abstain_reason=self.reason)
  self.audit.write(json.dumps(dict(frame=frame,actual_q=q.tolist(),actual_qvel=v.tolist(),wire_pick_center=point.tolist(),tcp=tcp.tolist(),previous_endpoint=previous.tolist(),teacher_endpoint=cmd.tolist(),**meta),allow_nan=False)+'\n');self.audit.flush();return cmd,meta
 def finish(self):
  self.audit.close();value=dict(status=self.stage,reason=self.reason,handoff=self.handoff,maximum_same_segment_contact_seconds=self.max_contact/480,maximum_same_segment_held_lift_seconds=self.max_held/480,teacher_online_observed_grasp_lift=self.max_held>=480,training_eligible=False,independent_audit_required=True,full_insertion_attempted=False,original_source_trajectory_not_used_as_correction_label=True)
  (self.run/'TEACHER_QUALIFICATION_RAW_RESULT.json').write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8');return value
