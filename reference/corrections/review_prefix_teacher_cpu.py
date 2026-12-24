"""Completed teacher trace only; strict same fixed-segment contact/lift proof."""
from pathlib import Path
import hashlib,json,re
import numpy as np
D=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*2**20),b''):h.update(b)
 return h.hexdigest()
def duration(mask):
 mask=np.asarray(mask,bool);v=np.diff(np.r_[False,mask,False].astype(np.int8));a=np.flatnonzero(v==1);b=np.flatnonzero(v==-1)
 if not len(a):return dict(ticks=int(mask.sum()),longest_ticks=0,longest_seconds=0.,start_tick=None,end_tick=None)
 i=int(np.argmax(b-a));return dict(ticks=int(mask.sum()),longest_ticks=int(b[i]-a[i]),longest_seconds=float((b[i]-a[i])/480),start_tick=int(a[i]+1),end_tick=int(b[i]))
def fixed(mask):return max([dict(segment=i,**duration(mask[:,i])) for i in range(48)],key=lambda x:x['longest_ticks'])
p=read(D/'TAKEOVER_PLAN.json');R=Path(p['run']);nf=int(p['prefix_frames']);nt=nf*16
diag=read(R/'diagnostic_result.json');teacher=read(R/'TEACHER_QUALIFICATION_RAW_RESULT.json');audit=read(R/'independent_diagnostic_audit.json')
rows=[json.loads(x) for x in (R/'control_trace.jsonl').read_text().splitlines()]
with np.load(p['prefix_file'],allow_pickle=False) as z:
 prefix=z['command_isaac'].copy();expectedq=z['expected_handoff_q'].copy();expectedwire=z['expected_handoff_wire'].copy()
assert len(rows)>=nf and all(r['command_owner']=='replayed_recorded_policy_prefix' for r in rows[:nf])
assert np.array_equal(np.asarray([r['command_isaac'] for r in rows[:nf]]),prefix)
assert all(not r['teacher_metadata']['teacher_label_valid'] for r in rows[:nf])
with np.load(R/'physics_trace.npz',allow_pickle=False) as z:
 tick=z['tick'].copy();wire=z['wire_position'].copy();tcp=z['tcp'].copy();initial=z['initial_wire_positions'].copy();q=z['q'].copy()
n=len(tick);assert n==len(rows)*16 and np.array_equal(tick,np.arange(1,n+1)) and len(rows)<=p['maximum_frames']
contacts=np.zeros((2,n,48),bool);nonzero=np.zeros_like(contacts);records=0
with (R/'all_contact_reports.jsonl').open(encoding='utf-8') as f:
 for line in f:
  r=json.loads(line);records+=1;path=next((s for s in r['pair'] if '/Cable/seg_' in s),None)
  if path is None:continue
  seg=int(re.search(r'/Cable/seg_(\d+)',path).group(1));t=int(r['tick']);assert 0<=t<n and 0<=seg<48
  for j,side in enumerate(['left','right']):
   if any('gripper_'+side in s for s in r['pair']):
    contacts[j,t,seg]=True;nonzero[j,t,seg]|=bool(np.any(np.asarray(r.get('raw_PhysX_report_impulses',[]))!=0))
same=contacts[0]&contacts[1];both=nonzero[0]&nonzero[1];lift=wire[:,:,2]-initial[None,:,2];near=np.linalg.norm(wire-tcp[:,None,:],axis=2)<.02
held=same&(lift>=.03)&near;heldnz=both&(lift>=.03)&near;held[:nt]=False;heldnz[:nt]=False
strict=fixed(heldnz);ordinary=fixed(held);handoff=teacher.get('handoff');livecheck=None
if handoff:
 livecheck=dict(actual_vs_saved_trace_q_max_abs=float(np.max(abs(np.asarray(handoff['actual_q'])-q[nt-1]))),
   actual_vs_saved_trace_wire_max_abs=float(np.max(abs(np.asarray(handoff['wire_centers'])-wire[nt-1]))),
   q_vs_original_source_prefix_max_abs=float(np.max(abs(q[nt-1]-expectedq))),wire_vs_original_source_prefix_max_abs=float(np.max(abs(wire[nt-1]-expectedwire))))
 assert livecheck['actual_vs_saved_trace_q_max_abs']<1e-9 and livecheck['actual_vs_saved_trace_wire_max_abs']<1e-9
requested_error=max(float(np.max(abs(np.asarray(r['desired_command_isaac'])-np.asarray(r['command_isaac'])))) for r in rows)
success=bool(diag['failure'] is None and strict['longest_ticks']>=480)
result=dict(status='completed_CPU_teacher_takeover_task_review',learned_model=False,source_prefix_checkpoint_sha256=p['prefix_checkpoint_sha256'],condition_id=p['condition_id'],actual_wire_diameter_m=.006,
 prefix_frames=nf,prefix_applied_exact=True,teacher_handoff_state_equals_continuous_physics=livecheck,requested_applied_endpoint_max_abs=requested_error,
 diagnostic=diag,teacher_raw=teacher,independent_task_audit=audit,actual_same_segment_grasp_lift1s=success,
 same_tick_same_fixed_segment_contact=fixed(same),same_fixed_segment_nonzero_contact=fixed(both),same_segment_held_lift=ordinary,both_nonzero_same_segment_held_lift=strict,
 teacher_generated_control_frames=sum(r['command_owner']=='teacher' for r in rows),candidate_teacher_label_frames=sum(bool(r['teacher_metadata'].get('teacher_label_valid')) for r in rows),
 all_contact_records=records,training_eligible=False,new_dataset_registered=False,insert_release_status='not_attempted_this_grasp_lift_teacher_qualification',video=str(R/'dual_rgb.mp4'),
 semantics='Raw simulator never stopped by speed/penetration/reference metrics. Final label review requires same fixed wire segment, both actual nonzero finger contacts, that segment>=3cm above reset and<2cm fromTCP for1continuous second afterhandoff. Teacher success is not learned-policy success or automatic training admission.',
 source_sha256={name:sha(R/name) for name in ['control_trace.jsonl','physics_trace.npz','all_contact_reports.jsonl']})
(D/'TEACHER_TAKEOVER_RESULT.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
print(json.dumps(dict(status=result['status'],actual_grasp_lift=success,prefix_frames=nf,held_lift=strict,video=result['video'])))
