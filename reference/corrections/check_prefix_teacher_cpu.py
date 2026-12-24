"""Actual installed SciPy/kinematics, recorded handoff state only; no Isaac app."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
D=Path(__file__).resolve().parent;P=D.parent;W=P.parent
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=read(D/'TAKEOVER_PLAN.json');nf=int(p['prefix_frames'])
assert not (D/'TEACHER_STARTED.json').exists() and not (D/'CPU_PREFLIGHT.json').exists()
for path,digest in p['source_sha256'].items():assert sha(path)==digest,path
cfg=read(p['config']);params=read(D/'trial_01/parameters.json')
with np.load(p['prefix_file'],allow_pickle=False) as z:
 commands=z['command_isaac'].copy();q=z['expected_handoff_q'].copy();v=z['expected_handoff_qvel'].copy()
 wire=z['expected_handoff_wire'].copy();quat=z['expected_handoff_quaternion'].copy();initial=z['initial_wire'].copy()
assert commands.shape==(nf,8)
from teacher_kinematics import Kinematics
from takeover_teacher import Teacher
class Art:
 def get_joint_positions(self):return q.copy()
 def get_joint_velocities(self):return v.copy()
S=W/'runs/parallel4_20261028_153415_w1/source';kin=Kinematics(read(S/'kinematics_spec.json'));offset=np.asarray(cfg['robot']['grasp_scoring_tcp_offset_m'])
def pose():
 pos,R=kin.tcp(q,offset);return pos-R@offset,R
def forbidden(*a,**k):raise AssertionError('CPU review cannot reset or advance physics')
lo=np.array([-2.8,-3.14,-3.14,-1.79,-1.57,-3.14,0,0]);hi=np.array([2.8,0,0,1.69,1.57,3.14,.05,.05])
e=dict(cfg=cfg,art=Art(),kin=kin,wire_poses=lambda:(wire.copy(),quat.copy()),tool_pose=pose,tcp_offset=offset,lo=lo,hi=hi,reset=forbidden,step=forbidden)
test=D/'CPU_teacher_test';test.mkdir();teacher=Teacher(e,params,initial,p,test)
for frame in range(nf):
 cmd,meta=teacher.command(frame,commands[max(0,frame-1)])
 assert np.array_equal(cmd,commands[frame]) and not meta['teacher_label_valid']
cmd,meta=teacher.command(nf,commands[-1]);feasible=teacher.handoff is not None and not teacher.done
if feasible:
 assert meta['actor']=='teacher' and np.isfinite(cmd).all()
 assert np.max(abs(cmd[:6]-commands[-1,:6]))<=.015+1e-12 and np.max(abs(cmd[6:]-commands[-1,6:]))<=.0004+1e-12
teacher.finish()
proof=dict(status='passed_CPU_live_prefix_IK_and_scene_derivation_not_actual_recovery' if feasible else 'CPU_live_handoff_abstention_requires_root_review',
 plan_sha256=sha(D/'TAKEOVER_PLAN.json'),controller_sha256=sha(D/'takeover_controller.py'),source_derivation_sha256=sha(D/'SOURCE_DERIVATION.json'),
 CPU_host=sys.executable,SciPy_imported_from_actual_Isaac_runtime=True,prefix_frames=nf,prefix_applied_commands_exact=True,
 recorded_q=q.tolist(),recorded_qvel=v.tolist(),arm_in_existing_IK_domain=bool(np.all(q[:6]>=lo[:6]) and np.all(q[:6]<=hi[:6])),
 recorded_wire_max_lift_m=float((wire[:,2]-initial[:,2]).max()),source_wire_finger_contact_records_before_handoff=p['source_prefix_wire_finger_contact_records'],
 actual_recorded_handoff_CPU_IK_feasible=feasible,selected_segment=int(teacher.index) if feasible else None,
 feasible_plans=teacher.handoff['feasible_plans'] if feasible else 0,IK_seconds=teacher.handoff['IK_seconds'] if feasible else None,
 abstain_reason=teacher.reason,no_reset_or_step_called=True,teacher_recovery_success_not_claimed=True,simulator_started=False,models_constructed=False,training_frames_registered=0)
(D/'CPU_PREFLIGHT.json').write_text(json.dumps(proof,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
print(json.dumps(dict(status=proof['status'],directory=str(D),prefix_frames=nf,CPU_proof_sha256=sha(D/'CPU_PREFLIGHT.json'),feasible=feasible,abstain_reason=teacher.reason)))
