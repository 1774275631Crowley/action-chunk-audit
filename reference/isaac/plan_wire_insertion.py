"""Offline IK feasibility on a frozen sampled geometry; not task success."""
from pathlib import Path
import sys,json
W=Path(__file__).resolve().parent;sys.path.insert(0,str(W/'.deps'))
import numpy as np
from task_kinematics import Kinematics,rotation
from wire_insertion_math import pick_candidates
cfg=json.loads((W/'scene_wire_insertion_v7.json').read_text());params=json.loads((W/'insertion_diagnostics/arc_parameters.json').read_text())
if cfg['insertion'].get('diagnostic_required_depth_m') is not None:params['required_depth_m']=cfg['insertion']['diagnostic_required_depth_m']
kin=Kinematics(json.loads((W/'kinematics_spec.json').read_text()));centers=np.array(params['centers']);matrices=np.array([rotation(q) for q in params['quats']])
lo=np.array([-2.8,-3.14,-3.14,-1.79,-1.57,-3.14,0,0]);hi=np.array([2.8,0,0,1.69,1.57,3.14,.05,.05])
found,rejected=pick_candidates(kin,params,centers,matrices,cfg,lo,hi)
result={'scope':'offline reachability only; no collision or grasp qualification','seed':params['seed'],'feasible_plans':found,'rejected':rejected}
(W/'insertion_diagnostics/arc_ik_plans.json').write_text(json.dumps(result,indent=2));print('FEASIBLE',len(found),'REJECTED',len(rejected));print(json.dumps(found[:2],indent=2))
