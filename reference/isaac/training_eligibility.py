"""User-approved training selection, separate from immutable physical audits."""
import json
from pathlib import Path


def grasp_arclength(params, diagnostic):
    k=int(diagnostic['grasp_segment_index']);lengths=params['lengths']
    return float(lengths[k]/2+(sum(lengths[k+1:]) if diagnostic['end'] else sum(lengths[:k])))


def apply_policy(capture, diagnostic, params):
    path=Path(__file__).parent/'TRAINING_DATA_POLICY.json'
    if not path.exists():return capture
    policy=json.loads(path.read_text(encoding='utf-8'))
    if 'grasp_segment_index' not in diagnostic:return capture
    distance=grasp_arclength(params,diagnostic)
    capture['grasp_arclength_from_end_m']=distance
    capture['training_data_policy_id']=policy['policy_id']
    if distance>policy['maximum_grasp_arclength_m']+1e-12:
        capture.update(training_eligible=False,candidate_for_training=False,
            training_exclusion_reason='user policy: grasp arclength from selected endpoint exceeds 10cm',
            data_policy_exclusion=True)
    return capture


def material_selected(result):
    policy=json.loads((Path(__file__).parent/"TRAINING_DATA_POLICY.json").read_text(encoding="utf-8"))
    ratio=float(result.get("material_EI_multiplier",1.0))
    return all(abs(ratio-float(v))>1e-9 for v in policy.get("excluded_material_EI_multipliers",[]))
