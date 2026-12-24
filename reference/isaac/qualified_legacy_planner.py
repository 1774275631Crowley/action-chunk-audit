"""Strict proof matching for production using the original 40mm-clearance planner."""
import json
from pathlib import Path
def validate(cfg):
    ins=cfg['insertion'];proofs=ins.get('legacy_planner_production_proofs')
    if cfg['dataset_collection'].get('qualification_only') or not proofs:return
    assert set(proofs)=={'arc'} and not ins.get('near_end_geometry_gate',False)
    assert ins.get('maximum_grasp_arclength_m',1)<=.1 and ins['minimum_tcp_front_clearance_m']>=.04
    proof=Path(proofs['arc']);audit=json.loads(proof.read_text());entry=json.loads((proof.parent/'result.json').read_text())
    assert entry['qualification_only'] and entry['success'] and entry['shape_family']=='arc'
    assert all(audit.get(k) is True for k in ['passed','full_task_verified','synchronization_verified','images_verified'])
    old=json.loads((proof.parents[3]/'config.json').read_text())
    for section in ['simulation','robot','hole','cameras','randomization','board','collection']:
        assert cfg[section]==old[section], 'Unqualified legacy '+section
    assert {k:v for k,v in cfg['cable'].items() if k!='material_status'}=={k:v for k,v in old['cable'].items() if k!='material_status'}, 'Unqualified cable'
    ignored={'seeds','legacy_planner_production_proofs'}
    assert {k:v for k,v in ins.items() if k not in ignored}=={k:v for k,v in old['insertion'].items() if k not in ignored}, 'Unqualified legacy controller'
    assert float(cfg['dataset_collection']['material_EI_multiplier'])==float(old['dataset_collection']['material_EI_multiplier']), 'Unqualified material'


def validate_release_separation(cfg):
    """Legacy40mm gate remains; new perpendicular exit must first be excluded qualification."""
    import copy
    ins=cfg['insertion']
    assert ins.get('legacy_release_separation_qualification') is True
    assert ins['minimum_tcp_front_clearance_m']>=.04 and ins.get('maximum_grasp_arclength_m',1)<=.1
    assert set(ins.get('release_separation_by_shape',{}))=={'arc'}
    assert ins.get('legacy_planner_production_proofs'), 'Missing baseline qualification proof'
    if cfg['dataset_collection'].get('qualification_only'):
        baseline=copy.deepcopy(cfg);baseline['dataset_collection']['qualification_only']=False
        baseline['insertion'].pop('legacy_release_separation_qualification')
        baseline['insertion'].pop('release_separation_by_shape')
        validate(baseline)
    else:
        validate(cfg)
