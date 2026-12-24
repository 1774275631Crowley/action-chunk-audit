"""Shared CPU lineage hash and scalar TRAIN-fit probes for masked continuation."""
from pathlib import Path
import hashlib,json


def checkpoint_semantic(checkpoint):
    import torch
    by_name={}
    names=checkpoint['trainable_names']
    for group in checkpoint['optimizer']['param_groups']:
        selected=[n for n in names if ('.lora_' in n)==(group['group_name']=='action_lora')]
        assert len(selected)==len(group['params'])
        by_name.update(zip(selected,group['params']))
    h=hashlib.sha256()
    for name in sorted(names):
        state=checkpoint['optimizer']['state'][by_name[name]]
        for tag,t in [('model',checkpoint['state_dict'][name]),('master',checkpoint['fp32_master_state_dict'][name])]+[(k,v) for k,v in sorted(state.items()) if torch.is_tensor(v)]:
            h.update((tag+name).encode());h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    h.update(json.dumps([{k:v for k,v in g.items() if k!='params'} for g in checkpoint['optimizer']['param_groups']],sort_keys=True).encode())
    return h.hexdigest()


def multiplier(local,plan):
    return 1+(plan['max_LR_multiplier']-1)*min((local+1)/plan['LR_ramp_updates'],1.)


def parent_function_probe(policy,plan,root):
    import numpy as np,torch
    from history_factor_bank import HistoryFactorBank
    meta=json.loads(Path(plan['fit_metadata']).read_text());bank=HistoryFactorBank(policy,root,meta)
    outputs=[];ids=list(range(8))+list(range(192,200))
    try:
        with torch.no_grad():
            for group in [list(range(8)),list(range(192,200))]:
                bank.end_epoch_inputs();bank.begin_train_update(group)
                for i in group:
                    noise=torch.randn((1,16,7),device='cuda',dtype=torch.bfloat16,generator=torch.Generator(device='cuda').manual_seed(2026110314+i))
                    outputs.append(bank.predict(i,noise))
        with np.load(plan['parent_scalar_fit_predictions'],allow_pickle=False) as z:
            expected=z['prediction'][ids]
        result=np.asarray(outputs)
        assert np.array_equal(result,expected),float(np.max(np.abs(result-expected)))
        return dict(exact=True,actual_GPU_cases=16,parent_checkpoint_sha256=plan['parent_checkpoint_sha256'],max_abs_error=0.,case_indices=ids,scope='Own parent scalar-actor reference outputs reused; no new full baseline evaluation')
    finally:bank.end_epoch_inputs()


def scalar_train_fit(policy,plan,root,folder):
    import numpy as np,torch
    from history_factor_bank import HistoryFactorBank
    metadata=json.loads(Path(plan['fit_metadata']).read_text());bank=HistoryFactorBank(policy,root,metadata)
    p=[];t=[];v=[];s=[]
    try:
        with torch.no_grad():
            for start in range(0,len(metadata),8):
                group=list(range(start,min(start+8,len(metadata))))
                if len(group)==8:bank.begin_train_update(group)
                else:bank.end_epoch_inputs()
                for i in group:
                    noise=torch.randn((1,16,7),device='cuda',dtype=torch.bfloat16,generator=torch.Generator(device='cuda').manual_seed(2026110314+i))
                    p.append(bank.predict(i,noise));c=bank.get(i)
                    assert not torch.count_nonzero(c['history_norm'][:,21:42])
                    if policy.history_mode=='masked_zero': assert not torch.count_nonzero(c['history_norm'])
                    t.append(c['raw']);v.append(c['mask'][0,:,0].cpu().numpy());s.append(c['state_raw'])
        p,t,v,s=map(np.asarray,[p,t,v,s]);assert np.isfinite(p).all()
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(folder/'predictions.npz',prediction=p,truth=t,valid=v,current_state=s)
        (folder/'selection.json').write_text(json.dumps(metadata),encoding='utf-8')
        cases=[]
        for i,m in enumerate(metadata):
            mask=v[i,:4];err=(p[i,:4,:6]-t[i,:4,:6])[mask];hold=(t[i,:4,:6]-s[i,None,:6])[mask]
            cases.append(dict(first4_joint_RMSE_rad=float(np.sqrt(np.mean(err**2))),hold_first4_RMSE_rad=float(np.sqrt(np.mean(hold**2))),
                              gripper_command_MAE_mm=float(np.abs(p[i,v[i],6]-t[i,v[i],6]).mean()*7),
                              exact_seen=m['exact_current_observation_seen'],phase=m['phase_for_reporting_only'],groups=m['review_groups']))
        groups={}
        for name in ['all','exact_seen','same30005_startup','open_or_descend','grasp_or_verify','lift']:
            indexes=[i for i,c in enumerate(cases) if name=='all' or
                     (name=='exact_seen' and c['exact_seen']) or name in c['groups'] or
                     (name=='open_or_descend' and c['phase'] in ['open_near_wire','descend_open']) or
                     (name=='grasp_or_verify' and c['phase'] in ['grasp','verify_grasp','near_wire_closed']) or
                     (name=='lift' and c['phase']=='lift')]
            if not indexes:continue
            groups[name]=dict(cases=len(indexes),mean_first4_joint_RMSE_rad=float(np.mean([cases[i]['first4_joint_RMSE_rad'] for i in indexes])),
                              mean_hold_first4_RMSE_rad=float(np.mean([cases[i]['hold_first4_RMSE_rad'] for i in indexes])),
                              mean_gripper_command_MAE_mm=float(np.mean([cases[i]['gripper_command_MAE_mm'] for i in indexes])))
        (folder/'metrics.json').write_text(json.dumps(dict(groups=groups,scope='Scalar actorTRAINfit; actual case count in selection metadata; no gradient updates in evaluation; not physical success'),indent=2),encoding='utf-8')
        return groups
    finally:bank.end_epoch_inputs()
