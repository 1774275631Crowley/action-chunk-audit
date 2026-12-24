from pathlib import Path
import hashlib,json
import numpy as np
import torch
from native7_sanity_policy_runtime import Native7Policy as BasePolicy
from native7_streaming_bank import StreamingFeatureBank
KEY='history_embedder.weight'
def features(past_state,past_command,valid,current,lo,hi):
    past_state=np.asarray(past_state);past_command=np.asarray(past_command);valid=np.asarray(valid,bool)
    assert past_state.shape==past_command.shape==(3,7) and valid.shape==(3,)
    norm=lambda x:np.clip(2*(np.asarray(x)-lo)/(hi-lo+1e-8)-1,-1,1)
    current=norm(current);s=(norm(past_state)-current)*valid[:,None];a=(norm(past_command)-current)*valid[:,None]
    out=np.r_[s.reshape(-1),a.reshape(-1),valid.astype(float)].astype(np.float32)
    assert out.shape==(45,) and np.isfinite(out).all()
    return out
class HistoryPolicy(BasePolicy):
    def __init__(self,adapter_path,seed=42):
        checkpoint=torch.load(adapter_path,map_location='cpu',weights_only=True)
        assert checkpoint['history_contract']['input_dim']==45
        assert checkpoint['history_contract']['lags_frames']==[15,8,1]
        assert KEY in checkpoint['state_dict']
        base=dict(checkpoint)
        for key in ['state_dict','fp32_master_state_dict']:
            base[key]={n:v for n,v in checkpoint[key].items() if n!=KEY}
        base['trainable_names']=[n for n in checkpoint['trainable_names'] if n!=KEY]
        # The base loader intentionally knows nothing about the new extension.
        # Own-directory filtered checkpoint is explicit, hashed, never source mutation.
        folder=Path(adapter_path).parent
        name='base_for_history_'+hashlib.sha256(Path(adapter_path).read_bytes()).hexdigest()+'.pt'
        path=folder/name
        if not path.exists():
            tmp=folder/(name+'.tmp');torch.save(base,tmp);tmp.replace(path)
        super().__init__(path,seed)
        self.model.history_embedder=torch.nn.Linear(45,2048,bias=False).to('cuda',dtype=torch.bfloat16)
        with torch.no_grad():self.model.history_embedder.weight.copy_(checkpoint['state_dict'][KEY])
        self.history_mode=checkpoint['history_contract']['mode']
        assert self.history_mode in ['actual','masked_zero','measured_state_only']
class HistoryBank(StreamingFeatureBank):
    def __init__(self,policy,dataset_root,metadata,cpu_limit=128,gpu_limit=16):
        super().__init__(policy,dataset_root,metadata,cpu_limit,gpu_limit)
        root=Path(dataset_root);self.history={};self.hist_lookup={}
        for split,filename in [('train','training_anchors.json'),('validation','validation_anchors.json')]:
            z=np.load(root/(split+'_history_raw.npz'),allow_pickle=False)
            self.history[split]={k:z[k].copy() for k in z.files}
            anchors=json.loads((root/filename).read_text(encoding='utf-8'))
            self.hist_lookup[split]={(a['episode_id'],a['frame']):i for i,a in enumerate(anchors)}
    def get(self,index):
        c=super().get(index)
        if 'history_norm' not in c:
            m=self.metadata[index];h=self.history[m['split']];i=self.hist_lookup[m['split']][(m['episode_id'],m['frame'])]
            assert int(h['current_frame_index'][i])==m['frame']
            valid=h['valid'][i]
            assert np.all(h['history_frame_index'][i][valid]<m['frame'])
            v=features(h['past_state'][i],h['past_recorded_command'][i],valid,c['state_raw'],self.policy.state_lo,self.policy.state_hi)
            if self.policy.history_mode=='masked_zero':v[:]=0
            c['history_norm']=torch.tensor(v,dtype=torch.bfloat16,device='cuda')[None]
        return c
    def token(self,c):
        return (self.model.state_embedder(c['state_norm'])+self.model.history_embedder(c['history_norm'])).unsqueeze(1)
