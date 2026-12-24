"""Bounded RGB8/CPU16 stream with the actual trained unclipped observation."""
import numpy as np
import torch
from native7_frozen_visual_prefetch_bank import FrozenVisualPrefetchBank
from native7_streaming_bank import StreamingFeatureBank
from sanity8_data_contract import observation
class FullBank(FrozenVisualPrefetchBank):
    def __init__(self,policy,root,metadata):
        super().__init__(policy,root,metadata,cpu_limit=128,gpu_limit=32);self.raw_past={}
    def get(self,index):
        c=StreamingFeatureBank.get(self,index)
        if not c.get('_full_unclipped_observation',False):
            m=self.metadata[index];ep=m['episode_id'];frame=m['frame']
            if ep not in self.raw_past:
                ds=self.indexes[m['split']];row=ds.base.rows[self.lookup[m['split']][ep]]
                with np.load(row['trajectory'],allow_pickle=False) as z:self.raw_past[ep]=(z['state'].copy(),z['action'].copy())
            states,actions=self.raw_past[ep];idx=frame-np.asarray([15,8,1]);valid=idx>=0
            obs=observation(c['state_raw'],states[np.maximum(idx,0)],actions[np.maximum(idx,0)],valid,self.policy.state_lo,self.policy.state_hi,'unclipped_affine')
            c['state_norm']=torch.as_tensor(obs['state_normalized'],device='cuda',dtype=torch.bfloat16)[None]
            c['history_norm']=torch.as_tensor(obs['history_normalized'],device='cuda',dtype=torch.bfloat16)[None]
            c['_full_unclipped_observation']=True
        return c
