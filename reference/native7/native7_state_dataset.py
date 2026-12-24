"""Explicit current-state observation contract over the audited Native7 source.

Keeps the legacy RGB-only reader unchanged. No command is substituted for a
missing measured state; external datasets without feedback need another schema.
"""
from pathlib import Path
import json
import numpy as np
from prepare_isaac_native7 import Native7Index

OBSERVATION_SCHEMA='b601.rgb2.current_measured_native7_state.notouch.v1'


class Native7StateIndex:
    def __init__(self,root,split):
        self.base=Native7Index(root,split)
        stats=json.loads((Path(root)/'statistics_train_only.json').read_text())['state']
        assert stats['fit_scope'].startswith('train split only')
        self.state_lo,self.state_hi=[np.asarray(stats[k],dtype=np.float64) for k in ['q01','q99']]
        assert self.state_lo.shape==self.state_hi.shape==(7,) and np.all(self.state_hi>self.state_lo)

    def __len__(self):return len(self.base)

    def __getitem__(self,index):
        sample=self.base[index]
        measured=np.asarray(sample['audit_only']['state_raw'],dtype=np.float64)
        if measured.shape!=(7,) or not np.isfinite(measured).all():
            raise ValueError('Measured current Native7 state is required; no action-label fallback')
        normalized=np.clip(2*(measured-self.state_lo)/(self.state_hi-self.state_lo+1e-8)-1,-1,1).astype(np.float32)
        return dict(observation_schema=OBSERVATION_SCHEMA,
            model_inputs=dict(images=sample['images'],instruction=sample['instruction'],state_normalized=normalized),
            current_state_raw=measured.copy(),
            action_targets=dict(raw=sample['action_raw'],normalized=sample['action_normalized_affine_no_clip'],
                                valid_mask=sample['action_valid_mask']),
            metadata={k:sample['audit_only'][k] for k in ['episode_id','frame_index','timestamp','split']},
            observation_order='before_action',state_source='measured trajectory.state; never trajectory.action')
