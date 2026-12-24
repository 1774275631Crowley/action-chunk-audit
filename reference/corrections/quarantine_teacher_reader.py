"""CPU inspection of an explicit teacher-owned suffix; never data admission."""
from pathlib import Path
import json, sys
import numpy as np
W=Path('./workspace/b601_isaac_workflow');P=W/'posttraining_preparation'
sys.path[:0]=[str(W),str(P/'task_start_sanity_20261102')]
from native7_state_dataset import Native7StateIndex
from native7_action_codec import encode
from sanity8_data_contract import observation

class QuarantineTeacherIndex:
    def __init__(self,root):
        self.root=Path(root);self.native=Native7StateIndex(root,'train')
        self.manifest=json.loads((self.root/'teacher_anchor_manifest.json').read_text())
        self.frames=self.manifest['allowed_frame_indices'];self.allowed=set(self.frames)
        self.norm=json.loads((self.root/'FROZEN_A_NORMALIZATION.json').read_text())
        assert len(self.native.base.rows)==1
        self.row=self.native.base.rows[0]
        with np.load(self.row['trajectory'],allow_pickle=False) as z:
            self.action=z['action'].copy();self.state=z['state'].copy()
            self.valid_label=z['teacher_label_valid'].copy();self.owner=z['command_owner'].copy()
        assert len(self.native)==len(self.state)==self.manifest['full_context_frames']
        assert self.frames==list(range(self.row['context_only_frames'],len(self.state)))
        assert self.norm['history_contract']['mode']=='measured_state_only'
        assert self.norm['normalization_variant']=='unclipped_affine'
    def __len__(self):return len(self.frames)
    def get_frame(self,frame):
        if frame not in self.allowed:raise ValueError('Context or outside episode is not a teacher anchor')
        sample=self.native[frame];future=np.arange(frame,frame+16);inside=future<len(self.state)
        padded=np.minimum(future,len(self.state)-1)
        owned=self.valid_label[padded]&(self.owner[padded]=='teacher');valid=inside&owned
        if not valid[0] or np.any(inside&~owned):raise ValueError('Teacher ownership gap')
        assert np.array_equal(valid,sample['action_targets']['valid_mask'])
        past=frame-np.array([15,8,1]);past_valid=past>=0;past=np.maximum(past,0)
        lo,hi=[np.asarray(self.norm['state_normalization'][k]) for k in ('q01','q99')]
        obs=observation(sample['current_state_raw'],self.state[past],self.action[past],past_valid,lo,hi,'unclipped_affine')
        obs['history_normalized'][21:42]=0
        alo,ahi=[np.asarray(self.norm['normalization'][k]) for k in ('q01','q99')]
        clean=2*(encode(sample['action_targets']['raw'],sample['current_state_raw'],self.norm['action_representation'])-alo)/(ahi-alo+1e-8)-1
        sample['model_inputs']['state_normalized']=obs['state_normalized']
        sample['model_inputs']['history_normalized']=obs['history_normalized']
        sample['action_targets']['normalized']=clean;sample['action_targets']['valid_mask']=valid
        sample['candidate_only']=True;sample['training_eligible']=False
        sample['audit_only']=dict(original_context_frame=frame,history_frame_indices=past.tolist(),future_frame_indices=future[valid].tolist(),teacher_label_valid=True)
        return sample
    def __getitem__(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        return self.get_frame(self.frames[index])
