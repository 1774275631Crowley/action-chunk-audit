"""Isolated history serving candidate. GPU equivalence is NOT qualified yet.
Caller observes current measured state, predicts, then records the actual applied
command after executor limits/queueing. This module never records predicted chunks.
"""
import sys
from pathlib import Path
import numpy as np
W=Path('./workspace/b601_isaac_workflow')
# Frozen training implementation is imported read-only, never edited.
H=W/'posttraining_preparation/history_multi_epoch_20261031'
for path in [str(H),str(W),'./workspace/T-Rex']:
 if path not in sys.path:sys.path.insert(0,path)
from native7_sanity_history_components import HistoryPolicy
from sanity8_data_contract import observation
def features(past_state,past_command,valid,current,lo,hi):
 return observation(current,past_state,past_command,valid,lo,hi,'unclipped_affine')['history_normalized']
class HistoryTokenInjection:
 def __init__(self,policy,vector):self.policy=policy;self.vector=vector;self.calls=0
 def __enter__(self):
  if getattr(self.policy,'_online_history_active',False):raise RuntimeError('Concurrent history prediction is unsupported')
  self.policy._online_history_active=True
  def add(module,args,output):
   self.calls+=1
   if self.calls!=1:raise RuntimeError('Unexpected repeated current-state encoding')
   return output+self.policy.model.history_embedder(self.vector)
  self.handle=self.policy.model.state_embedder.register_forward_hook(add);return self
 def __exit__(self,typ,value,tb):
  self.handle.remove();self.policy._online_history_active=False
  if typ is None and self.calls!=1:raise RuntimeError('History was not consumed exactly once')
class OnlineHistoryPolicy(HistoryPolicy):
 def predict(self,images,noise=None,*,state_raw,history):
  import torch
  state=np.asarray(state_raw,dtype=float)
  assert history is not None and history.current is not None,'Explicit current history buffer required'
  assert state.shape==(7,) and np.array_equal(state,history.current[2]),'History/current measured state mismatch'
  assert self.state_input_mode=='actual','Online actual-state contract required'
  ps,pc,valid=history.tensors();v=features(ps.astype(np.float32),pc.astype(np.float32),valid,state,self.state_lo,self.state_hi)
  if self.history_mode=='masked_zero':v[:]=0
  elif self.history_mode=='measured_state_only':v[21:42]=0
  weight=self.model.history_embedder.weight;vector=torch.as_tensor(v,device=weight.device,dtype=weight.dtype)[None]
  with HistoryTokenInjection(self,vector):result=super().predict(images,noise,state_raw=state)
  self.last_diagnostics.update(history_consumed=True,history_valid_mask=valid.tolist(),history_mode=self.history_mode,history_frame=int(history.current[0]))
  return result
 __call__=predict
