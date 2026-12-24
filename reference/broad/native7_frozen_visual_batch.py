"""Candidate: batch only the frozen image encoder; keep action SGD serial.

No model or CUDA context is created on import or by collate_cpu(). Production
training is not modified. Actual feature and SGD equivalence must be qualified.
"""
import torch
import numpy as np
from native7_action_codec import encode


def collate_cpu(prepared):
    assert len(prepared) in (2,4,8)
    fields=('input_ids','attention_mask','pixel_values','image_grid_thw')
    batches=[item.batch for item in prepared]
    for batch in batches:
        assert all(key in batch and torch.is_tensor(batch[key]) and batch[key].device.type=='cpu' for key in fields)
        assert batch['input_ids'].shape[0]==batch['attention_mask'].shape[0]==1
        assert batch['image_grid_thw'].shape==(2,3),'Exactly current global+wrist RGB'
    for key in fields:
        assert len({(tuple(batch[key].shape),batch[key].dtype) for batch in batches})==1,('Unqualified heterogeneous layout',key)
    return {key:torch.cat([batch[key] for batch in batches],dim=0) for key in fields}


def original_cpu_fields(policy,sample,metadata):
    # Same expressions and intermediate NumPy precision as FeatureBank.add.
    state=sample['current_state_raw'];raw=sample['action_targets']['raw'];mode=policy.action_representation
    normalized=2*(encode(raw,state,mode)-policy.lo)/(policy.hi-policy.lo+1e-8)-1
    state_normalized=np.clip(2*(state-policy.state_lo)/(policy.state_hi-policy.state_lo+1e-8)-1,-1,1)
    return dict(metadata=metadata,raw=raw,state_raw=state,
        clean=torch.tensor(normalized,dtype=torch.bfloat16)[None],
        state_norm=torch.tensor(state_normalized,dtype=torch.bfloat16)[None],
        mask=torch.tensor(sample['action_targets']['valid_mask'])[None,:,None])


def encode_frozen_only(model,prepared):
    """Explicit GPU candidate; never runs backward or changes optimizer state."""
    from qwen_vla import split_slow_fast_embeds,extend_position_ids_for_flare
    assert not model.training
    assert all(not parameter.requires_grad for parameter in model.visual.parameters())
    assert all(not parameter.requires_grad for parameter in model.model.get_input_embeddings().parameters())
    assert not model.flare_queries.requires_grad,'Do not cache a trainable component'
    batch=collate_cpu(prepared)
    ids=batch['input_ids'].cuda();attention=batch['attention_mask'].cuda();grid=batch['image_grid_thw'].cuda()
    with torch.no_grad():
        embedded=model.prepare_inputs_embeds(input_ids=ids,pixel_values=batch['pixel_values'].cuda().to(torch.bfloat16),image_grid_thw=grid)
        result=[]
        for i in range(len(prepared)):
            one_ids=ids[i:i+1];one_attention=attention[i:i+1];one_grid=grid[i*2:(i+1)*2]
            merge=model.visual.spatial_merge_size;nt=int(one_grid[0,0]*(one_grid[0,1]//merge)*(one_grid[0,2]//merge))
            slow,fast=split_slow_fast_embeds(embedded[i:i+1],one_ids,model.image_token_id,nt)
            pos,_=model.get_rope_index(input_ids=one_ids,image_grid_thw=one_grid,attention_mask=one_attention);pos=pos[:,:,:slow.shape[1]]
            slow=torch.cat([slow,model.flare_queries.expand(1,-1,-1)],dim=1);pos=extend_position_ids_for_flare(pos,model.n_flare_tokens)
            result.append(dict(slow=slow.detach().cpu(),fast=fast.detach().cpu(),pos=pos.cpu(),attention=one_attention.cpu()))
    return result
