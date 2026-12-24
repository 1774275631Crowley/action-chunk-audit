"""Frozen current-image embeddings on CPU; a bounded GPU LRU for training."""
import collections
import numpy as np
import torch
from PIL import Image
from native7_action_codec import encode,decode
from qwen_vla import split_slow_fast_embeds,extend_position_ids_for_flare


class FeatureBank:
    def __init__(self,policy,limit=48):
        self.policy=policy;self.model=policy.model;self.cpu=[];self.gpu=collections.OrderedDict();self.limit=limit

    def add(self,sample,metadata):
        policy,model=self.policy,self.model
        images=[Image.open(sample['model_inputs']['images'][v]).convert('RGB') for v in ['global','wrist']]
        content=[{'type':'image'},{'type':'text','text':sample['model_inputs']['instruction']},{'type':'image'}]
        text=policy.processor.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
        batch=policy.processor(text=text,images=images,return_tensors='pt',padding=False)
        ids,attention,grid=batch.input_ids.cuda(),batch.attention_mask.cuda(),batch.image_grid_thw.cuda()
        with torch.no_grad():
            embedded=model.prepare_inputs_embeds(input_ids=ids,pixel_values=batch.pixel_values.cuda().to(torch.bfloat16),image_grid_thw=grid)
            merge=model.visual.spatial_merge_size;nt=int(grid[0,0]*(grid[0,1]//merge)*(grid[0,2]//merge))
            slow,fast=split_slow_fast_embeds(embedded,ids,model.image_token_id,nt)
            pos,_=model.get_rope_index(input_ids=ids,image_grid_thw=grid,attention_mask=attention);pos=pos[:,:,:slow.shape[1]]
            slow=torch.cat([slow,model.flare_queries.expand(1,-1,-1)],dim=1);pos=extend_position_ids_for_flare(pos,model.n_flare_tokens)
        state=sample['current_state_raw'];raw=sample['action_targets']['raw'];mode=policy.action_representation
        normalized=2*(encode(raw,state,mode)-policy.lo)/(policy.hi-policy.lo+1e-8)-1
        state_normalized=np.clip(2*(state-policy.state_lo)/(policy.state_hi-policy.state_lo+1e-8)-1,-1,1)
        c=dict(metadata=metadata,slow=slow.detach().cpu(),fast=fast.detach().cpu(),pos=pos.cpu(),attention=attention.cpu(),
            raw=raw,state_raw=state,clean=torch.tensor(normalized,dtype=torch.bfloat16)[None],
            state_norm=torch.tensor(state_normalized,dtype=torch.bfloat16)[None],
            mask=torch.tensor(sample['action_targets']['valid_mask'])[None,:,None])
        self.cpu.append(c)

    def get(self,index):
        if index not in self.gpu:
            self.gpu[index]={k:v.cuda() if torch.is_tensor(v) else v for k,v in self.cpu[index].items()}
            if len(self.gpu)>self.limit:self.gpu.popitem(last=False)
        self.gpu.move_to_end(index)
        return self.gpu[index]

    def token(self,c):return self.model.state_embedder(c['state_norm']).unsqueeze(1)

    def velocity(self,index,noise,tau):
        c=self.get(index);model=self.model
        full=torch.cat([c['slow'],c['fast'],self.token(c),model.t_embedder(tau.expand(1)).unsqueeze(1),
            model.x_embedder((1-tau)*c['clean']+tau*noise)],dim=1)
        ln=c['slow'].shape[1]
        result=model.model(inputs_embeds=full,position_ids=c['pos'],attention_mask=c['attention'],use_cache=False,
            latent_indexes=torch.arange(ln,device='cuda'),action_indexes=torch.arange(ln,full.shape[1],device='cuda'),tactile_indexes=torch.arange(0,0,device='cuda'))
        return model.final_layer(result.last_hidden_state[:,-16:])

    def losses(self,index,noise,tau):
        c=self.get(index);error=(self.velocity(index,noise,tau).float()-(noise-c['clean']).float())**2
        return (error*c['mask']).sum((0,1))/c['mask'].sum()

    def predict(self,index,noise):
        c=self.get(index);model=self.model
        output=model.forward_flow_action_full(inputs_embeds=c['slow'],position_ids=c['pos'],noise=noise.clone(),
            attention_mask=c['attention'],fast_embeds=c['fast'],state_embeds=self.token(c),num_steps=10)
        internal=.5*(output.float().cpu().numpy()[0]+1)*(self.policy.hi-self.policy.lo+1e-8)+self.policy.lo
        raw=decode(internal,c['state_raw'],self.policy.action_representation)
        assert raw.shape==(16,7) and np.isfinite(raw).all()
        return raw
