"""Candidate only: detach inputs of exclusively frozen latent expert modules.
Requires causal latent-prefix routing and action-only loss. Never use for latent
auxiliary loss or trainable visual/latent parameters. Existing hooks retained.
"""
def install(backbone):
    import torch
    selected=[]
    for layer in backbone.layers:
        selected.extend([layer.input_layernorm,layer.post_attention_layernorm,layer.self_attn.o_proj])
    selected.append(backbone.norm)
    assert all(not p.requires_grad for module in selected for p in module.parameters())
    def detach(module,args):
        assert len(args)==1 and torch.is_tensor(args[0])
        return (args[0].detach(),)
    before=sum(len(m._forward_pre_hooks) for m in backbone.modules())
    handles=[module.register_forward_pre_hook(detach) for module in selected]
    assert sum(len(m._forward_pre_hooks) for m in backbone.modules())==before+len(handles)
    return handles
