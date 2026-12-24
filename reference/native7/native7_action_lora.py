"""Explicit rank-eight adapters restricted to the final eight action experts."""
import torch
from torch import nn
from torch.nn import functional as F


class ActionLoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        assert isinstance(base, nn.Linear)
        self.base = base.requires_grad_(False)
        self.rank, self.alpha = rank, alpha
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.normal_(self.lora_A, std=.02)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * (self.alpha / self.rank)


def attach_action_lora(model, config=None):
    config = config or dict(rank=8, alpha=16, last_layers=8)
    assert config == dict(rank=8, alpha=16, last_layers=8), 'Only this audited attachment plan is supported'
    layers = model.model.layers
    targets = []
    for index in range(len(layers) - 8, len(layers)):
        for name in ['self_attn.q_proj_action', 'self_attn.k_proj_action',
                     'self_attn.v_proj_action', 'self_attn.o_proj_action',
                     'mlp_action.gate_proj', 'mlp_action.up_proj', 'mlp_action.down_proj']:
            parent = layers[index]
            parts = name.split('.')
            for part in parts[:-1]:
                parent = getattr(parent, part)
            base = getattr(parent, parts[-1])
            assert isinstance(base, nn.Linear), 'Refuse duplicate LoRA attachment'
            wrapped = ActionLoRALinear(base, rank=8, alpha=16)
            setattr(parent, parts[-1], wrapped)
            targets.append('model.layers.' + str(index) + '.' + name)
    assert len(targets) == 56
    return dict(**config, targets=targets)
