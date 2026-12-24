"""Adapt T-Rex's original optional state encoder to seven current coordinates.

The inspected midtrain checkpoint has use_robot_state=0 and no state weights.
This reinstates its native architecture with explicit fresh initialization;
it does not claim to restore trained proprioception parameters.
"""
import torch
from torch import nn
from qwen_vla.diffusion import ActionEmbedder

CONFIG = dict(encoder_type='T-Rex.ActionEmbedder', input_dim=7, hidden_dim=2048,
              output_dim=2048, activation='GELU_approximate_tanh', initialization='Xavier_uniform_zero_bias',
              initialization_seed=31415, pretrained_state_weights_available=False)


def attach_state_adapter(model, config=None):
    assert config is None or config == CONFIG
    assert not hasattr(model, 'state_embedder'), 'Refuse duplicate native state encoder'
    assert model.config.hidden_size == 2048
    torch.manual_seed(CONFIG['initialization_seed'])
    parameter = next(model.parameters())
    encoder = ActionEmbedder(7, 2048)
    for module in encoder.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    model.state_embedder = encoder.to(device=parameter.device, dtype=parameter.dtype)
    model.use_robot_state = True
    return dict(CONFIG)
