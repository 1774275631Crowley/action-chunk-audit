"""Isolated microbatch candidate. Original production sources stay unchanged."""
import numpy as np
import torch
from native7_action_codec import decode


def pack(bank, indices):
    assert indices
    values = [bank.get(i) for i in indices]
    for key in ['slow', 'fast', 'pos', 'attention', 'clean', 'state_norm', 'history_norm', 'mask']:
        if any(key not in value for value in values):
            raise ValueError('Missing current/history feature: ' + key)
        shapes = [tuple(value[key].shape) for value in values]
        if len(set(shapes)) != 1:
            raise ValueError('Use a compatible-shape microbatch: ' + key + ' ' + repr(shapes))
    assert all(value['pos'].ndim == 3 and value['pos'].shape[1] == 1 for value in values)
    batch = {key: torch.cat([v[key] for v in values], dim=1 if key == 'pos' else 0)
             for key in ['slow', 'fast', 'pos', 'attention', 'clean', 'state_norm', 'history_norm', 'mask']}
    batch['values'] = values
    return batch


def state_token(model, batch):
    return (model.state_embedder(batch['state_norm']) + model.history_embedder(batch['history_norm'])).unsqueeze(1)


def velocity(bank, indices, noise, tau):
    batch = pack(bank, indices)
    model = bank.model
    size = len(indices)
    assert noise.shape == (size, 16, 7) and tau.numel() == size
    tau = tau.reshape(size)
    scale = tau[:, None, None]
    full = torch.cat([batch['slow'], batch['fast'], state_token(model, batch),
        model.t_embedder(tau).unsqueeze(1), model.x_embedder((1-scale)*batch['clean']+scale*noise)], dim=1)
    length = batch['slow'].shape[1]
    result = model.model(inputs_embeds=full, position_ids=batch['pos'], attention_mask=batch['attention'],
        use_cache=False, latent_indexes=torch.arange(length, device=full.device),
        action_indexes=torch.arange(length, full.shape[1], device=full.device),
        tactile_indexes=torch.arange(0, 0, device=full.device))
    return model.final_layer(result.last_hidden_state[:, -16:]), batch


def losses(bank, indices, noise, tau):
    prediction, batch = velocity(bank, indices, noise, tau)
    error = (prediction.float() - (noise-batch['clean']).float())**2
    denominator = batch['mask'].sum(dim=1)
    if not bool((denominator > 0).all()):
        raise ValueError('An anchor has no valid target frame')
    # Normalize each anchor independently; global valid-frame normalization
    # would silently alter the objective for padded episode tails.
    return (error*batch['mask']).sum(dim=1) / denominator


def check_all_gradients(parameters, bulk=False):
    for name, parameter in parameters.items():
        if parameter.grad is None:
            raise RuntimeError('Missing gradient: ' + name)
    if bulk:
        finite = torch.isfinite(torch.cat([p.grad.detach().reshape(-1) for p in parameters.values()])).all()
        if bool(finite):
            return
    else:
        if all(bool(torch.isfinite(p.grad).all()) for p in parameters.values()):
            return
    bad = [name for name, p in parameters.items() if not bool(torch.isfinite(p.grad).all())]
    raise RuntimeError('Non-finite gradients: ' + repr(bad))


def predict(bank, indices, noise):
    batch = pack(bank, indices)
    policy, model = bank.policy, bank.model
    assert noise.shape == (len(indices), 16, 7)
    output = model.forward_flow_action_full(inputs_embeds=batch['slow'], position_ids=batch['pos'],
        noise=noise.clone(), attention_mask=batch['attention'], fast_embeds=batch['fast'],
        state_embeds=state_token(model, batch), num_steps=10)
    internal = .5*(output.float().cpu().numpy()+1)*(policy.hi-policy.lo+1e-8)+policy.lo
    raw = np.array([decode(internal[i], value['state_raw'], policy.action_representation)
                    for i, value in enumerate(batch['values'])])
    assert raw.shape == (len(indices), 16, 7) and np.isfinite(raw).all()
    return raw
