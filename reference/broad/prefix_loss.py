"""Weighted valid-timestep flow objective; forecast targets remain supervised."""
import torch


def temporal_mse(prediction, noise, clean, mask, prefix_weight=3.0):
    assert prediction.shape[1:] == (16, 7) and mask.shape[1:] == (16, 1)
    error = (prediction.float() - (noise - clean).float()) ** 2
    weight = torch.ones((1, 16, 1), device=mask.device, dtype=torch.float32)
    weight[:, :4] = prefix_weight
    weighted_mask = mask.to(torch.float32) * weight
    denominator = weighted_mask.sum(dim=1)
    if not bool((denominator > 0).all()):
        raise ValueError('An anchor has no valid weighted target frame')
    return (error * weighted_mask).sum(dim=1) / denominator


def losses(bank, indices, noise, tau, prefix_weight=3.0):
    from native7_batched_candidate import velocity
    prediction, batch = velocity(bank, indices, noise, tau)
    return temporal_mse(prediction, noise, batch['clean'], batch['mask'], prefix_weight)
