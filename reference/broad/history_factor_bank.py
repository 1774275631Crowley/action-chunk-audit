"""History-only factor for a future matched experiment; no running source edits.

The current FullBank bypasses HistoryBank.get, so setting history_mode in a
checkpoint alone does not mask its training features. Apply the factor after
FullBank has built the same unclipped current-state and strictly past inputs.
"""
import copy

import torch
from full_streaming_bank import FullBank


def apply_history_factor(features, mode):
    if mode not in ("actual", "masked_zero", "measured_state_only"):
        raise ValueError(mode)
    history = features["history_norm"]
    if not torch.is_tensor(history) or history.ndim != 2 or history.shape[-1] != 45:
        raise ValueError("Expected a batch of 45-dimensional history features")
    if mode == "actual":
        return features
    # Never zero the parent bank's cached tensor in place. In particular, the
    # current-state and image features must remain identical in both branches.
    result = dict(features)
    if mode == "measured_state_only":
        result["history_norm"] = history.clone()
        result["history_norm"][:, 21:42] = 0
    else:
        result["history_norm"] = torch.zeros_like(history)
    return result


class HistoryFactorBank(FullBank):
    def get(self, index):
        return apply_history_factor(super().get(index), self.policy.history_mode)


def fresh_history_initialization(source, mode, boundary_lr=1e-5, action_lr=3e-6):
    """Keep the common forward/master weights but explicitly start fresh Adam.

    The old zero-history initial adapter has top-level optimizer_steps=0 but
    contains its 7168-step parent's Adam moments. Do not load those moments in
    an experiment whose declared contract says fresh Adam.
    """
    if mode not in ("actual", "masked_zero", "measured_state_only"):
        raise ValueError(mode)
    names = source["trainable_names"]
    if len(names) != len(set(names)) or "history_embedder.weight" not in names:
        raise ValueError("History parameter must be present exactly once")
    if torch.count_nonzero(source["state_dict"]["history_embedder.weight"]).item():
        raise ValueError("Matched experiment requires zero initial history weights")
    groups = []
    cursor = 0
    for label, lr, selected in (
        ("boundary_state", boundary_lr, [n for n in names if ".lora_" not in n]),
        ("action_lora", action_lr, [n for n in names if ".lora_" in n]),
    ):
        groups.append(dict(params=list(range(cursor, cursor + len(selected))),
                           lr=lr, initial_lr=lr, group_name=label,
                           betas=(.9, .999), eps=1e-8, weight_decay=.01,
                           amsgrad=False, maximize=False, foreach=None,
                           capturable=False, differentiable=False, fused=None,
                           decoupled_weight_decay=True))
        cursor += len(selected)
    result = dict(source)
    result["history_contract"] = dict(source["history_contract"], mode=mode)
    result["optimizer"] = {"state": {}, "param_groups": copy.deepcopy(groups)}
    result["initialization_lineage"] = {
        "source_forward_optimizer_steps_metadata": source.get("optimizer_steps"),
        "source_Adam_step_counts": sorted({int(v["step"]) for v in source["optimizer"]["state"].values()}),
        "weights_previously_trained_no_history_updates": 7168,
        "new_experiment_updates": 0,
        "Adam_policy": "fresh_for_both_history_branches",
    }
    result["optimizer_steps"] = 0
    result["trial_updates"] = 0
    result["state_normalization_mode"] = "affine_q01q99_unclipped"
    result["normalization_variant"] = "unclipped_affine"
    return result
