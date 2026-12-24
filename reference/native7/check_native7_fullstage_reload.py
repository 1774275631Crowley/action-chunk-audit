"""Fresh-process strict reload of both frozen full-stage loss branches."""
from pathlib import Path
import datetime
import json
import sys

W = Path('./workspace/b601_isaac_workflow')
sys.path[:0] = [str(W), './workspace/T-Rex']
from native7_run_guard import require_exclusive_model_run
require_exclusive_model_run()
import numpy as np
import torch
from PIL import Image
from native7_policy_runtime import Native7Policy
from native7_state_dataset import Native7StateIndex
from native7_action_codec import check_roundtrip

root = Path(sys.argv[1])
assert json.loads((root/'report.json').read_text())['status'] == 'complete'
metadata = json.loads((root/'sample_selection.json').read_text())
# Fixed phase choices, independent of prediction errors and validation scores.
sample_ids = [next(i for i, m in enumerate(metadata)
    if m['split'] == split and m['phase_for_selection_only'] == phase)
    for split, phase in [('train', 'closed_approach'), ('validation', 'insert')]]
indices = {s: Native7StateIndex(W/'posttraining_preparation/native7_20261030_v2', s)
           for s in ['train', 'validation']}
samples = {}
for i in sample_ids:
    m = metadata[i]; index = indices[m['split']]
    ri = next(j for j, r in enumerate(index.base.rows) if r['episode_id'] == m['episode_id'])
    sample = index[(index.base.ends[ri-1] if ri else 0)+m['frame']]
    images = {v: np.asarray(Image.open(sample['model_inputs']['images'][v]).convert('RGB'))
              for v in ['global', 'wrist']}
    state = np.asarray(sample['current_state_raw'], dtype=np.float64)
    samples[i] = (images, state)
noises = np.load(root/'evaluation_noises.npy')
assert check_roundtrip()
policy = Native7Policy(root/'uniform_channels/adapter.pt')
results = {}
for branch in ['uniform_channels', 'gripper_weight3']:
    adapter = torch.load(root/branch/'adapter.pt', map_location='cpu', weights_only=True)
    named = dict(policy.model.named_parameters())
    assert set(adapter['state_dict']) == set(adapter['trainable_names'])
    assert all(n in named for n in adapter['trainable_names'])
    with torch.no_grad():
        for n, p in adapter['state_dict'].items():
            assert p.shape == named[n].shape and torch.isfinite(p).all()
            named[n].copy_(p.to(named[n].device))
    policy.lo, policy.hi = [np.asarray(adapter['normalization'][k]) for k in ['q01', 'q99']]
    policy.state_lo, policy.state_hi = [np.asarray(adapter['state_normalization'][k]) for k in ['q01', 'q99']]
    policy.state_input_mode = adapter['state_input_mode']
    policy.action_representation = adapter['action_representation']
    cases = []
    with np.load(root/(branch+'_after')/'decoded_chunks.npz') as expected:
        for i in sample_ids:
            images, state = samples[i]
            noise = torch.as_tensor(noises[i:i+1], device='cuda', dtype=torch.bfloat16)
            prediction = policy.predict(images, noise=noise, state_raw=state)
            error = float(np.abs(prediction-expected['predicted_action_raw'][i, 0]).max())
            assert error == 0., (branch, i, error)
            cases.append(dict(sample_id=i, split=metadata[i]['split'],
                phase=metadata[i]['phase_for_selection_only'], raw_max_abs_error=error,
                shape=list(prediction.shape)))
    rejected = 0
    for bad in [None, np.zeros(8), np.full(7, np.nan)]:
        try:
            policy.predict(images, noise=noise, state_raw=bad)
        except (AssertionError, ValueError):
            rejected += 1
        else:
            raise AssertionError('Malformed state accepted')
    assert rejected == 3
    results[branch] = dict(cases=cases, malformed_states_rejected=rejected,
                          representation=policy.action_representation)
    del adapter
assert not policy.active_tactile_calls
report = dict(status='passed', completed_at=datetime.datetime.now().isoformat(),
    cases=results, action_output_dim=7, codec_roundtrip_passed=True,
    active_tactile_calls=0, task_success_evaluated=False)
(root/'fresh_fullstage_reload.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print('FULLSTAGE_FRESH_RELOAD', json.dumps(report), flush=True)
