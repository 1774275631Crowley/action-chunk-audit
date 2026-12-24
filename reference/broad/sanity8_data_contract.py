"""CPU data contract for an isolated eight-episode normalization experiment.

This prepares shared sampling and observation inputs; it never loads a model or
starts training. Phase labels select samples and never enter model inputs.
"""
from pathlib import Path
import ast
import collections
import datetime
import hashlib
import json
import sys

import numpy as np

W = Path('./workspace/b601_isaac_workflow')
P = W / 'posttraining_preparation'
ROOT = P / 'history_multi_epoch_20261031'
AUDIT = P / 'systematic_posttraining_audit_20261102'
D = Path(__file__).resolve().parent
LAGS = np.asarray([15, 8, 1], dtype=np.int64)
MODES = ('legacy_clipped', 'unclipped_affine')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize(values, lo, hi, mode):
    if mode not in MODES:
        raise ValueError(mode)
    values = 2 * (np.asarray(values, dtype=np.float64) - lo) / (hi - lo + 1e-8) - 1
    return np.clip(values, -1, 1) if mode == MODES[0] else values


def observation(current, past_state, past_command, valid, lo, hi, mode):
    """Identical affine statistics in both branches; only hard clipping differs."""
    valid = np.asarray(valid, dtype=bool)
    current_norm = normalize(current, lo, hi, mode)
    past_s = (normalize(past_state, lo, hi, mode) - current_norm) * valid[:, None]
    past_a = (normalize(past_command, lo, hi, mode) - current_norm) * valid[:, None]
    history = np.r_[past_s.reshape(-1), past_a.reshape(-1), valid.astype(float)].astype(np.float32)
    return {'state_normalized': current_norm.astype(np.float32),
            'history_normalized': history}


def shared_schedule(pool, updates=2048, seed=2026110215):
    """Eight reset anchors plus 24 phase-balanced anchors per update, then mix."""
    rng = np.random.default_rng(seed)
    resets = [i for i, x in enumerate(pool) if x['frame'] == 0]
    if len(resets) != 8 or len({pool[i]['episode_id'] for i in resets}) != 8:
        raise ValueError('Expected one reset anchor for each reviewed TRAIN episode')
    groups = {}
    for i, row in enumerate(pool):
        if row['frame']:
            phase = row['phase_for_selection_only']
            groups.setdefault(phase, {}).setdefault(row['episode_id'], []).append(i)
    phases = sorted(groups)
    phase_order = rng.permutation(phases).tolist()
    cursor = 0
    result = []
    for _ in range(updates):
        batch = list(resets)
        for _ in range(24):
            phase = phase_order[cursor % len(phase_order)]
            cursor += 1
            episodes = sorted(groups[phase])
            ep = episodes[int(rng.integers(len(episodes)))]
            choices = groups[phase][ep]
            batch.append(choices[int(rng.integers(len(choices)))])
        result.append(rng.permutation(batch))
    return np.asarray(result, dtype=np.int32)


def prepare():
    marker = D / 'DATA_CONTRACT_PREPARED.json'
    if marker.exists():
        raise FileExistsError('Data contract already prepared; preserve it')
    episodes = read(AUDIT / 'SANITY8_CANDIDATE_SELECTION.json')['episodes']
    selected = {e['episode_id']: e for e in episodes}
    metadata = [x for x in read(ROOT / 'training_anchors.json') if x['episode_id'] in selected]
    if len(selected) != 8 or any(x['split'] != 'train' for x in metadata):
        raise ValueError('Only the eight reviewed TRAIN episodes are eligible')
    val_ids = {x['episode_id'] for x in read(ROOT / 'validation_anchors.json')}
    assert not set(selected) & val_ids
    stats = read(ROOT / 'statistics_train_only.json')['state']
    lo, hi = [np.asarray(stats[k], dtype=np.float64) for k in ('q01', 'q99')]
    assert np.all(hi > lo) and stats['fit_scope'].startswith('train split only')

    # Execute only the existing CPU feature function, without importing its
    # policy module or torch. This compares against the production expression.
    source = P / 'short_history_controlled_20261031/native7_history_components.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'features')
    env = {'np': np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), env)
    legacy_features = env['features']
    arrays = {}
    for ep, row in selected.items():
        with np.load(row['trajectory'], allow_pickle=False) as z:
            arrays[ep] = {'state': z['state'].copy(), 'action': z['action'].copy()}

    legacy_exact = True
    no_future = True
    max_unclipped_state = 0.0
    max_unclipped_history = 0.0
    reset_legacy, reset_affine = [], []
    valid_counts = collections.Counter()
    labels = set()
    for row in metadata:
        ep, frame = row['episode_id'], row['frame']
        state, action = arrays[ep]['state'], arrays[ep]['action']
        indexes = frame - LAGS
        valid = indexes >= 0
        past_s = state[np.maximum(indexes, 0)]
        past_a = action[np.maximum(indexes, 0)]
        no_future &= bool(np.all(indexes[valid] < frame))
        a = observation(state[frame], past_s, past_a, valid, lo, hi, MODES[0])
        b = observation(state[frame], past_s, past_a, valid, lo, hi, MODES[1])
        legacy_exact &= np.array_equal(a['history_normalized'], legacy_features(
            past_s, past_a, valid, state[frame], lo, hi))
        legacy_exact &= np.array_equal(a['state_normalized'], np.clip(
            2 * (state[frame].astype(np.float64) - lo) / (hi - lo + 1e-8) - 1, -1, 1).astype(np.float32))
        for obs in (a, b):
            assert np.isfinite(obs['state_normalized']).all() and np.isfinite(obs['history_normalized']).all()
            h = obs['history_normalized']
            assert h.shape == (45,) and np.array_equal(h[-3:], valid.astype(np.float32))
            assert not np.any(h[:21].reshape(3, 7)[~valid])
            assert not np.any(h[21:42].reshape(3, 7)[~valid])
        max_unclipped_state = max(max_unclipped_state, float(np.abs(b['state_normalized']).max()))
        max_unclipped_history = max(max_unclipped_history, float(np.abs(b['history_normalized']).max()))
        if frame == 0:
            reset_legacy.append(a['state_normalized'].tolist())
            reset_affine.append(b['state_normalized'].tolist())
        count = min(16, len(action) - frame)
        valid_counts[count] += 1
        labels.update((ep, f) for f in range(frame, frame + count))

    schedule = shared_schedule(metadata)
    assert np.array_equal(schedule, shared_schedule(metadata))
    assert np.array_equal(schedule[:512], shared_schedule(metadata, updates=512))
    counts = collections.Counter(int(i) for i in schedule.ravel())
    phase_counts = collections.Counter()
    for batch in schedule:
        assert len(batch) == 32
        assert sum(metadata[int(i)]['frame'] == 0 for i in batch) == 8
        assert len({metadata[int(i)]['episode_id'] for i in batch if metadata[int(i)]['frame'] == 0}) == 8
        for i in batch:
            if metadata[int(i)]['frame']:
                phase_counts[metadata[int(i)]['phase_for_selection_only']] += 1
    assert max(phase_counts.values()) - min(phase_counts.values()) <= 1
    assert legacy_exact and no_future
    # Prove the action representation is not part of the normalization factor.
    sys.path.insert(0, str(W))
    from native7_action_codec import encode, decode
    action_roundtrip_max = 0.0
    for ep, z in arrays.items():
        for frame in (0, len(z['action']) // 2, len(z['action']) - 1):
            chunk = z['action'][frame:min(frame + 16, len(z['action']))].astype(np.float64)
            target = encode(chunk, z['state'][frame], 'current_joint_delta6_gripper_absolute')
            reconstructed = decode(target, z['state'][frame], 'current_joint_delta6_gripper_absolute')
            action_roundtrip_max = max(action_roundtrip_max, float(np.abs(reconstructed - chunk).max()))
    assert action_roundtrip_max < 1e-14
    assert 'torch' not in sys.modules

    (D / 'shared_anchor_pool.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    np.savez(D / 'shared_update_schedule.npz', indices=schedule)
    result = {
        'status': 'passed_CPU_shared_sampler_and_normalization_contract',
        'at': datetime.datetime.now().isoformat(), 'episodes': list(selected),
        'train_episodes': 8, 'shape_families': sorted({x['shape_family'] for x in episodes}),
        'EI_scope': 'nominal1.0 only', 'pool_anchors': len(metadata),
        'scheduled_updates': len(schedule), 'effective_batch': 32,
        'scheduled_anchor_draws': int(schedule.size), 'reset_fraction_exact': 0.25,
        'reset_episodes_per_update': 8, 'phase_counts_excluding_reset': dict(phase_counts),
        'distinct_scheduled_anchors': len(counts), 'repeated_anchor_draws': int(schedule.size) - len(counts),
        'available_unique_label_timestamps': len(labels), 'valid_chunk_lengths_in_pool': dict(valid_counts),
        'legacy_observation_exact': bool(legacy_exact), 'strict_past_only': bool(no_future),
        'max_abs_unclipped_state': max_unclipped_state, 'max_abs_unclipped_history': max_unclipped_history,
        'reset_current_state_legacy': reset_legacy, 'reset_current_state_unclipped': reset_affine,
        'action_target_definition_unchanged': True, 'action_roundtrip_max': action_roundtrip_max,
        'source_metadata_sha256': {str(ROOT / n): sha(ROOT / n) for n in ['episodes.jsonl', 'statistics_train_only.json', 'training_anchors.json']},
        'entry_sha256': sha(__file__), 'pool_sha256': sha(D / 'shared_anchor_pool.json'),
        'schedule_sha256': sha(D / 'shared_update_schedule.npz'),
        'policy_inputs': ['RGB2', 'language', 'measured_current_state', 'strict_past45'],
        'phase_material_geometry_policy_inputs': False, 'teleoperation_included': False,
        'training_started': False, 'model_loaded': False, 'CUDA_initialized': False,
        'remaining': ['bind trainer and parent/optimizer/LR/loss/noise contracts',
                      'GPU batch capacity/speed and strict save/reload next-update check',
                      'matched task-start/moving-stage fit and raw closed-loop evaluation'],
        'sampling_budget_scope': '2048 diagnostic updates, first512 review; not a full-data epoch or production qualification',
        'current_raw_observation_workflow_modified': False,
    }
    marker.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'pool_anchors', 'scheduled_anchor_draws', 'distinct_scheduled_anchors', 'legacy_observation_exact', 'max_abs_unclipped_state', 'max_abs_unclipped_history', 'training_started')}, ensure_ascii=False))


if __name__ == '__main__':
    prepare()
