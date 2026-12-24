"""Read-only source audit and lazy target-robot dataset preparation.

No model weights, optimizer, simulator, or original source files are modified.
Images and trajectories remain in their audited original run directories.
"""
from pathlib import Path
import argparse
import bisect
import collections
import datetime
import hashlib
import json
import math
import numpy as np


FLAGS = ('passed', 'full_task_verified', 'synchronization_verified', 'images_verified')
INSTRUCTION = '抓取电线，将端头插入孔内，张爪并退爪，使线端保持在孔内。'
SCHEMA = 'b601.isaac_native_joint6_rawgripper.rgb2.notouch.v1'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def from_isaac(joints, scale):
    # Match the recorder's arithmetic dtype. Measured joints were float32;
    # promoting before mean/division changes their rounding by a few ULPs.
    joints = np.asarray(joints)
    assert joints.shape[-1] == 8
    return np.concatenate((-joints[..., :6], joints[..., 6:].mean(axis=-1, keepdims=True) / scale), axis=-1)


def to_isaac(raw, scale):
    raw = np.asarray(raw, dtype=np.float64)
    assert raw.shape[-1] == 7
    return np.concatenate((-raw[..., :6], np.repeat(raw[..., 6:] * scale, 2, axis=-1)), axis=-1)


def statistics(arrays):
    values = np.concatenate(arrays, axis=0)
    q01, q99 = np.quantile(values, [.01, .99], axis=0)
    return {
        'count_unique_timestamps': len(values),
        'q01': q01.tolist(), 'q99': q99.tolist(),
        'mean': values.mean(axis=0).tolist(), 'std': values.std(axis=0).tolist(),
        'min': values.min(axis=0).tolist(), 'max': values.max(axis=0).tolist(),
        'mask': ((q99 - q01) > 1e-8).tolist(),
        'fraction_outside_q01_q99': ((values < q01) | (values > q99)).mean(axis=0).tolist(),
        'fit_scope': 'train split only, unique source frames, no overlapping-chunk replication',
    }


class Native7Index:
    """Episode-aware raw data reader, intentionally separate from upstream T-Rex."""
    def __init__(self, root, split):
        root = Path(root)
        self.rows = [read_line for line in (root / 'episodes.jsonl').read_text(encoding='utf-8').splitlines()
                     if (read_line := json.loads(line))['split'] == split]
        self.ends = np.cumsum([r['frames'] for r in self.rows]).tolist()
        self.cache = collections.OrderedDict()
        self.stats = read(root / 'statistics_train_only.json')

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def episode_data(self, row):
        key = row['episode_id']
        if key not in self.cache:
            with np.load(row['trajectory'], allow_pickle=False) as blob:
                a = blob['action'].copy()
                s = blob['state'].copy()
            self.cache[key] = (a, s, read(row['frame_paths']))
            if len(self.cache) > 3:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        ei = bisect.bisect_right(self.ends, index)
        row = self.rows[ei]
        frame = index - (self.ends[ei - 1] if ei else 0)
        actions, states, paths = self.episode_data(row)
        idx = np.arange(frame, frame + 16)
        valid = idx < len(actions)
        chunk = actions[np.minimum(idx, len(actions) - 1)]
        q01 = np.asarray(self.stats['action']['q01'])
        q99 = np.asarray(self.stats['action']['q99'])
        mask = np.asarray(self.stats['action']['mask'])
        normalized = np.where(mask, 2 * (chunk - q01) / (q99 - q01 + 1e-8) - 1, chunk)
        return {
            'images': {view: str(Path(row['dataset_root']) / paths[frame][view]) for view in ['global', 'wrist']},
            'instruction': INSTRUCTION,
            'action_raw': chunk.astype(np.float32),
            'action_normalized_affine_no_clip': normalized.astype(np.float32),
            'action_valid_mask': valid,
            # Audit metadata/state are deliberately outside model input fields.
            'audit_only': {'episode_id': row['episode_id'], 'frame_index': frame,
                           'timestamp': paths[frame]['timestamp'], 'state_raw': states[frame],
                           'split': row['split']},
            'model_input_keys': ['images', 'instruction'],
            'schema': SCHEMA,
        }


def prepare(manifest_path, output):
    manifest_path, output = Path(manifest_path), Path(output)
    assert not output.exists(), 'Choose a new output directory; no overwrite or automatic resume'
    frozen = read(manifest_path)
    assert frozen['count'] == len(frozen['rows']) == 715
    output.mkdir(parents=True)
    episodes, all_actions, all_states = [], [], []
    seen_seed, seen_id = set(), set()
    frames_by_split, episodes_by_split = collections.Counter(), collections.Counter()
    mapping_error, command_roundtrip_error, max_asymmetry = 0., 0., 0.
    for source in frozen['rows']:
        ep = Path(source['audit_path']).parent
        run = Path(source['run'])
        result, audit, cfg = read(ep / 'result.json'), read(ep / 'audit.json'), read(run / 'config.json')
        assert result['training_eligible'] and result['success'] and not result.get('qualification_only')
        assert all(audit.get(k) is True for k in FLAGS)
        assert result['split'] in ['train', 'validation'] and result['split'] == source['split']
        assert result['seed'] not in seen_seed and result['episode_id'] not in seen_id
        assert not 50000 <= result['seed'] <= 50119
        assert abs(float(result.get('material_EI_multiplier', 1.)) - .8) > 1e-9
        assert result['grasp_arclength_from_end_m'] <= .1 + 1e-12
        seen_seed.add(result['seed']); seen_id.add(result['episode_id'])
        scale = float(cfg['policy']['finger_m_per_raw_unit'])
        assert abs(scale - .007) < 1e-12
        with np.load(ep / 'trajectory.npz', allow_pickle=False) as z:
            action, state = z['action'].copy(), z['state'].copy()
            command, actual = z['command_isaac'], z['state_isaac']
            n = len(action)
            assert action.shape == state.shape == (n, 7)
            assert command.shape == actual.shape == (n, 8)
            assert all(np.isfinite(x).all() for x in [action, state, command, actual])
            assert np.allclose(np.diff(z['timestamp']), 1 / 30, rtol=0, atol=1e-9)
            assert np.all(np.diff(z['physics_step']) == 16)
            mapping_error = max(mapping_error, float(np.max(np.abs(action - from_isaac(command, scale)))),
                                float(np.max(np.abs(state - from_isaac(actual, scale)))))
            command_roundtrip_error = max(command_roundtrip_error, float(np.max(np.abs(to_isaac(action, scale) - command))))
            max_asymmetry = max(max_asymmetry, float(np.max(np.abs(command[:, 6] - command[:, 7]))))
        assert n == result['frames'] and n > 0
        assert mapping_error < 1e-7 and command_roundtrip_error < 1e-7
        paths = read(ep / 'frame_paths.json')
        assert len(paths) == n
        assert all(p['frame_index'] == i and p['observation_order'] == 'before_action' for i, p in enumerate(paths))
        # Complete image decoding already occurred in the independent acceptance audit.
        # This preparation additionally checks boundary paths and later reader samples.
        for i in [0, n // 2, n - 1]:
            assert all((run / 'dataset' / paths[i][v]).is_file() for v in ['global', 'wrist'])
        row = dict(source)
        row.update(frames=n, dataset_root=str(run / 'dataset'), trajectory=str(ep / 'trajectory.npz'),
                   frame_paths=str(ep / 'frame_paths.json'), trajectory_sha256=digest(ep / 'trajectory.npz'),
                   frame_paths_sha256=digest(ep / 'frame_paths.json'),
                   source_config_sha256=digest(run / 'config.json'), audit_sha256=digest(ep / 'audit.json'),
                   source='isaac_physics_expert', schema=SCHEMA, control_hz=30,
                   action_chunk=16, finger_m_per_raw_unit=scale)
        episodes.append(row)
        frames_by_split[result['split']] += n
        episodes_by_split[result['split']] += 1
        if result['split'] == 'train':
            all_actions.append(action); all_states.append(state)
    assert episodes_by_split == {'train': 572, 'validation': 143}
    assert frames_by_split == {'train': 771834, 'validation': 192369}
    stats = {'schema': SCHEMA, 'source_manifest_sha256': digest(manifest_path),
             'action': statistics(all_actions), 'state': statistics(all_states),
             'normalization_candidate': 'affine q01/q99 without clipping; explicit upstream adapter required',
             'upstream_clip_behavior_must_not_be_assumed': True, 'training_started': False}
    write(output / 'statistics_train_only.json', stats)
    with (output / 'episodes.jsonl').open('w', encoding='utf-8') as f:
        for row in episodes:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    write(output / 'schema.json', {
        'schema': SCHEMA, 'action': {'shape': [16, 7],
        'semantics': 'absolute B601 native six arm targets plus original gripper raw target',
        'names': ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper_raw'],
        'arm_to_isaac': '-native_arm', 'finger_to_isaac': 'both fingers = gripper_raw * .007 m',
        'raw_is_not_metres': True, 'net_inner_surface_gap_not_calibrated': True},
        'real_teleoperation_included': False, 'tactile_input': False, 'robot_state_policy_input': False,
        'phase_or_privileged_geometry_policy_input': False,
        'images': 'current global,wrist RGB; original accepted 384x384 captures; no copied third camera',
        'tail_padding': 'repeat last action, valid mask excludes padding from loss',
        'optimizer_started': False, 'original_sources_modified': False,
    })
    report = {'status': 'data_prepared_not_model_or_train_verified',
              'completed_at': datetime.datetime.now().isoformat(), 'episodes': len(episodes),
              'episode_splits': dict(episodes_by_split), 'frame_splits': dict(frames_by_split),
              'max_native_projection_error': mapping_error,
              'max_command_roundtrip_error_isaac': command_roundtrip_error,
              'max_left_right_command_asymmetry_m': max_asymmetry,
              'model_weights_loaded': False, 'training_started': False,
              'original_sources_modified': False, 'images_or_trajectories_duplicated': False,
              'source_manifest_sha256': digest(manifest_path),
              'still_required': ['actual T-Rex batch/processor adapter', 'strict target model load',
                                 'finite gradients', 'environment execution replay',
                                 'hardware gripper calibration before real data mixing']}
    write(output / 'preparation_report.json', report)
    return report


def smoke(output):
    import cv2
    grouped, checked, total_valid = set(), [], 0
    for split in ['train', 'validation']:
        data = Native7Index(output, split)
        assert len(data) == (771834 if split == 'train' else 192369)
        offset = 0
        for row in data.rows:
            group = (split, row['material_EI_multiplier'], row['shape_family'])
            if group not in grouped:
                grouped.add(group)
                for t in [0, row['frames'] // 2, row['frames'] - 1]:
                    sample = data[offset + t]
                    assert sample['action_raw'].shape == (16, 7)
                    assert np.isfinite(sample['action_normalized_affine_no_clip']).all()
                    assert int(sample['action_valid_mask'].sum()) == min(16, row['frames'] - t)
                    assert sample['audit_only']['episode_id'] == row['episode_id']
                    if t == row['frames'] - 1:
                        assert sample['action_valid_mask'].tolist() == [True] + [False] * 15
                        assert np.all(sample['action_raw'] == sample['action_raw'][0])
                    for view, path in sample['images'].items():
                        image = cv2.imread(path)
                        assert image is not None and image.shape == (384, 384, 3)
                        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        assert rgb.dtype == np.uint8
                    q01 = np.asarray(data.stats['action']['q01'])
                    q99 = np.asarray(data.stats['action']['q99'])
                    back = .5 * (sample['action_normalized_affine_no_clip'] + 1) * (q99 - q01 + 1e-8) + q01
                    assert np.max(np.abs(back - sample['action_raw'])) < 2e-6
                    checked.append({'episode_id': row['episode_id'], 'frame': t, 'split': split})
                    total_valid += int(sample['action_valid_mask'].sum())
            offset += row['frames']
        for index in [-1, len(data)]:
            try:
                data[index]
            except IndexError:
                pass
            else:
                raise AssertionError('Out-of-range sample accepted')
    report = {'status': 'reader_and_codec_checks_passed', 'groups': len(grouped),
              'sampled_chunks': len(checked), 'decoded_image_samples': len(checked) * 2,
              'normalization_roundtrip_tolerance': 2e-6,
              'episode_tail_loss_mask_verified': True, 'samples': checked,
              'model_weights_loaded': False, 'gradient_verified': False, 'optimizer_started': False,
              'upstream_trex_batch_compatibility_verified': False}
    write(Path(output) / 'reader_smoke_report.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest')
    parser.add_argument('--output', required=True)
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    if not args.smoke_only:
        assert args.manifest
        print(json.dumps(prepare(args.manifest, args.output), ensure_ascii=False), flush=True)
    result = smoke(args.output)
    print(json.dumps({k: v for k, v in result.items() if k != 'samples'}, ensure_ascii=False), flush=True)
