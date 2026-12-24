"""CPU-only real-frame mixture; this does not start or qualify a training run."""
from pathlib import Path
import collections
import datetime
import hashlib
import json
import numpy as np

D = Path(__file__).resolve().parent
P = D.parent


def main():
    assert not (D / 'SAMPLING_BUILD_RESULT.json').exists()
    index = P / 'history_multi_epoch_20261031/episodes.jsonl'
    rows = sorted([json.loads(x) for x in index.read_text(encoding='utf-8-sig').splitlines()
                   if x.strip() and json.loads(x)['split'] == 'train'], key=lambda r: r['episode_id'])
    assert len(rows) == 572 and sum(r['frames'] for r in rows) == 771834
    replay_seeds = {30005, 900039, 900002, 30001, 30090, 1006, 30119, 900014}
    replay = [r for r in rows if r['seed'] in replay_seeds]
    assert len(replay) == 8
    phases = {}
    transitions = ['open_near_wire', 'descend_open', 'grasp', 'verify_grasp', 'lift']
    choices = {phase: [] for phase in transitions}
    for r in rows:
        with np.load(r['trajectory'], allow_pickle=False) as z:
            values = z['phase'].copy()
        assert len(values) == r['frames']
        phases[r['episode_id']] = values
        for phase in transitions:
            frames = np.flatnonzero(values == phase)
            if len(frames): choices[phase].append((r, frames))
    assert all(choices.values())
    rng = np.random.default_rng(202611031608)
    # Cycle episodes before replacement: all572 must actually appear in this pool.
    broad_order = []
    while len(broad_order) < 512 * 13:
        broad_order.extend(int(i) for i in rng.permutation(len(rows)))
    reset_order = []
    while len(reset_order) < 512 * 3:
        reset_order.extend(int(i) for i in rng.permutation(len(rows)))
    broad_cursor = reset_cursor = transition_cursor = 0
    pool = []

    def item(row, frame, cohort):
        assert 0 <= frame < row['frames'] and row['split'] == 'train'
        return dict(episode_id=row['episode_id'], seed=row['seed'], split='train', frame=int(frame),
                    shape_family=row['shape_family'], material_EI_multiplier=row['material_EI_multiplier'],
                    acceptance_policy_id=row['acceptance_policy_id'],
                    phase_for_selection_only=str(phases[row['episode_id']][frame]),
                    phase_for_reporting_only=str(phases[row['episode_id']][frame]),
                    sampling_origin=cohort)

    for batch in range(512):
        group = [item(r, int(rng.integers(r['frames'])), 'reviewed8_episode_replay') for r in replay]
        for _ in range(13):
            r = rows[broad_order[broad_cursor]]; broad_cursor += 1
            group.append(item(r, int(rng.integers(r['frames'])), 'all572_episode_balanced_real_frames'))
        for _ in range(8):
            phase = transitions[transition_cursor % len(transitions)]; transition_cursor += 1
            r, possible = choices[phase][int(rng.integers(len(choices[phase])))]
            group.append(item(r, int(possible[int(rng.integers(len(possible)))]), 'all572_open_grasp_lift_transitions'))
        for _ in range(3):
            cursor = reset_cursor; r = rows[reset_order[reset_cursor]]; reset_cursor += 1
            frame = 0 if cursor < 572 else int(rng.integers(1, min(16, r['frames'])))
            group.append(item(r, frame, 'all572_reset_and_early_approach'))
        assert len(group) == 32
        pool.extend(group[int(i)] for i in rng.permutation(32))
    assert len(pool) == 16384
    assert {m['episode_id'] for m in pool} == {r['episode_id'] for r in rows}
    assert {(m['shape_family'], m['material_EI_multiplier']) for m in pool} == {(r['shape_family'], r['material_EI_multiplier']) for r in rows}
    assert {m['episode_id'] for m in pool if m['frame'] == 0} == {r['episode_id'] for r in rows}
    # Current/past inputs are real frames; future data is permitted only as labels.
    labels = sum(min(16, next(r['frames'] for r in rows if r['episode_id'] == m['episode_id']) - m['frame']) for m in pool)
    data = json.dumps(pool, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    (D / 'sampling_manifest.json').write_bytes(data)
    result = dict(at=datetime.datetime.now().isoformat(), status='CPU_real_frame_pool_built_not_training',
                  effective_batch_design=32, finite_pilot_design_updates=512, draws=16384,
                  unique_current_observations=len({(m['episode_id'], m['frame']) for m in pool}),
                  train_episodes=572, material_shape_strata=len({(m['shape_family'], m['material_EI_multiplier']) for m in pool}),
                  complete_source_current_frames_available=771834, source_labels_drawn_with_overlap=labels,
                  requested_per_batch=dict(reviewed8_replay=8, all572_broad=13, all572_transitions=8, all572_reset=3),
                  cohort_counts=dict(collections.Counter(m['sampling_origin'] for m in pool)),
                  phase_counts=dict(collections.Counter(m['phase_for_reporting_only'] for m in pool)),
                  reset0_episodes=572, transition_eligible_episode_counts={k: len(v) for k, v in choices.items()},
                  manifest_sha256=hashlib.sha256(data).hexdigest(), source_index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
                  source_trajectory_expected_sha256={r['trajectory']: r['trajectory_sha256'] for r in rows},
                  optimizer_updates=0, model_constructed=False, images_cached=False, teacher_or_raw_modified=False,
                  teleoperation_included=False, developer_or_sealed_test_included=False,
                  scope='Proposed finite data mix, ratios not optimized or admitted. The8episodes have representative visual review; only30005 has exact expert full-task replay evidence. No claim all source frames are visually deployment-equivalent. Source visibility triage is not automatic exclusion. Any execution still needs a fresh explicit parent/Adam/LR/history/profile/evaluation contract and task-first admission.')
    (D / 'SAMPLING_BUILD_RESULT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ['status', 'draws', 'unique_current_observations', 'train_episodes', 'material_shape_strata', 'reset0_episodes', 'cohort_counts']}, ensure_ascii=False))


if __name__ == '__main__': main()
