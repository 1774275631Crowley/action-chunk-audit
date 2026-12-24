# Action Chunk Audit · T-Rex cable manipulation

[中文说明](README.zh-CN.md) · [Simulation downloads](https://github.com/1774275631Crowley/action-chunk-audit/releases/tag/v0.1.0) · [Project source](reference/) · [File map](reference/paths.json)

A robot predicts 16 actions, sends four to its controller, then replans. **Which errors actually reach the robot?** This repository contains offline diagnostics, recorded Isaac Sim experiments and research code from a T-Rex post-training project on grasping a flexible wire and inserting its end into a fixture.

![Global and wrist RGB observations from the same simulated policy request](data/preview.png)

## Quick start

Python 3.10+ and NumPy are enough to analyze the included records. The ZIPs, simulator, model and GPU are optional for these commands.

```bash
git clone https://github.com/1774275631Crowley/action-chunk-audit.git
cd action-chunk-audit
python -m pip install "numpy>=1.24"
python audit.py
python audit.py --phase grasp --b gripper_weight3_after
python audit.py --rollout data/noise0_raw.npz --rollout data/noise0_blend.npz
python -m unittest -v
```

## What you can reproduce

**Compare predicted targets with expert targets.** On the 206 validation windows in the early ablation, the first four commands have lower joint error than the full chunk. The table reports radians multiplied by 1,000.

| Prediction | First 4 joint RMSE (mrad) | All 16 joint RMSE (mrad) |
|---|---:|---:|
| Before fine-tuning | 36.55 | 76.37 |
| Uniform channel weights | 27.54 | 66.28 |
| Gripper weight ×3 | 31.70 | 67.23 |

`audit.py` pools valid targets across windows. It reports arm RMSE across six joints and a separate gripper command MAE in raw units. It resamples whole episodes in pairs for the B−A interval (2,000 draws, seed 7, percentile 95%). With eight validation episodes, the intervals are exploratory. A single episode gives a null interval. Use `--windows my.npz --a model_a --b model_b --split validation --prefix 4` on matching arrays.

**Look for changes at replans.** For each adjacent pair of applied commands, take the largest absolute change among the six arm joints. In `noise0_raw` the median was 16.03 mrad across plan boundaries and 7.90 mrad within plans. In `noise0_blend` the corresponding medians were 7.85 and 6.25 mrad. These describe targets, not measured joint speeds. Use one continuous rollout per file to avoid spurious jumps at resets.

**Check expert takeover coverage.** Supply a JSON array of arrays to `python audit.py --coverage offsets.json --prefix 4`. Use one row per intervention and frame offsets of sampled training anchors relative to the first expert command. In `[[-1, 3], [], [4], [0, 0]]` only rows 0 and 3 cover the first four expert frames. This is an illustrative input. Coverage alone says nothing about whether the expert finished.

These checks answer different questions. Even perfect gripper command imitation could close the fingers in empty space. Assess grasping with bilateral contact and sustained lift, then check transfer, insertion and retention after release separately. The three collections below come from different experiments. Do not join them by array position or treat them as a benchmark of the final checkpoint.

## Data

[Download the five ZIPs from v0.1.0](https://github.com/1774275631Crowley/action-chunk-audit/releases/tag/v0.1.0) (707 MB total). [File sizes and SHA-256 digests](data/downloads.json) are included. With all five files in one folder, run `python verify.py /path/to/folder`. It reads the archives in place.

### 1. Offline windows in Git

`data/sim_windows.npz` has 410 windows across 19 phase labels (204 training and 206 validation windows, eight episodes per split). The export retains the first prediction sample from each of three settings. All windows in this snapshot are full length.

| Key | Shape | Meaning |
|---|---|---|
| `episode`, `frame`, `split`, `phase` | N | Local episode ID, frame and selection metadata |
| `state` | N × 7 | Current robot state |
| `truth`, `before`, `uniform_channels_after`, `gripper_weight3_after` | N × 16 × 7 | Expert target or decoded model prediction |
| `valid` | N × 16 | Boolean mask, true for supervised targets |

The first six action channels are joint targets in radians. The seventh channel is a gripper command in the project convention. It does not measure contact, physical opening or distance to the wire. Keep phase labels out of the policy inputs.

### 2. Four learned-policy rollouts

`batch512_control32`, `noise0_raw`, `noise0_blend` and `noise1_raw` each have a compact `data/<run>.npz` in Git and a corresponding ZIP with paired RGB observations. Each ZIP contains the same arrays as `commands.npz`.

- `current[563,7]` and `prediction[563,16,7]` are indexed by policy call at control frames 0, 4, …, 2248.
- `state[2248,7]`, `applied[2248,7]` and `plan_id[2248]` are indexed by control frame. The export reconstructs each four-frame interval from the following request's history. The last prediction has no following request, so there are no inferred commands for its tail.
- Each camera stream has 563 images. Files start at call indices 0000, 0032, …, 0544 and hold up to 32 RGB images each, uint8, 384 × 384. These are observations at policy query times, not video at every physics step.

```python
import io
import zipfile
import numpy as np

with zipfile.ZipFile("noise0_raw.zip") as z:
    def read(name):
        return np.load(io.BytesIO(z.read(name)), allow_pickle=False)

    i = 41
    start = i // 32 * 32
    global_view, wrist_view = [
        read(f"{cam}/{start:04d}.npy")[i - start]
        for cam in ("global_rgb", "wrist_rgb")
    ]
    with read("commands.npz") as log:
        proposed = log["prediction"][i]
        sent = log["applied"][log["plan_id"] == i]
        print(global_view.shape, wrist_view.shape, proposed.shape, sent.shape)
```

### 3. Scripted wire insertion

`insertion-traces.zip` includes 13 attempts, including failures. Two have the historical script's success flag. **These are scripted controller results.** They cannot be credited to the learned policy. See [the index](data/insertion_index.json) for per-run geometry, stage checks and the archive path prefix. Null fields were unavailable.

Each `<name>/trajectory.npz` contains `phase`, `wire_centers`, `wire_quaternions` and `trace`. For the 27-column trace, Python slices are `0` time in seconds, `1:9` simulator joint commands, `9:17` measured joints, `17:20` TCP position, `20:23` wire point, `23` depth, `24` radial error, `25` axis error in degrees and `26` gap. Distances are in metres. These simulator records use eight actuator coordinates, distinct from the policy's seven channels.

## Research source guide

| Directory | Suggested entry points |
|---|---|
| [Native7](reference/native7/) | `native7_action_codec.py`, `native7_action_lora.py`, `fit_native7_fullstage_ablation.py` for target representation, adapters and objectives |
| [Broad training](reference/broad/) | `build_sampling_pool.py`, `prefix_loss.py`, `native7_batched_candidate.py`, `native7_frozen_visual_batch.py` for sampling and batching |
| [Expert correction](reference/corrections/) | `takeover_teacher.py`, `review_prefix_teacher_cpu.py`, `fit_native7_teacher_correction.py` for teacher takeover and supervised suffixes |
| [Isaac Sim](reference/isaac/) | `learned_isaac_rollout.py`, `wire_insertion_control.py` and `audit_isaac_diagnostic.py` for execution and independent checks |

The 75 historical scripts span multiple experiment revisions. [paths.json](reference/paths.json) maps each published script to its original layout under a normalized `workspace/` root. Some imports, plan hashes and Windows-specific checks depend on the original installation. Recreating training or simulation requires the matching upstream T-Rex implementation, weights, training episodes, robot assets, simulator and run configurations. The public subset contains no complete training corpus or checkpoints. Only the standalone offline tools are tested here. This is an independent project archive with simulation data, not an official model distribution or a hardware controller.
