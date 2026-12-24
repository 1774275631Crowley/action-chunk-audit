"""Latest formal checkpoint; same online/offline model in one admitted GPU slot."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import sys
import time

D = Path(__file__).resolve().parent
P = D.parent
R = P / "resource_guard_continuation_20261102"
B = P / "history_multi_epoch_20261031"
sys.path[:0] = [str(D), str(P / "task_balanced_full572_mix_20261103"), str(P / "cpu_prefetch_20261102"), str(P / "frozen_visual_batch_20261102"), str(P / "throughput_qualification_20261102"), str(P / "task_start_sanity_20261102"), str(R), str(P / "review_v2_20261101"), str(B), str(P.parent), "./workspace/T-Rex"]
from resource_control_common import read, write, sha, model_processes
from diagnostic_file_io import load_npz, replace_file

plan = read(D / "MODEL_DIAGNOSTIC_PLAN.json")
for path, digest in plan["source_sha256"].items():
    assert sha(path) == digest, path
others = model_processes()
assert not others,'Wait for the training GPU process to exit; no parallel model initialization'
assert sha(plan["checkpoint"]) == plan["checkpoint_sha256"]
server = D / "server"
server.mkdir(exist_ok=False)


def status(value, **extra):
    write(server / "status.json", dict(status=value, updated_at=datetime.datetime.now().isoformat(),
          pid=os.getpid(), checkpoint_sha256=plan["checkpoint_sha256"], **extra))


status("loading")
try:
    import numpy as np
    import torch
    from PIL import Image
    from native7_latest_online_policy import OnlineHistoryPolicy
    from native7_resource_history_components import HistoryBank
    from applied_history_buffer import AppliedHistory

    # The protected C-volume lineage owns this immutable adapter. Its loader
    # writes only a separate filtered helper beside it, never the adapter bytes.
    local = Path(plan["checkpoint"])
    policy = OnlineHistoryPolicy(local)
    assert policy.history_mode == plan['history_mode']
    from check_full_interface import run as check_interface
    status('checking_fresh16_online_actual_FullBank_RGB8',fresh_cases=16)
    check_interface(policy,D,plan)
    status("ready", requests=0, checkpoint_step=plan["checkpoint_step"])
    request = 0; previous_trial = 0; previous_frame = -4; time_origin = None
    while True:
        if (server / "CLOSE_MODEL_SERVER").exists():
            break
        path = server / f"request_{request:05d}.npz"
        if not path.exists():
            time.sleep(.04); continue
        with load_npz(path, allow_pickle=False) as values:
            trial = int(values["trial_index"]); frame = int(values["current_frame"]); stamp = float(values["current_timestamp"])
            if time_origin is None: time_origin = stamp
            assert trial == 1 and frame % 4 == 0 and abs(stamp - time_origin - frame / 30) < 1e-8
            assert frame == (0 if previous_trial == 0 else previous_frame + 4)
            images = {v: values[v + "_rgb"].copy() for v in ["global", "wrist"]}
            state = values["state_raw"].copy()
            assert state.shape == (7,) and np.isfinite(state).all()
            assert all(x.shape == (384, 384, 3) and x.dtype == np.uint8 for x in images.values())
            hf = values["history_frame"]; ht = values["history_timestamp"]
            hs = values["history_state"]; ha = values["history_applied_command"]; n = len(hf)
            assert n == min(frame, 32) and ht.shape == (n,) and hs.shape == ha.shape == (n, 7)
            assert np.isfinite(ht).all() and np.isfinite(hs).all() and np.isfinite(ha).all()
            assert np.all(hf < frame) and np.all(ht < stamp)
            history = AppliedHistory()
            for j in range(n):
                history.observe(int(hf[j]), float(ht[j]), hs[j]); history.record_applied(int(hf[j]), float(ht[j]), ha[j])
            history.observe(frame, stamp, state)
        from absolute_frame_noise import noise_at_frame
        noise = noise_at_frame(frame, plan["noise_seed"])
        commands = policy.predict(images, noise, state_raw=state, history=history)
        assert commands.shape == (16, 7) and np.isfinite(commands).all() and policy.last_diagnostics["history_consumed"]
        target = server / f"response_{request:05d}.npz"; temp = target.with_suffix(".tmp")
        with temp.open("wb") as handle:
            np.savez(handle, actions_raw=commands, inference_seconds=policy.last_diagnostics["seconds"], history_valid_mask=np.asarray(policy.last_diagnostics["history_valid_mask"], bool))
        replace_file(temp, target)
        previous_trial = trial; previous_frame = frame; request += 1
        status("ready", requests=request, trial_index=trial, frame=frame)
    status("complete", requests=request)
except Exception as exc:
    status("failed_needs_analysis", error=repr(exc))
    raise
