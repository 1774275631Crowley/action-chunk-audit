"""Train-only statistics for current-joint residuals at all valid 16-step horizons."""
from pathlib import Path
import datetime
import json
import sys
import numpy as np

W=Path('./workspace/b601_isaac_workflow')
DATA=W/'posttraining_preparation/native7_20261030_v2'
sys.path.insert(0,str(W))
from native7_action_codec import check_roundtrip

assert check_roundtrip()
original=json.loads((DATA/'statistics_train_only.json').read_text())
rows=[r for line in (DATA/'episodes.jsonl').read_text().splitlines() if (r:=json.loads(line))['split']=='train']
assert len(rows)==572
values=[]
for r in rows:
    with np.load(r['trajectory'],allow_pickle=False) as z:
        actions,states=z['action'].copy(),z['state'].copy()
    for horizon in range(16):
        values.append(actions[horizon:,:6]-states[:len(actions)-horizon,:6])
pooled=np.concatenate(values,axis=0)
q01,q99=np.quantile(pooled,[.01,.99],axis=0)
assert np.isfinite(pooled).all() and np.all(q99>q01)
residual=dict(original['action'])
residual.update(q01=np.r_[q01,original['action']['q01'][6]].tolist(),
    q99=np.r_[q99,original['action']['q99'][6]].tolist(),
    fit_scope='Train572 only; every valid (current observation, future horizon0..15) pair within its own episode, padding excluded; gripper uses unchanged absolute train statistics',
    residual_arm_pairs=len(pooled),gripper_representation='absolute native raw; unchanged original statistics')
out=W/'posttraining_preparation/NATIVE7_ACTION_REPRESENTATION_STATISTICS.json'
out.write_text(json.dumps(dict(status='complete',created_at=datetime.datetime.now().isoformat(),
    absolute_native7=original['action'],current_joint_delta6_gripper_absolute=residual,
    train_episodes=572,validation_used=False,roundtrip_passed=True),indent=2),encoding='utf-8')
print('DELTA_STATISTICS_COMPLETE',len(pooled),q01.tolist(),q99.tolist(),flush=True)
