"""Lock noise rows to absolute action frames, matching original16-frame blocks."""
import numpy as np
def noise_at_frame(frame, seed):
    block, offset = divmod(int(frame), 16)
    first = np.random.default_rng(seed + block).standard_normal((1,16,7)).astype(np.float32)
    if offset == 0:
        return first
    second = np.random.default_rng(seed + block + 1).standard_normal((1,16,7)).astype(np.float32)
    return np.concatenate([first[:,offset:], second[:,:offset]], axis=1)
