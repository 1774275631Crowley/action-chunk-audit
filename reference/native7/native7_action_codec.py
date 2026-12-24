"""Versioned internal flow targets; the executor still receives absolute Native7."""
import numpy as np

MODES = ('absolute_native7', 'current_joint_delta6_gripper_absolute')


def encode(raw, current_state, mode):
    if mode not in MODES:
        raise ValueError(mode)
    raw = np.asarray(raw, dtype=np.float64)
    state = np.asarray(current_state, dtype=np.float64)
    if raw.shape[-1] != 7 or state.shape != (7,) or not np.isfinite(raw).all() or not np.isfinite(state).all():
        raise ValueError('Expected finite Native7 command and measured current state')
    result = raw.copy()
    if mode == MODES[1]:
        result[..., :6] -= state[:6]
    return result


def decode(coordinates, current_state, mode):
    if mode not in MODES:
        raise ValueError(mode)
    coordinates = np.asarray(coordinates, dtype=np.float64)
    state = np.asarray(current_state, dtype=np.float64)
    if coordinates.shape[-1] != 7 or state.shape != (7,) or not np.isfinite(coordinates).all() or not np.isfinite(state).all():
        raise ValueError('Expected finite Native7 internal coordinates and measured current state')
    result = coordinates.copy()
    if mode == MODES[1]:
        result[..., :6] += state[:6]
    return result


def check_roundtrip():
    rng = np.random.default_rng(1717)
    raw = rng.normal(size=(16, 7))
    state = rng.normal(size=7)
    for mode in MODES:
        assert np.allclose(decode(encode(raw, state, mode), state, mode), raw, atol=1e-14, rtol=0)
        assert np.array_equal(encode(raw,state,mode)[:,6],raw[:,6])
    return True
