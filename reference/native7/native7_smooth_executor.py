"""Opt-in physical-rate target interpolation; no direct pose/velocity edits."""
import numpy as np
import mujoco


def smooth_step(env,substep_callback=None):
    previous_time=float(env.data.time)
    start=env.data.ctrl.copy()
    goal=np.r_[env.target[:6],env.target[6],env.target[6]]
    count=round(1/(30*env.model.opt.timestep))
    for substep in range(count):
        env.data.ctrl[:]=start+(goal-start)*(substep+1)/count
        env.data.qfrc_applied[:]=0
        env.data.qfrc_applied[env.dadr]=env.data.qfrc_bias[env.dadr]
        mujoco.mj_step(env.model,env.data)
        if substep_callback is not None:substep_callback(env)
    mujoco.mj_forward(env.model,env.data);env.frames+=1
    if not np.isfinite(env.data.qpos).all() or not np.isfinite(env.data.qvel).all():
        raise RuntimeError('Non-finite physics')
    if abs(env.data.time-previous_time-1/30)>1e-8 or any(w.number for w in env.data.warning):
        raise RuntimeError('Unexpected MuJoCo clock/warning')


def install(env,arm_command_rate_scale=1.):
    if not 0<arm_command_rate_scale<=1:raise ValueError('Can only preserve or reduce existing command speed')
    original_set=env.set_raw_action
    def set_raw_action(raw):
        previous=env.target.copy();original_set(raw)
        maximum=env.cfg['simulation']['joint_velocity_rad_s']*arm_command_rate_scale/30
        env.target[:6]=previous[:6]+np.clip(env.target[:6]-previous[:6],-maximum,maximum)
    env.set_raw_action=set_raw_action
    env.step=lambda substep_callback=None:smooth_step(env,substep_callback)
    env.executor_reference_mode='physics_substep_linear_interpolation'
    env.arm_command_rate_scale=arm_command_rate_scale
    return env
