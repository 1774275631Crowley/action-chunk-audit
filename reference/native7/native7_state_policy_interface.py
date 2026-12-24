"""Explicit measured-state extension of the unchanged RGB-only MuJoCo hook."""
import numpy as np


class CurrentStatePolicyInterface:
    def __init__(self, environment):
        from policy_interface import PolicyInterface
        self.env = environment
        self.rgb = PolicyInterface(environment)
        self.scale = float(environment.cfg['policy']['finger_m_per_raw_unit'])
        assert abs(self.scale - .007) < 1e-12, 'Unexpected B601 slider/raw scale'

    def observe(self):
        before_time = float(self.env.data.time)
        before_qpos = self.env.data.qpos.copy()
        observation = self.rgb.observe()
        assert float(self.env.data.time) == before_time and np.array_equal(self.env.data.qpos, before_qpos)
        measured = before_qpos[self.env.qadr]
        state = np.r_[measured[:6], measured[6:].mean() / self.scale]
        assert state.shape == (7,) and np.isfinite(state).all()
        observation.update(state_raw=state.copy(), state_source='measured data.qpos; not target or ctrl',
            observation_schema='b601.rgb2.current_measured_native7_state.notouch.v1',
            state_gripper_coordinate='mean actual finger slider displacement / .007; not inner gap metres')
        return observation

    def execute_chunk(self, policy):
        observation = self.observe()
        before_time, before_qpos = float(self.env.data.time), self.env.data.qpos.copy()
        actions = np.asarray(policy(observation['images'], state_raw=observation['state_raw'].copy()), dtype=float)
        assert float(self.env.data.time) == before_time and np.array_equal(self.env.data.qpos, before_qpos), 'Policy changed simulator during inference'
        if actions.shape != (16, 7) or not np.isfinite(actions).all():
            raise ValueError('Expected denormalized finite Native7 targets with shape (16,7)')
        applied = []
        for action in actions:
            before = float(self.env.data.time)
            self.env.set_raw_action(action)
            target = self.env.target.copy()
            self.env.step()
            applied.append(dict(before_s=before, after_s=float(self.env.data.time), target_mujoco=target.tolist()))
        return dict(observation_sim_time_s=observation['sim_time_s'],
                    observation_control_frame=observation['control_frame'],
                    input_state_raw=observation['state_raw'].tolist(), actions_raw=actions.tolist(),
                    applied=applied, action_schema='b601.isaac_native_joint6_rawgripper.rgb2.notouch.v1',
                    policy_identity_unverified=True, full_task_success_evaluated=False)
