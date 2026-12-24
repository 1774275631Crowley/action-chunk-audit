"""Interpolate commanded targets at480Hz. Never alter measured qpos/qvel."""
import numpy as np

def enable_contact_reporting(env):
    # Reporting only: does not change collision shapes, materials or forces.
    for prim in env['stage'].Traverse():
        if prim.HasAPI(env['UsdPhysics'].RigidBodyAPI):
            env['PhysxSchema'].PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)

def install(env,initial_target):
    from isaacsim.core.utils.types import ArticulationAction
    previous=np.asarray(initial_target,dtype=float).copy()
    cfg=env['cfg'];art=env['art'];substeps=env['substeps'];assert substeps==16
    kp=np.asarray(cfg['simulation']['drive_kp']);kd=np.asarray(cfg['simulation']['drive_kd'])
    kc=cfg['simulation'].get('rack_coupling_stiffness',0.);dc=cfg['simulation'].get('rack_coupling_damping',0.)
    def step(endpoint):
        nonlocal previous
        endpoint=np.asarray(endpoint,dtype=float);assert endpoint.shape==(8,) and np.isfinite(endpoint).all()
        for i in range(1,substeps+1):
            commanded=previous+(endpoint-previous)*(i/substeps)
            target=commanded.copy();velocity=np.zeros(8)
            if kc:
                q=np.asarray(art.get_joint_positions());v=np.asarray(art.get_joint_velocities())
                for j,other in [(6,7),(7,6)]:
                    target[j]=(kp[j]*commanded[j]+kc*q[other])/(kp[j]+kc)
                    velocity[j]=dc*v[other]/(kd[j]+dc)
            art.apply_action(ArticulationAction(joint_positions=target,joint_velocities=velocity))
            env['m'].world.step(render=False);env['clock']+=1
        previous=endpoint.copy()
    env['step']=step

def interpolation(previous,endpoint):
    previous=np.asarray(previous);endpoint=np.asarray(endpoint)
    return np.asarray([previous+(endpoint-previous)*(i/16) for i in range(1,17)])
