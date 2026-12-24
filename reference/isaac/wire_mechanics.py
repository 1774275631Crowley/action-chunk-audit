"""Implicit elastic joints for a pre-bent wire; SI inputs, USD degree units.

The rest shape belongs to each sampled wire, not to the gripper. There are no
world anchors or pose corrections in the task model. Parameters are estimates.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation


def enabled(cable):
    return cable.get('bending_model') == 'prebent_elastic_d6'


def stiffness(cable, diameter, length):
    ei = cable['bending_rigidity_N_m2'] * (diameter / cable['diameter_nominal_m']) ** cable.get('rigidity_diameter_exponent', 4.)
    return ei, ei / length


def configure(joint, cable, params, index):
    """Index is the right-hand segment; matching rest frames carry zero strain."""
    from pxr import UsdPhysics, Gf
    length = (params['lengths'][index-1] + params['lengths'][index]) / 2
    q0 = np.asarray(params['quats'][index-1]); q1 = np.asarray(params['quats'][index])
    r0 = Rotation.from_quat(np.r_[q0[1:], q0[0]])
    r1 = Rotation.from_quat(np.r_[q1[1:], q1[0]])
    relative = (r1.inv() * r0).as_quat()
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(float(relative[3]), Gf.Vec3f(*map(float, relative[:3]))))
    ei, k = stiffness(cable, params['diameter_m'], length)
    prim = joint.GetPrim()
    # A general PhysicsJoint is a D6 joint. Lock only its translations.
    for axis in ['transX', 'transY', 'transZ']:
        limit = UsdPhysics.LimitAPI.Apply(prim, axis)
        limit.CreateLowAttr(1.); limit.CreateHighAttr(-1.)
    for axis in ['rotX', 'rotY', 'rotZ']:
        limit = UsdPhysics.LimitAPI.Apply(prim, axis)
        limit.CreateLowAttr(-cable['bend_limit_deg']); limit.CreateHighAttr(cable['bend_limit_deg'])
        factor = cable.get('torsion_to_bend_ratio', .25) if axis == 'rotX' else 1.
        drive = UsdPhysics.DriveAPI.Apply(prim, axis)
        drive.CreateTypeAttr('force')
        # USD torque/degree -> PhysX torque/radian. Both swing axes MUST match.
        drive.CreateStiffnessAttr(k * factor * math.pi / 180.)
        drive.CreateDampingAttr(cable['joint_bending_damping_N_m_s_rad'] * factor * math.pi / 180.)
        drive.CreateTargetPositionAttr(0.); drive.CreateTargetVelocityAttr(0.)
    return {'EI_N_m2': ei, 'bend_joint_N_m_rad': k, 'rest_frame': 'sampled_prebent_shape'}
