"""Move the existing robot de-instancing before the first physics-view creation.

No pose, geometry, material, drive, camera or collision parameters are changed.
The caller keeps the original later VisualFidelity normalization as a no-op.
"""
from pathlib import Path
import datetime
import hashlib
import inspect
import json
import textwrap


def _write(folder, name, data):
    Path(folder, name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _geometry(stage, root):
    import numpy as np
    from pxr import Usd, UsdGeom
    rows = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        h = hashlib.sha256()
        for attr in [mesh.GetPointsAttr(), mesh.GetFaceVertexCountsAttr(), mesh.GetFaceVertexIndicesAttr()]:
            value = attr.Get()
            array = np.asarray(value) if value is not None else np.empty(0)
            h.update(str((array.shape, array.dtype.str)).encode())
            h.update(array.tobytes())
        rows.append((str(prim.GetPath()), h.hexdigest()))
    return dict(meshes=len(rows), sha256=hashlib.sha256(json.dumps(sorted(rows)).encode()).hexdigest())


def normalize_before_physics(folder):
    from pxr import Usd
    from isaacsim.core.utils.stage import get_current_stage
    stage = get_current_stage()
    root = "/World/reBotArm"
    before = _geometry(stage, root)
    changed = []
    for _ in range(30):
        instances = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies())
                     if p.IsInstance() and not p.IsInstanceProxy()]
        if not instances:
            break
        for prim in instances:
            changed.append(str(prim.GetPath()))
            prim.SetInstanceable(False)
    else:
        raise RuntimeError("Robot nested instances exceed the original finite normalization bound")
    after = _geometry(stage, root)
    _write(folder, "PREPHYSICS_ASSET_NORMALIZATION.json", dict(
        at=datetime.datetime.now().isoformat(), changed_instance_paths=changed,
        before_geometry=before, after_geometry=after, geometry_identical=before == after,
        position_or_velocity_writes=0, material_or_physics_parameter_writes=0,
        timing="after asset reference, before the receiver's first world.reset/articulation view"))
    assert before == after, "De-instancing changed mesh topology or points"


def install(receiver, folder):
    original = receiver.IsaacJointMirror.setup_isaac_sim
    source = textwrap.dedent(inspect.getsource(original))
    needle = "    add_reference_to_stage(str(self.asset_path), ROBOT_PRIM_PATH)\n"
    assert source.count(needle) == 1
    revised = source.replace(needle, needle + "    _normalize_before_physics()\n")
    assert revised.replace("    _normalize_before_physics()\n", "") == source
    namespace = dict(original.__globals__)
    namespace["_normalize_before_physics"] = lambda: normalize_before_physics(folder)
    exec(compile(revised, str(Path(folder) / "receiver_setup_prephysics.py"), "exec"), namespace)
    receiver.IsaacJointMirror.setup_isaac_sim = namespace["setup_isaac_sim"]
    _write(folder, "SETUP_ORDER_CONTRACT.json", dict(
        original_setup_sha256=hashlib.sha256(source.encode()).hexdigest(),
        revised_setup_sha256=hashlib.sha256(revised.encode()).hexdigest(),
        inverse_exact=True, added_calls=1, original_receiver_file_modified=False))


def snapshot(e):
    import numpy as np
    from pxr import Usd, UsdGeom
    stage = e["stage"]
    meshes = []
    cache = UsdGeom.XformCache()
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/reBotArm"), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(prim)
        points = m.GetPointsAttr().Get()
        meshes.append(dict(path=str(prim.GetPath()), active=prim.IsActive(), loaded=prim.IsLoaded(),
                           instanceable=prim.IsInstanceable(), instance_proxy=prim.IsInstanceProxy(),
                           visibility=str(UsdGeom.Imageable(prim).ComputeVisibility()),
                           purpose=str(UsdGeom.Imageable(prim).ComputePurpose()),
                           points=0 if points is None else len(points),
                           world_transform=np.asarray(cache.GetLocalToWorldTransform(prim)).tolist()))
    _write(Path(e["cfg"]["isaac_learned_diagnostic"]["root"]), "INITIAL_ROBOT_GEOMETRY_STATE.json", dict(
        meshes=meshes, geometry=_geometry(stage, "/World/reBotArm"),
        q=np.asarray(e["art"].get_joint_positions()).tolist(),
        qvel=np.asarray(e["art"].get_joint_velocities()).tolist(),
        physics_time=float(e["m"].world.current_time), physics_step=int(e["m"].world.current_time_step_index),
        physics_view_link_transforms=np.asarray(e["art"]._articulation_view._physics_view.get_link_transforms()).tolist(),
        read_only_snapshot=True))
