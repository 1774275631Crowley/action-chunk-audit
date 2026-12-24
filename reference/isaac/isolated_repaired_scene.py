"""Video-informed, randomized visual-only cable grasp environment."""
import os,sys,json,time,argparse,hashlib,urllib.request
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.interpolate import CubicSpline
sys.path.insert(0,'./workspace/b601_isaac_workflow')
from task_kinematics import Kinematics,rotation
import wire_mechanics
os.environ['OMNI_KIT_ACCEPT_EULA']='YES';os.environ['REBOT_TEXTURE_SYMLINK']='1'
W=Path('./workspace/b601_isaac_workflow')
p=argparse.ArgumentParser();p.add_argument('--check-fixture',action='store_true');p.add_argument('--mode',choices=['preview','validate','evaluate','collect','insert','collect_insert'],default='preview');p.add_argument('--trials',type=int,default=20);p.add_argument('--keep-open',action='store_true');p.add_argument('--config',default='scene_video_v2.json')
p.add_argument('--wire-length-m',type=float,default=None)
p.add_argument('--headless',action='store_true')
p.add_argument('--worker-id',default='')
p.add_argument('--run-name',default='')
p.add_argument('--receiver-port',type=int,default=5015)
p.add_argument('--cpu-threads',type=int,default=6)
a=p.parse_args()
assert 1<=a.cpu_threads<=32 and 1024<=a.receiver_port<=65535
assert not a.worker_id or (len(a.worker_id)<=64 and a.worker_id.replace('_','').replace('-','').isalnum())
assert not a.run_name or (len(a.run_name)<=120 and a.run_name.replace('_','').replace('-','').isalnum())
config_path=W/a.config
cfg=json.loads(config_path.read_text(encoding='utf-8'))
if a.headless:cfg.setdefault('live_viewports',{})['enabled']=False
if a.wire_length_m is not None:
 assert .30<=a.wire_length_m<=.50,'Manual wire length must be 0.30-0.50 m'
 cfg['cable']['length_override_m']=a.wire_length_m
assert cfg['policy']['use_tactile'] is False and cfg['policy']['use_robot_state'] is True
run_root=Path(cfg.get('dataset_collection',{}).get('output_run_root',str(W/'runs'))).resolve()
assert run_root in [(W/'runs').resolve(),Path('./workspace/b601_sim_dataset_stage2/runs').resolve()], 'Run storage must stay in the authorized server workspace or dedicated local stage-two capture folder'
assert run_root.is_dir(), 'Prepare the dedicated capture folder before launching'
run=run_root/(a.run_name or ('video_scene_v2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+('_'+a.worker_id if a.worker_id else '')));run.mkdir()
(run/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
source_dir=run/'source';source_dir.mkdir()
if (W/'TRAINING_DATA_POLICY.json').exists():
 for filename in ['training_eligibility.py','TRAINING_DATA_POLICY.json']:
  (source_dir/filename).write_bytes((W/filename).read_bytes())
if cfg.get('insertion',{}).get('near_end_geometry_gate',False):
 for filename in ['near_end_geometry.py','ROBOT_COLLIDER_SUPPORT_POINTS.json']:
  (source_dir/filename).write_bytes((W/filename).read_bytes())
if cfg.get('visual_fidelity',{}).get('enabled'):
 import shutil
 shutil.copy2(Path(__file__).resolve().parent/'scene_visual_fidelity_repaired.py',source_dir/'scene_visual_fidelity.py')
 if cfg.get('fixture_collision_probe'):shutil.copy2(W/'fixture_collision_probe.py',source_dir/'fixture_collision_probe.py')
 shutil.copytree(W/'fidelity_assets',source_dir/'assets')
 report_visual_assets={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (source_dir/'assets').glob('*')}
for source in [Path(__file__),W/'task_kinematics.py',W/'kinematics_spec.json',W/'wire_mechanics.py']+([W/'grasp_data_collection.py'] if a.mode=='collect' or cfg.get('validation_control') else [])+([W/'task_acceptance_policy.py',W/'wire_insertion_control.py',W/'wire_insertion_math.py'] if a.mode in ['insert','collect_insert'] else [])+([W/'insertion_data_capture.py',W/'audit_insertion_capture.py',W/'image_quality.py'] if a.mode=='collect_insert' else []):
 (source_dir/source.name).write_bytes(source.read_bytes())
report={'status':'started','run':str(run),'version':2,'mode':a.mode,'tactile_feedback':False,
 'camera_calibrated':False,'material_calibrated':False,'config_source':str(config_path),'config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'effective_config_sha256':hashlib.sha256((run/'config.json').read_bytes()).hexdigest(),
 'validation':[],'trials':[],'insertion_evaluated':False,
 'worker_id':a.worker_id,'headless':a.headless,'cpu_threads':a.cpu_threads,'receiver_port':a.receiver_port}
if cfg.get('visual_fidelity',{}).get('enabled'):report['visual_asset_sha256']=report_visual_assets;report['visual_module_sha256']=hashlib.sha256((W/'scene_visual_fidelity.py').read_bytes()).hexdigest()

def save():
 t=run/'report.tmp';t.write_text(json.dumps(report,indent=2),encoding='utf-8')
 # Windows readers may briefly deny delete-sharing during an atomic replace.
 # Retry only this bounded I/O operation; never omit a report or advance physics.
 for attempt in range(20):
  try:
   t.replace(run/'report.json');return
  except PermissionError:
   if attempt==19:raise
   time.sleep(.05)
if cfg.get('live_viewports',{}).get('enabled',True):
 (source_dir/'live_dual_viewports.py').write_bytes((W/'live_dual_viewports.py').read_bytes())
 report['live_dual_viewports_required']=True
if cfg['cable'].get('length_range_m'):
 (source_dir/'wire_scene_parameters.py').write_bytes((W/'wire_scene_parameters.py').read_bytes())
save()
sys.path.insert(0,'./workspace/reBot-Isaacsim/reBotArm_Isaacsim')
import isaacsim_joint_receiver as receiver
original=receiver.SimulationApp
receiver.SimulationApp=lambda c:original({**c,'headless':a.headless,'window_width':1800,'window_height':1000,
 'disable_viewport_updates':a.headless and cfg['simulation'].get('disable_unused_headless_viewport',False),
 'limit_cpu_threads':a.cpu_threads,'fast_shutdown':True,'extra_args':['--/crashreporter/enabled=false',
 f'--/plugins/carb.tasking.plugin/threadCount={a.cpu_threads}',
 f'--/plugins/omni.tbb.globalcontrol/maxThreadCount={a.cpu_threads}',
 f'--/persistent/physics/numThreads={min(4,a.cpu_threads)}',
 '--/app/settings/persistent=false',f'--/log/file={run / "kit.log"}']})
if a.headless:receiver.IsaacJointMirror._set_viewport_camera=staticmethod(lambda app:None)
def ground(world):
 from isaacsim.core.api.objects import GroundPlane
 from isaacsim.core.api.materials import PhysicsMaterial,OmniPBR
 pm=PhysicsMaterial('/World/FloorPhysics',static_friction=.6,dynamic_friction=.5,restitution=0.)
 vis=OmniPBR('/World/FloorVisual',color=np.array([.5,.5,.5]))
 world.scene.add(GroundPlane('/World/Floor',name='task_floor',z_position=-.065,physics_material=pm,visual_material=vis))
receiver.IsaacJointMirror._add_local_ground_plane=staticmethod(ground)
from prephysics_asset import install as install_prephysics_asset
install_prephysics_asset(receiver,Path(__file__).resolve().parent)
m=receiver.IsaacJointMirror(host='127.0.0.1',port=a.receiver_port);writer=None;subscription=None
try:
 m.setup_isaac_sim()
 from isaacsim.core.utils.stage import get_current_stage
 from isaacsim.core.utils.types import ArticulationAction
 from isaacsim.core.prims import SingleRigidPrim
 from isaacsim.sensors.camera import Camera
 from pxr import UsdGeom,UsdPhysics,PhysxSchema,UsdShade,Sdf,Gf,PhysicsSchemaTools
 from omni.physx import get_physx_simulation_interface
 from omni.physx.bindings._physx import ContactEventType
 import omni.replicator.core as rep
 import cv2
 actor_path_cache={};actor_path_stats={'calls':0,'cache_hits':0}
 def actor_path(actor):
  if not cfg['simulation'].get('cache_contact_actor_paths',False):return str(PhysicsSchemaTools.intToSdfPath(actor))
  key=int(actor);actor_path_stats['calls']+=1
  if key in actor_path_cache:
   actor_path_stats['cache_hits']+=1;return actor_path_cache[key]
  value=str(PhysicsSchemaTools.intToSdfPath(actor));actor_path_cache[key]=value;return value
 stage=get_current_stage();base='/World/reBotArm/Geometry/base_link';tool=base+'/link1/link2/link3/link4/link5/link6/gripper_end'
 root_matrix=UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(base))
 anchor=UsdPhysics.FixedJoint.Define(stage,'/World/reBotArm/Physics/base_anchor');anchor.CreateBody1Rel().SetTargets([Sdf.Path(base)])
 anchor.CreateLocalPos0Attr().Set(root_matrix.ExtractTranslation());anchor.CreateLocalRot0Attr().Set(Gf.Quatf(root_matrix.ExtractRotationQuat()))
 physics_material=UsdShade.Material.Define(stage,'/World/CablePhysics');pm=UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
 pm.CreateStaticFrictionAttr(cfg['cable']['finger_static_friction']);pm.CreateDynamicFrictionAttr(cfg['cable']['finger_dynamic_friction']);pm.CreateRestitutionAttr(0.)
 def bind(prim,material=None):UsdShade.MaterialBindingAPI.Apply(prim).Bind(physics_material if material is None else material,UsdShade.Tokens.weakerThanDescendants,'physics')
 cable_contact_material=None;cable_compliance=None;cable_contact_pm=None
 if 'compliant_contact_stiffness' in cfg['cable']:
  cable_contact_material=UsdShade.Material.Define(stage,'/World/CableContactPhysics');cable_contact_pm=UsdPhysics.MaterialAPI.Apply(cable_contact_material.GetPrim())
  cable_contact_pm.CreateStaticFrictionAttr(cfg['cable']['finger_static_friction']);cable_contact_pm.CreateDynamicFrictionAttr(cfg['cable']['finger_dynamic_friction']);cable_contact_pm.CreateRestitutionAttr(0.)
  cable_compliance=PhysxSchema.PhysxMaterialAPI.Apply(cable_contact_material.GetPrim())
  cable_compliance.CreateCompliantContactStiffnessAttr(cfg['cable']['compliant_contact_stiffness']);cable_compliance.CreateCompliantContactDampingAttr(cfg['cable'].get('compliant_contact_damping',2.))
 def cube(path,center,size,color):
  c=UsdGeom.Cube.Define(stage,path);c.CreateSizeAttr(1);c.AddTranslateOp().Set(Gf.Vec3d(*center));c.AddScaleOp().Set(Gf.Vec3d(*size));c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
  UsdPhysics.CollisionAPI.Apply(c.GetPrim());bind(c.GetPrim());return c
 cube('/World/Table',[.35,-.1,-.025],[1.3,1.1,.05],[.025,.45,.37])
 B=cfg['board'];board_z=B['thickness_m'];cube('/World/WhiteBoard',np.r_[B['center_xy_m'],board_z/2],np.r_[B['size_xy_m'],board_z],B['surface_color'])
 # Sparse printed markings help match the recorded white work mat.
 for i in range(12):
  x=B['center_xy_m'][0]+(i-5.5)*.012
  mark=UsdGeom.Cube.Define(stage,f'/World/MatMark{i}');mark.CreateSizeAttr(1);mark.AddTranslateOp().Set(Gf.Vec3d(x,B['center_xy_m'][1]-.075,board_z+.00005));mark.AddScaleOp().Set(Gf.Vec3d(.005,.0006,.0001));mark.CreateDisplayColorAttr([Gf.Vec3f(.18,.18,.18)])
 probe=json.loads((W/'kinematics_spec.json').read_text());kin=Kinematics(probe)
 lo=np.array([-2.8,-3.14,-3.14,-1.79,-1.57,-3.14,0,0]);hi=np.array([2.8,0,0,1.69,1.57,3.14,.05,.05])
 N=cfg['cable']['segments'];GI=cfg['cable']['grasp_segment_index'];region=slice(max(0,GI-1),min(N,GI+2));tcp_offset=np.array(cfg['robot']['grasp_scoring_tcp_offset_m'])
 def parameters(seed=None):
  rng=np.random.default_rng(seed if seed is not None else 100000)
  R=cfg['randomization'];C=cfg['cable'];H=cfg['hole']
  dia=C['diameter_nominal_m'] if seed is None else rng.uniform(*C['diameter_range_m'])
  yaw=0 if seed is None else np.deg2rad(rng.uniform(*R['cable_yaw_range_deg']))
  offset=np.zeros(2) if seed is None else rng.uniform(*R['cable_xy_offset_range_m'],2)
  scale=1 if seed is None else rng.uniform(*R['cable_shape_scale_range'])
  center=np.array(B['center_xy_m'])
  family='loose_loop' if seed is None else C['shape_families'][seed%len(C['shape_families'])]
  t=np.linspace(0,1,18)
  if family=='arc':
   theta=np.linspace(-.8*np.pi,.8*np.pi,18);points=np.column_stack([np.cos(theta),np.sin(theta)])
  elif family=='u_curve':points=np.array([[-.7,.8],[-.7,.1],[-.65,-.5],[-.3,-.8],[.3,-.8],[.65,-.5],[.7,.1],[.7,.8]])
  elif family=='s_curve':points=np.column_stack([2*t-1,.65*np.sin(2*np.pi*t)])
  elif family=='wavy':points=np.column_stack([2*t-1,rng.uniform(.15,.35)*np.sin(4*np.pi*t)])
  elif family=='open_loop':
   theta=np.linspace(-.15*np.pi,1.55*np.pi,18);points=np.column_stack([np.cos(theta),.8*np.sin(theta)])
  else:points=np.array(C['centerline_control_xy_m'])
  points=points-points.mean(axis=0)
  shape_points=points.copy()
  points*=C['length_nominal_m']/np.sum(np.linalg.norm(np.diff(points,axis=0),axis=1))
  rot=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
  points=points@rot.T*scale
  available=np.array(B['size_xy_m'])/2-R['board_boundary_margin_m']-np.abs(offset)
  factor=min(1.,float(np.min(available/np.maximum(np.abs(points).max(axis=0),1e-6))))
  points=points*factor+center+offset
  distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
  spline=CubicSpline(distance,points,axis=0)
  dense=spline(np.linspace(0,distance[-1],1200));arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(dense,axis=0),axis=1))]
  grid=np.linspace(0,arc[-1],N+1);xy=np.stack([np.interp(grid,arc,dense[:,i]) for i in range(2)],axis=1)
  z=np.full(N+1,board_z+dia/2+.0003)
  # Resolve the recorded loop crossing with a small smooth overpass at rest.
  for j in range(N+1):
   for i in range(j-6):
    if np.linalg.norm(xy[j]-xy[i])<dia*1.2:
     for t in range(max(0,j-3),min(N+1,j+4)):z[t]=max(z[t],board_z+dia/2+.0003+dia*np.cos((t-j)*np.pi/8))
  nodes=np.column_stack([xy,z]);length_metadata={}
  if C.get('length_range_m'):
   from wire_scene_parameters import length_preserving_nodes
   target_length=C.get('length_override_m')
   if target_length is None:target_length=C['length_nominal_m'] if seed is None else rng.uniform(*C['length_range_m'])
   nodes,length_metadata=length_preserving_nodes(shape_points,target_length,N,dia,B,offset,yaw,R['board_boundary_margin_m'])
  centers=(nodes[1:]+nodes[:-1])/2;deltas=np.diff(nodes,axis=0);lengths=np.linalg.norm(deltas,axis=1)
  quats=[]
  for direction in deltas/lengths[:,None]:
   cross=np.cross([1,0,0],direction);q=np.r_[1+direction[0],cross];q/=np.linalg.norm(q);quats.append(q)
  entry=np.array(H['entry_center_nominal_m'],float)
  hyaw=0 if seed is None else np.deg2rad(rng.uniform(*R['hole_yaw_range_deg']))
  if seed is not None:entry[:2]+=rng.uniform(*R['hole_xy_offset_range_m'],2);entry[2]+=rng.uniform(*R['hole_height_offset_range_m'])
  base_axis=np.asarray(H['axis_into_fixture_nominal'],dtype=float);c,s=np.cos(hyaw),np.sin(hyaw)
  axis=np.array([[c,-s,0],[s,c,0],[0,0,1.]])@base_axis
  clearance=np.mean(H['bore_extra_clearance_range_m']) if seed is None else rng.uniform(*H['bore_extra_clearance_range_m'])
  depth=np.mean(H['insertion_depth_target_range_m']) if seed is None else rng.uniform(*H['insertion_depth_target_range_m'])
  jitter=np.zeros(6) if seed is None else rng.uniform(-R['initial_joint_jitter_rad'],R['initial_joint_jitter_rad'],6)
  return {'seed':seed,'shape_family':family,'diameter_m':float(dia),'bore_diameter_m':float(dia+clearance),'required_depth_m':float(depth),
   'entry_m':entry.tolist(),'axis_into_fixture':axis.tolist(),'cable_offset_xy_m':offset.tolist(),'cable_yaw_rad':float(yaw),'shape_scale':float(scale),
   'nodes':nodes.tolist(),'centers':centers.tolist(),'lengths':lengths.tolist(),'quats':np.array(quats).tolist(),'joint_jitter':jitter.tolist(),**length_metadata}
 nominal=parameters();bodies=[];caps=[];joints=[];mass_apis=[]
 for i in range(N):
  path=f'/World/Cable/seg_{i:02}';c=UsdGeom.Capsule.Define(stage,path);c.CreateAxisAttr('X');c.CreateRadiusAttr(nominal['diameter_m']/2);c.CreateHeightAttr(max(.0001,nominal['lengths'][i]-nominal['diameter_m']))
  c.AddTranslateOp().Set(Gf.Vec3d(*nominal['centers'][i]));q=nominal['quats'][i];c.AddOrientOp().Set(Gf.Quatf(q[0],Gf.Vec3f(*q[1:])))
  c.CreateDisplayColorAttr([Gf.Vec3f(.018,.018,.022)]);prim=c.GetPrim();UsdPhysics.RigidBodyAPI.Apply(prim);UsdPhysics.CollisionAPI.Apply(prim)
  c.MakeInvisible()  # A smooth visual skin follows the same physical segments.
  mass=UsdPhysics.MassAPI.Apply(prim);mass.CreateMassAttr(max(.00005,cfg['cable']['density_kg_m3']*np.pi*(nominal['diameter_m']/2)**2*nominal['lengths'][i]));mass_apis.append(mass)
  rb=PhysxSchema.PhysxRigidBodyAPI.Apply(prim);rb.CreateSolverPositionIterationCountAttr(cfg['simulation'].get('solver_position_iterations',24));rb.CreateSolverVelocityIterationCountAttr(cfg['simulation'].get('solver_velocity_iterations',8));rb.CreateLinearDampingAttr(cfg['cable']['linear_damping']);rb.CreateAngularDampingAttr(cfg['cable']['angular_damping'])
  collision=PhysxSchema.PhysxCollisionAPI.Apply(prim);collision.CreateContactOffsetAttr(cfg['cable']['contact_offset_m']);collision.CreateRestOffsetAttr(0.)
  if cfg['simulation'].get('torsional_contact_radius_m',0):
   collision.CreateTorsionalPatchRadiusAttr(cfg['simulation']['torsional_contact_radius_m']);collision.CreateMinTorsionalPatchRadiusAttr(cfg['simulation']['torsional_contact_radius_m']/10)
  PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.);bind(prim,cable_contact_material)
  body=SingleRigidPrim(prim_path=path,name=f'cable_{i}');m.world.scene.add(body);bodies.append(body);caps.append(c)
  if i:
   cls=UsdPhysics.Joint if wire_mechanics.enabled(cfg['cable']) else UsdPhysics.SphericalJoint
   j=cls.Define(stage,f'/World/Cable/joint_{i:02}');j.CreateBody0Rel().SetTargets([Sdf.Path(f'/World/Cable/seg_{i-1:02}')]);j.CreateBody1Rel().SetTargets([Sdf.Path(path)])
   j.CreateLocalPos0Attr().Set(Gf.Vec3f(nominal['lengths'][i-1]/2,0,0));j.CreateLocalPos1Attr().Set(Gf.Vec3f(-nominal['lengths'][i]/2,0,0))
   if wire_mechanics.enabled(cfg['cable']):wire_mechanics.configure(j,cfg['cable'],nominal,i)
   else:
    j.CreateAxisAttr('X');j.CreateConeAngle0LimitAttr(cfg['cable']['bend_limit_deg']);j.CreateConeAngle1LimitAttr(cfg['cable']['bend_limit_deg'])
   j.CreateCollisionEnabledAttr(False);joints.append(j)
 report['wire_mechanics']={'model':cfg['cable'].get('bending_model','free_spherical_rope'),'material_calibrated':False,'nominal_EI_N_m2':cfg['cable'].get('bending_rigidity_N_m2',0.),'task_attachments':False};save()
 skin=UsdGeom.BasisCurves.Define(stage,'/World/CableVisualSkin');skin.CreateTypeAttr('cubic');skin.CreateBasisAttr('catmullRom');skin.CreateWrapAttr('nonperiodic')
 skin.CreateDisplayColorAttr([Gf.Vec3f(.015,.015,.018)]);skin.CreateWidthsAttr([nominal['diameter_m']]);skin.SetWidthsInterpolation('constant')
 # True hollow annular mesh with an unobstructed horizontal bore.
 fixture=UsdGeom.Xform.Define(stage,'/World/HorizontalFixture');fixture.AddTranslateOp();fixture.AddOrientOp()
 tube=UsdGeom.Mesh.Define(stage,'/World/HorizontalFixture/Tube');tube.CreateSubdivisionSchemeAttr('none');UsdPhysics.CollisionAPI.Apply(tube.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(tube.GetPrim()).CreateApproximationAttr('none');bind(tube.GetPrim())
 support=cube('/World/FixtureSupport',[.46,-.32,.06],[.06,.09,.12],[.92,.92,.9])
 def hole_geometry(params):
  entry=np.array(params['entry_m']);axis=np.array(params['axis_into_fixture']);cross=np.cross([0,0,1],axis);q=np.r_[1+axis[2],cross];q/=np.linalg.norm(q)
  fixture.GetPrim().GetAttribute('xformOp:translate').Set(Gf.Vec3d(*entry));fixture.GetPrim().GetAttribute('xformOp:orient').Set(Gf.Quatf(q[0],Gf.Vec3f(*q[1:])))
  outer=cfg['hole']['outer_diameter_m']/2;inner=params['bore_diameter_m']/2;L=cfg['hole']['body_length_m'];count=48;pts=[]
  for z,radius in [(0,outer),(L,outer),(0,inner),(L,inner)]:
   sides=cfg['hole'].get('front_profile_sides',0) if radius==outer else 0
   for t in np.arange(count)*2*np.pi/count:
    radius_t=radius*np.cos(np.pi/sides)/np.cos((t+np.pi/sides)%(2*np.pi/sides)-np.pi/sides) if sides else radius
    pts.append((radius_t*np.cos(t),radius_t*np.sin(t),z))
  faces=[];colors=[]
  for i in range(count):
   j=(i+1)%count
   for face,color in [([i,j,count+j,count+i],[.55,.57,.58]),([2*count+i,3*count+i,3*count+j,2*count+j],[.05,.05,.05]),
                      ([i,2*count+i,2*count+j,j],cfg['hole']['front_cap_color']),([count+i,count+j,3*count+j,3*count+i],[.35,.35,.36])]:faces.extend(face);colors.append(Gf.Vec3f(*color))
  tube.CreatePointsAttr(pts);tube.CreateFaceVertexCountsAttr([4]*(4*count));tube.CreateFaceVertexIndicesAttr(faces);tube.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set(colors)
  center=entry+axis*L/2;h=entry[2]-outer
  support.GetPrim().GetAttribute('xformOp:translate').Set(Gf.Vec3d(center[0],center[1],h/2));support.GetPrim().GetAttribute('xformOp:scale').Set(Gf.Vec3d(*cfg['hole']['support_size_xy_m'],h))
 hole_geometry(nominal)
 visual=None
 if cfg.get('visual_fidelity',{}).get('enabled'):
  from scene_visual_fidelity_repaired import VisualFidelity
  visual=VisualFidelity(stage,cfg,source_dir/'assets')
  report['robot_palette_overrides']=visual.robot_palette_overrides;save()
 for side in ['left','right']:
  prim=stage.GetPrimAtPath(tool+'/gripper_'+side);PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.);bind(prim)
 if cfg['simulation'].get('finger_collision_precision',False):
  # Refine the existing public CAD collision mesh; do not add grasp helpers.
  from pxr import Usd
  report['finger_collision_overrides']=[]
  for side in ['left','right']:
   root=stage.GetPrimAtPath(tool+'/gripper_'+side)
   for _ in range(20):
    instance=next((p for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies()) if p.IsInstance() and not p.IsInstanceProxy()),None)
    if instance is None:break
    instance.SetInstanceable(False)
   for prim in Usd.PrimRange(root):
    if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh):
     assert not prim.IsInstanceProxy()
     contact=PhysxSchema.PhysxCollisionAPI.Apply(prim);contact.CreateContactOffsetAttr(.00025);contact.CreateRestOffsetAttr(0.)
     if cfg['simulation'].get('torsional_contact_radius_m',0):
      contact.CreateTorsionalPatchRadiusAttr(cfg['simulation']['torsional_contact_radius_m']);contact.CreateMinTorsionalPatchRadiusAttr(cfg['simulation']['torsional_contact_radius_m']/10)
     decomposition=PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
     decomposition.CreateMinThicknessAttr(.00005);decomposition.CreateMaxConvexHullsAttr(64);decomposition.CreateHullVertexLimitAttr(64)
     decomposition.CreateVoxelResolutionAttr(4000000);decomposition.CreateErrorPercentageAttr(1.);decomposition.CreateShrinkWrapAttr(True)
     if cfg['simulation'].get('finger_collision_sdf',False):
      UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(PhysxSchema.Tokens.sdf)
      sdf=PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim);sdf.CreateSdfResolutionAttr(512)
     bind(prim);report['finger_collision_overrides'].append(str(prim.GetPath()))
  assert len(report['finger_collision_overrides'])==2,report['finger_collision_overrides']
  save()
 physics_hz=cfg['simulation']['physics_hz'];control_hz=cfg['simulation']['control_hz'];substeps=physics_hz//control_hz
 assert physics_hz%control_hz==0
 articulation_api=PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(base))
 if 'solver_position_iterations' in cfg['simulation']:
  articulation_api.CreateSolverPositionIterationCountAttr(cfg['simulation']['solver_position_iterations']);articulation_api.CreateSolverVelocityIterationCountAttr(cfg['simulation']['solver_velocity_iterations'])
 m.world.set_simulation_dt(physics_dt=1/physics_hz,rendering_dt=1/control_hz);m.world.reset();art=m.articulation;art.initialize()
 def gains():
  kp=np.array(cfg['simulation']['drive_kp'],dtype=float);kd=np.array(cfg['simulation']['drive_kd'],dtype=float)
  kp[6:]+=cfg['simulation'].get('rack_coupling_stiffness',0.);kd[6:]+=cfg['simulation'].get('rack_coupling_damping',0.)
  art.get_articulation_controller().set_gains(kps=kp,kds=kd)
 gains();linknames=art._articulation_view._physics_view.shared_metatype.link_names;tool_index=linknames.index('gripper_end')
 wire_pose_view=None
 if cfg['simulation'].get('batch_wire_pose_reads',False):
  from isaacsim.core.prims import RigidPrim
  wire_pose_view=RigidPrim('/World/Cable/seg_.*',name='wire_read_only_batch',reset_xform_properties=False,
                           prepare_contact_sensors=False,disable_stablization=False)
  wire_pose_view.initialize()
  assert list(wire_pose_view.prim_paths)==[f'/World/Cable/seg_{i:02}' for i in range(N)],'wire batch order mismatch'
 def wire_poses():
  if wire_pose_view is not None:
   p,q=wire_pose_view.get_world_poses();return np.asarray(p).copy(),np.asarray(q).copy()
  poses=[b.get_world_pose() for b in bodies]
  return np.array([p[0] for p in poses]),np.array([p[1] for p in poses])
 cameras={};ops={}
 for name in (['global','wrist'] if a.mode in ['collect','collect_insert'] else ['global','wrist','detail']):
  path='/World/Camera_'+name;c=Camera(prim_path=path,resolution=(960,540));c.initialize();cameras[name]=c;cam=UsdGeom.Camera(stage.GetPrimAtPath(path))
  cam.GetHorizontalApertureAttr().Set(36.);cam.GetVerticalApertureAttr().Set(20.25);cam.GetClippingRangeAttr().Set(Gf.Vec2f(.002,100.));cam.GetFocalLengthAttr().Set(24.)
  if name=='global':cam.GetFocalLengthAttr().Set(cfg['cameras']['global']['focal_length_mm_at_36mm_aperture'])
  if name=='wrist':
   if cfg.get('visual_fidelity',{}).get('enabled'):cam.GetClippingRangeAttr().Set(Gf.Vec2f(.0001,100.))
   cw=cfg['cameras']['wrist'];c.set_opencv_fisheye_properties(cx=cw['cx_px'],cy=cw['cy_px'],fx=cw['fx_px'],fy=cw['fy_px'],fisheye=cw['distortion'])
  xf=UsdGeom.Xformable(cam.GetPrim());xf.ClearXformOpOrder();ops[name]=xf.AddTransformOp()
 def look(name,eye,aim,up):
  eye=np.asarray(eye,dtype=float);aim=np.asarray(aim,dtype=float);up=np.asarray(up,dtype=float)
  if abs(np.dot((aim-eye)/np.linalg.norm(aim-eye),up/np.linalg.norm(up)))>.99:up=np.array([0.,1.,0.])
  ops[name].Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*aim),Gf.Vec3d(*up)).GetInverse())
 cg=cfg['cameras']['global'];look('global',np.array(cg['eye_m']),np.array(cg['eye_m'])+cg['forward_world'],cg['up_world'])
 def tool_pose():
  row=np.asarray(art._articulation_view._physics_view.get_link_transforms())[0,tool_index];return row[:3],rotation(np.r_[row[6],row[3:6]])
 live_views=None
 if cfg.get('live_viewports',{}).get('enabled',True):
  from live_dual_viewports import DualObservationViews
  live_views=DualObservationViews(run,cameras)
 def render():
  wire=wire_poses()[0];start=wire[0]-(wire[1]-wire[0])/2;end=wire[-1]+(wire[-1]-wire[-2])/2
  vertices=np.vstack([start,start,wire,end,end]);skin.CreatePointsAttr([Gf.Vec3f(*map(float,v)) for v in vertices]);skin.CreateCurveVertexCountsAttr([len(vertices)])
  pos,R=tool_pose();cw=cfg['cameras']['wrist'];eye=pos+R@cw['local_eye_m'];look('wrist',eye,eye+R@cw['local_forward'],R@cw['local_up'])
  if visual is not None:visual.update(pos,R)
  tcp=pos+R@tcp_offset
  if 'detail' in ops:
   if a.mode=='insert':
    ip=globals().get('insertion_camera_params',nominal);entry=np.asarray(ip['entry_m']);axis=np.asarray(ip['axis_into_fixture']);side=np.cross([0,0,1.],axis)
    look('detail',entry-axis*.09-side*.14+[0,0,.09],entry+axis*.012,[0,0,1])
   else:look('detail',tcp+[.18,.12,.15],tcp,[0,0,1])
  from render_sync import flush
  flush(globals())
  rep.orchestrator.step(rt_subframes=2,delta_time=0.,pause_timeline=False)
  if live_views is not None:live_views.after_render()
  return {name:np.asarray(c.get_rgba())[:,:,:3].astype(np.uint8) for name,c in cameras.items()}
 clock=0;recent={'left':-999,'right':-999};contact_events=0;score_contact_quality=False;max_wire_penetration=0.
 def contact(headers,data):
  global contact_events,max_wire_penetration
  for h in headers:
   if h.type==ContactEventType.CONTACT_LOST or not h.num_contact_data:continue
   pair=[actor_path(h.actor0),actor_path(h.actor1)]
   if any('/Cable/seg_' in x for x in pair):
    if score_contact_quality and any('gripper_left' in x or 'gripper_right' in x for x in pair):
     for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
      max_wire_penetration=max(max_wire_penetration,max(0.,-float(data[j].separation)))
    for side in ['left','right']:
     if any('gripper_'+side in x for x in pair):recent[side]=clock;contact_events+=1
 subscription=get_physx_simulation_interface().subscribe_contact_report_events(contact)
 def step(command):
  global clock
  coupling_k=cfg['simulation'].get('rack_coupling_stiffness',0.);coupling_d=cfg['simulation'].get('rack_coupling_damping',0.)
  if not coupling_k:
   art.apply_action(ArticulationAction(joint_positions=command))
   for _ in range(substeps):m.world.step(render=False);clock+=1
  else:
   # Implicit per-joint drives implement the missing opposed-rack differential
   # spring: F_l = kp*(q_cmd-q_l) + kc*(q_r-q_l), and conversely for F_r.
   # This couples only the robot's two jaws; the cable remains a free body.
   for _ in range(substeps):
    q=np.asarray(art.get_joint_positions());v=np.asarray(art.get_joint_velocities());target=command.copy();velocity=np.zeros(8)
    for j,other in [(6,7),(7,6)]:
     kp=cfg['simulation']['drive_kp'][j];kd=cfg['simulation']['drive_kd'][j]
     target[j]=(kp*command[j]+coupling_k*q[other])/(kp+coupling_k)
     velocity[j]=coupling_d*v[other]/(kd+coupling_d)
    art.apply_action(ArticulationAction(joint_positions=target,joint_velocities=velocity))
    m.world.step(render=False);clock+=1
 def positions():return wire_poses()[0]
 def reset(params,q0):
  global clock,contact_events,score_contact_quality,max_wire_penetration
  score_contact_quality=False;max_wire_penetration=0.;actor_path_cache.clear()
  m.world.stop();hole_geometry(params)
  if visual is not None:visual.reset(params)
  diameter=params['diameter_m']
  skin.GetWidthsAttr().Set([diameter])
  for i,c in enumerate(caps):
   c.GetRadiusAttr().Set(diameter/2);c.GetHeightAttr().Set(max(.0001,params['lengths'][i]-diameter));mass_apis[i].GetMassAttr().Set(max(.00005,cfg['cable']['density_kg_m3']*np.pi*(diameter/2)**2*params['lengths'][i]))
   # Author matching rest poses before scene reload, avoiding initial strain.
   c.GetPrim().GetAttribute('xformOp:translate').Set(Gf.Vec3d(*params['centers'][i]))
   quat=params['quats'][i];c.GetPrim().GetAttribute('xformOp:orient').Set(Gf.Quatf(quat[0],Gf.Vec3f(*quat[1:])))
   if i:
    joints[i-1].GetLocalPos0Attr().Set(Gf.Vec3f(params['lengths'][i-1]/2,0,0));joints[i-1].GetLocalPos1Attr().Set(Gf.Vec3f(-params['lengths'][i]/2,0,0))
    if wire_mechanics.enabled(cfg['cable']):wire_mechanics.configure(joints[i-1],cfg['cable'],params,i)
  m.world.reset();art.initialize();gains();actor_path_cache.clear()
  for i,b in enumerate(bodies):
   b.initialize();b.set_world_pose(position=np.array(params['centers'][i]),orientation=np.array(params['quats'][i]));b.set_linear_velocity(np.zeros(3));b.set_angular_velocity(np.zeros(3))
  art.set_joint_positions(q0);art.set_joint_velocities(np.zeros(8));clock=0;contact_events=0;recent.update(left=-999,right=-999)
  if wire_pose_view is not None:
   wire_pose_view.initialize()
   reference=[b.get_world_pose() for b in bodies];bp,bq=wire_poses()
   assert np.max(abs(bp-np.array([p[0] for p in reference])))<1e-7,'batched wire position mismatch'
   assert np.max(abs(np.abs(np.sum(bq*np.array([p[1] for p in reference]),axis=1))-1))<1e-6,'batched wire rotation mismatch'
   report['batch_pose_read_verified_resets']=report.get('batch_pose_read_verified_resets',0)+1
  for _ in range(30):step(q0)
  max_wire_penetration=0.;score_contact_quality=True
  return positions()
 def oracle_poses(params,point_override=None):
  point=np.array(params['centers'][GI] if point_override is None else point_override);direction=np.array(params['nodes'][GI+1])-params['nodes'][GI];direction[2]=0;direction/=np.linalg.norm(direction)
  down=np.array([0,0,-1.]);pinch=np.cross(direction,[0,0,1]);pinch/=np.linalg.norm(pinch);R=np.column_stack([down,pinch,np.cross(down,pinch)])
  seed=np.r_[cfg['robot']['ik_initial_guess_isaac_rad'],0,0]
  q,pe,re=kin.solve(point,R,seed,tcp_offset,lo,hi);above,ape,are=kin.solve(point+[0,0,.10],R,q,tcp_offset,lo,hi)
  assert pe<.002 and re<.20 and ape<.003 and are<.35,(pe,re,ape,are)
  return q,above
 def execute(kind,seed,params):
  global writer
  trial=run/f'{kind}_{seed:03}';trial.mkdir();(trial/'parameters.json').write_text(json.dumps(params,indent=2))
  if kind=='policy':q0=np.clip(np.r_[np.array(cfg['robot']['home_joint_positions_isaac_rad'])+params['joint_jitter'],0,0],lo,hi)
  else:
   qg,qa=oracle_poses(params);q0=np.r_[qa,.016,.016]
  initial=reset(params,q0);baseline=float(np.median(initial[region,2]));target0=initial[region].mean(axis=0)
  if kind=='oracle':qg,qa=oracle_poses(params,point_override=target0)
  result={'kind':kind,'seed':seed,'success':False,'steps':0,'max_lift_m':0.,'held_steps':0,'contact_events':0,'policy_calls':0,'policy_seconds':[],
          'wire_diameter_m':params['diameter_m'],'hole_diameter_m':params['bore_diameter_m'],'initial_target_m':target0.tolist(),'min_tcp_distance_m':999.,'bilateral_steps':0}
  assert np.isfinite(initial).all() and np.abs(initial).max()<3,'unstable settling'
  if baseline<board_z or baseline>board_z+params['diameter_m']*3:result['invalid_scene']='invalid cable settling';return result
  writer=cv2.VideoWriter(str(trial/'video.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),5,(1920,540));assert writer.isOpened()
  history=[];held=0;previous=q0.copy();chunk=None;max_steps=int(cfg['evaluation']['max_trial_sim_seconds']*30) if kind=='policy' else 330
  for i in range(max_steps):
   if (run/'STOP_REQUESTED').exists():
    result['interrupted']=True
    break
   images=None
   if kind=='policy':
    if i%16==0:
     images=render();quality={v:{'nonblack':float((images[v].mean(axis=2)>10).mean()),'std':float(images[v].std())} for v in ['global','wrist']}
     assert all(x['nonblack']>.15 and x['std']>5 for x in quality.values()),('camera_quality',quality)
     if i==0:result['camera_quality']=quality
     request_data={'seed':seed*1000+i//16}
     for v in ['global','wrist']:
      path=trial/f'input_{i:04}_{v}.jpg';cv2.imwrite(str(path),cv2.cvtColor(images[v],cv2.COLOR_RGB2BGR));request_data[v]=str(path)
     req=urllib.request.Request('http://127.0.0.1:5077',data=json.dumps(request_data).encode(),headers={'Content-Type':'application/json'})
     response=json.loads(urllib.request.urlopen(req,timeout=120).read());assert response['status']=='ok'
     if cfg['policy'].get('checkpoint_path'):
      assert Path(response['checkpoint']).resolve()==Path(cfg['policy']['checkpoint_path']).resolve(),'worker checkpoint mismatch'
     result['checkpoint_identity']={key:response.get(key) for key in ['checkpoint','training_args_sha256','stats_sha256','model_bytes']}
     chunk=np.array(response['action']);assert chunk.shape==(16,7) and np.isfinite(chunk).all()
     result['policy_calls']+=1;result['policy_seconds'].append(response['seconds'])
     with (trial/'policy_requests.jsonl').open('a') as log:log.write(json.dumps({'step':i,'request':request_data,'response':response})+'\n')
    row=chunk[i%16];desired=np.r_[-row[:6],row[6]*cfg['policy']['finger_m_per_raw_unit'],row[6]*cfg['policy']['finger_m_per_raw_unit']]
    vmax=np.r_[[cfg['simulation']['joint_velocity_rad_s']]*6,[cfg['simulation']['finger_velocity_m_s']]*2]/30
    command=np.clip(np.clip(desired,lo,hi),previous-vmax,previous+vmax)
   elif kind=='oracle':
    if i<90:command=np.r_[qa+(qg-qa)*i/89,.016,.016]
    elif i<135:command=np.r_[qg,.016*(1-(i-90)/44),.016*(1-(i-90)/44)]
    elif i<225:command=np.r_[qg+(qa-qg)*(i-135)/89,0,0]
    else:command=np.r_[qa,0,0]
   else:command=q0
   step(command);previous=command.copy();pos=positions();origin,R=tool_pose();tcp=origin+R@tcp_offset
   nearest=int(np.argmin(np.linalg.norm(pos-tcp,axis=1)));measured_region=slice(max(0,nearest-1),min(N,nearest+2))
   target=pos[measured_region].mean(axis=0)
   lift=float(np.median(pos[measured_region,2]-initial[measured_region,2]));memory=round(cfg['evaluation']['contact_memory_seconds']*physics_hz);bilateral=clock-recent['left']<=memory and clock-recent['right']<=memory;distance=float(np.linalg.norm(tcp-target))
   holding=lift>=cfg['evaluation']['lift_threshold_m'] and bilateral and distance<cfg['evaluation']['max_tcp_to_grasp_region_m'];held=held+1 if holding else 0
   result['max_lift_m']=max(result['max_lift_m'],lift);result['held_steps']=max(result['held_steps'],held);result['min_tcp_distance_m']=min(result['min_tcp_distance_m'],distance);result['bilateral_steps']+=int(bilateral)
   if held>=30:result['success']=True
   history.append(np.r_[i/30,command,np.asarray(art.get_joint_positions()),tcp,target,lift,bilateral,held])
   if i%6==0:
    images=render() if images is None else images;rgb=np.concatenate([images['global'],images['wrist']],axis=1)
    cv2.putText(rgb,f'{kind} seed={seed} t={i/30:.1f}s lift={lift:.3f}m hold={held/30:.1f}s success={result["success"]}',(15,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,70,30),2)
    cv2.putText(rgb,'VISUAL ONLY | VIDEO-INFORMED PROVISIONAL RANDOMIZED SCENE',(15,520),cv2.FONT_HERSHEY_SIMPLEX,.6,(230,60,30),1)
    writer.write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    if i in [0,90,180,300,600]:receiver.IsaacJointMirror._write_png_rgb(trial/f'frame_{i:03}.png',rgb)
   result['steps']=i+1
   if not np.isfinite(pos).all() or np.abs(pos).max()>3:result['invalid_scene']='unstable physics';break
  writer.release();writer=None;result['contact_events']=contact_events
  result['max_wire_penetration_m']=max_wire_penetration
  result['physics_quality_failed']=max_wire_penetration>params['diameter_m']/2
  if result['physics_quality_failed']:result['success']=False
  np.savez_compressed(trial/'trace.npz',trace=np.array(history));(trial/'result.json').write_text(json.dumps(result,indent=2));print('TRIAL_V2',json.dumps(result),flush=True);return result
 if a.mode in ['insert','collect_insert']:
  import learned_isaac_rollout
  learned_isaac_rollout.run(globals())
 elif a.mode=='collect':
  import grasp_data_collection
  grasp_data_collection.collect(globals())
 elif a.mode=='preview':
  home=np.r_[cfg['robot']['home_joint_positions_isaac_rad'],0,0];reset(nominal,np.clip(home,lo,hi))
  qg,qa=oracle_poses(nominal)
  for label,q in [('home',home),('approach',np.r_[qa,.016,.016]),('near_grasp',np.r_[qg,.01,.01])]:
   q=np.clip(q,lo,hi)
   art.set_joint_positions(q);art.set_joint_velocities(np.zeros(8));step(q);images=render()
   for name,img in images.items():receiver.IsaacJointMirror._write_png_rgb(run/f'{name}_{label}.png',img)
  for seed in [0,7,19]:
   par=parameters(seed);reset(par,np.r_[[-.1,-1.5,-1.2,.6,0,0],.015,.015]);images=render();receiver.IsaacJointMirror._write_png_rgb(run/f'random_seed_{seed:02}.png',images['global']);(run/f'parameters_seed_{seed:02}.json').write_text(json.dumps(par,indent=2))
  references=W/'camera_reference_poses.json'
  if references.exists():
   report['reference_pose_role']='camera framing inspection only; no training labels or policy schedule'
   for sample in json.loads(references.read_text(encoding='utf-8'))['samples']:
    raw=np.array(sample['raw_state']);q=np.clip(np.r_[-raw[:6],raw[6]*cfg['policy']['finger_m_per_raw_unit'],raw[6]*cfg['policy']['finger_m_per_raw_unit']],lo,hi)
    reset(nominal,q);images=render()
    for name,img in images.items():receiver.IsaacJointMirror._write_png_rgb(run/f'{name}_reference_{sample["frame"]:04}.png',img)
    if sample['frame'] in [219,438]:
     original_mount={key:cfg['cameras']['wrist'][key] for key in ['local_eye_m','local_forward','local_up']}
     for mount in cfg.get('camera_mount_preview_candidates',[]):
      for key in original_mount:cfg['cameras']['wrist'][key]=mount[key]
      images=render();receiver.IsaacJointMirror._write_png_rgb(run/f'wrist_mount_{mount["name"]}_{sample["frame"]:04}.png',images['wrist'])
     cfg['cameras']['wrist'].update(original_mount)
  if visual is not None and cfg.get('appearance_review_variants'):
   raw=np.array(json.loads(references.read_text(encoding='utf-8'))['samples'][1]['raw_state']);q=np.clip(np.r_[-raw[:6],raw[6]*cfg['policy']['finger_m_per_raw_unit'],raw[6]*cfg['policy']['finger_m_per_raw_unit']],lo,hi)
   reset(nominal,q)
   for variant in cfg['appearance_review_variants']:
    visual.set_variant(variant);images=render()
    for name in ['global','wrist']:receiver.IsaacJointMirror._write_png_rgb(run/f'{name}_variant_{variant["name"]}.png',images[name])
  if a.check_fixture:
   import fixture_collision_probe
   fixture_report=fixture_collision_probe.validate(globals());report['fixture_collision_probe']={k:v for k,v in fixture_report.items() if k!='tests'}
  stage.GetRootLayer().Export(str(run/'scene.usda'));report['status']='fixture_validation_failed' if a.check_fixture and not fixture_report['all_passed'] else 'preview_complete';save()
  if a.keep_open:
   reset(nominal,np.clip(home,lo,hi));render()
 else:
  report['shape_previews']=[]
  for seed in range(len(cfg['cable']['shape_families'])):
   params=parameters(seed);home=np.r_[cfg['robot']['home_joint_positions_isaac_rad'],0,0]
   reset(params,np.clip(home,lo,hi));images=render();name=f'shape_{params["shape_family"]}.png'
   receiver.IsaacJointMirror._write_png_rgb(run/name,images['global']);report['shape_previews'].append(name)
   (run/f'shape_seed_{seed:02}.json').write_text(json.dumps(params,indent=2))
  save()
  negative=execute('negative_control',0,nominal);report['validation'].append(negative);save()
  if cfg.get('validation_control'):
   # Reuse the physically qualified demonstrator instead of the legacy preset.
   # ChainMap keeps live clock/contact reads connected to the running scene.
   from collections import ChainMap
   from types import SimpleNamespace
   import grasp_data_collection
   control_run=run/'scripted_positive_controls';control_run.mkdir()
   control_cfg={**cfg,'collection':cfg['validation_control']}
   (control_run/'config.json').write_text(json.dumps(control_cfg,indent=2))
   control_report={'mode':'collect','validation_only':True,'run':str(control_run),'config_sha256':report['config_sha256']}
   def save_control():
    temp=control_run/'report.tmp';temp.write_text(json.dumps(control_report,indent=2));temp.replace(control_run/'report.json')
   scope=ChainMap({'cfg':control_cfg,'run':control_run,'report':control_report,'save':save_control,
                   'a':SimpleNamespace(trials=len(cfg['validation_control']['seeds']))},globals())
   grasp_data_collection.collect(scope)
   positives=[{**entry,'kind':'scripted_positive_control'} for entry in control_report['episodes']]
   report['validation'].extend(positives);save()
   positive_valid=len(positives)==len(cfg['validation_control']['seeds']) and all(p['success'] for p in positives)
  else:
   positive=execute('oracle',0,nominal);report['validation'].append(positive);save()
   positive_valid=not positive.get('invalid_scene') and positive['success']
  valid=not negative.get('invalid_scene') and not negative['success'] and positive_valid;report['scene_validation_passed']=valid
  if not valid:report['status']='scene_validation_failed'
  elif a.mode=='validate':
   report['status']='scene_validated'
   if cfg.get('fixture_collision_probe'):
    import fixture_collision_probe
    fixture_report=fixture_collision_probe.validate(globals());report['fixture_collision_probe']={k:v for k,v in fixture_report.items() if k!='tests'}
    if not fixture_report['all_passed']:report['status']='fixture_validation_failed';report['scene_validation_passed']=False
  else:
   for seed in cfg['randomization']['evaluation_seeds'][:a.trials]:
    result=execute('policy',seed,parameters(seed));report['trials'].append(result);save()
    if result.get('interrupted'):break
   valid_trials=[t for t in report['trials'] if not t.get('invalid_scene') and not t.get('interrupted')];report['valid_trials']=len(valid_trials);report['successes']=sum(t['success'] for t in valid_trials)
   report['conditional_simulation_success_rate']=report['successes']/len(valid_trials) if valid_trials else None;report['status']='interrupted' if any(t.get('interrupted') for t in report['trials']) else ('evaluated' if valid_trials else 'no_valid_trials')
  stage.GetRootLayer().Export(str(run/'scene.usda'));save()
 if a.keep_open:
  import omni.timeline
  timeline=omni.timeline.get_timeline_interface();timeline.pause()
  report['post_run_display']='paused final scene; scored trajectory has ended';save()
  if live_views is not None:live_views.status('Finished | paused final scene | close window to exit')
  while m.sim_app.is_running() and not (run/'CLOSE_DISPLAY').exists():
   timeline.pause();render();time.sleep(.2)
except Exception as error:
 import traceback;traceback.print_exc();report['status']='failed';report['error']=repr(error);save()
finally:
 if writer is not None:writer.release()
 subscription=None;print('VIDEO_SCENE_REPORT',run,report['status'],flush=True);m.shutdown()
