"""Free sphere probes check bore clearance and rim blocking, not task success."""
import json
import numpy as np
from pxr import UsdGeom, UsdPhysics, PhysxSchema, Gf, PhysicsSchemaTools
from isaacsim.core.prims import SingleRigidPrim
from omni.physx import get_physx_simulation_interface
from omni.physx.bindings._physx import ContactEventType


def validate(e):
    stage=e['stage']; cfg=e['cfg']; run=e['run']
    sphere=UsdGeom.Sphere.Define(stage,'/World/FixtureDiagnosticProbe')
    sphere.CreateRadiusAttr(.0025); sphere.AddTranslateOp().Set(Gf.Vec3d(5,5,1))
    sphere.CreateDisplayColorAttr([Gf.Vec3f(.9,.15,.04)])
    prim=sphere.GetPrim();UsdPhysics.RigidBodyAPI.Apply(prim);UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(.0002)
    rb=PhysxSchema.PhysxRigidBodyAPI.Apply(prim);rb.CreateDisableGravityAttr(True)
    rb.CreateLinearDampingAttr(0.);rb.CreateAngularDampingAttr(0.)
    co=PhysxSchema.PhysxCollisionAPI.Apply(prim);co.CreateContactOffsetAttr(.0001);co.CreateRestOffsetAttr(0.)
    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
    e['bind'](prim)
    body=SingleRigidPrim(prim_path=str(prim.GetPath()),name='fixture_diagnostic_probe');e['m'].world.scene.add(body)
    contacts=[]
    def contact(headers,data):
        for h in headers:
            if h.type==ContactEventType.CONTACT_LOST or not h.num_contact_data:continue
            pair=[str(PhysicsSchemaTools.intToSdfPath(h.actor0)),str(PhysicsSchemaTools.intToSdfPath(h.actor1))]
            if not any('FixtureDiagnosticProbe' in p for p in pair):continue
            for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                contacts.append({'separation_m':float(data[j].separation),'actors':pair,'impulse_norm':float(np.linalg.norm(np.asarray(data[j].impulse)))})
    subscription=get_physx_simulation_interface().subscribe_contact_report_events(contact)
    results=[]; home=np.r_[cfg['robot']['home_joint_positions_isaac_rad'],0,0]
    for diameter in [.004,.005,.006]:
        for kind in ['centered_bore','offset_rim']:
            params=e['parameters']();params['diameter_m']=diameter;params['bore_diameter_m']=diameter+.002
            sphere.GetRadiusAttr().Set(diameter/2)
            e['reset'](params,home);body.initialize()
            entry=np.array(params['entry_m']);axis=np.array(params['axis_into_fixture']);side=np.cross(axis,[0,0,1.])
            offset=0. if kind=='centered_bore' else .004
            start=entry-axis*.012+side*offset
            body.set_world_pose(position=start);body.set_linear_velocity(axis*.08);body.set_angular_velocity(np.zeros(3));contacts.clear()
            trace=[]
            for i in range(60):
                # Only initial velocity is supplied: no pose servo or attachment.
                e['step'](home);pos=np.asarray(body.get_world_pose()[0]);trace.append([float((i+1)/30),*pos.tolist(),float(np.dot(pos-entry,axis))])
            depth=max(row[-1] for row in trace);penetration=max([max(0.,-c['separation_m']) for c in contacts],default=0.)
            fixture_contacts=[c for c in contacts if any('HorizontalFixture' in p for p in c['actors'])]
            final_speed=(trace[-1][-1]-trace[-2][-1])*30
            # PhysX reports positive-separation speculative contacts inside a
            # clear bore. Those are not impacts or blockage. Check actual motion.
            passed=(depth>=cfg['hole']['body_length_m']+.005 and final_speed>.06) if kind=='centered_bore' else (depth<.001 and bool(fixture_contacts))
            passed=passed and penetration<.0005
            results.append({'kind':kind,'wire_diameter_m':diameter,'bore_diameter_m':diameter+.002,
                'offset_m':offset,'max_center_depth_m':depth,'max_penetration_m':penetration,
                'final_axial_speed_m_s':final_speed,'max_contact_impulse_norm':max([c['impulse_norm'] for c in contacts],default=0.),
                'fixture_contact_records':len(fixture_contacts),'passed':bool(passed),'trace':trace})
            body.set_linear_velocity(np.zeros(3));body.set_world_pose(position=np.array([5.,5.,1.]))
    subscription=None;sphere.MakeInvisible();UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
    report={'all_passed':all(x['passed'] for x in results),'tests':results,
        'criteria':'centered sphere exits full 120mm bore with speed >60mm/s; offset rim blocks, penetration <0.5mm; positive-separation contacts do not imply impact',
        'scope':'gravity-disabled free sphere: centered bore passes and offset rim blocks at 4/5/6mm. Not flexible cable insertion or robot success.'}
    (run/'fixture_collision_probe.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report
