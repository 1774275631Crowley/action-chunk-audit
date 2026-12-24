"""Learned control only. Geometry is logged for independent scoring, never fed back."""
from pathlib import Path
import collections, datetime, hashlib, json, shutil, time, traceback
import numpy as np
from diagnostic_file_io import load_npz,read_json,write_json,replace_file,STATS
from scipy.spatial.transform import Rotation
from wire_insertion_math import joint_gap

def write(p,v):
    return write_json(p,v)
def run(e):
    import cv2
    from omni.physx import get_physx_simulation_interface
    from omni.physx.bindings._physx import ContactEventType
    cfg=e['cfg'];d=cfg['isaac_learned_diagnostic'];D=Path(d['root']);folder=Path(d['trial_folder']);run=e['run']
    server=D/'server';plan=json.loads((D/'ISAAC_TEN_TRIAL_PLAN.json').read_text());trial=d['trial_index']
    assert 1<=trial<=10 and not d['training_eligible'] and cfg['policy']['use_robot_state']
    params=json.loads(Path(d['parameters']).read_text());assert hashlib.sha256(Path(d['parameters']).read_bytes()).hexdigest()==d['parameters_sha256']
    assert cfg['simulation']['physics_hz']==480 and cfg['simulation']['control_hz']==30 and e['substeps']==16
    params['tube_length_m']=cfg['hole']['body_length_m'];write(run/'parameters.json',params)
    write(folder/'runtime_pointer.json',dict(run=str(run),pid=__import__('os').getpid(),status='initializing'))
    (run/'source'/'learned_isaac_rollout.py').write_bytes(Path(__file__).read_bytes())
    e['report'].update(diagnostic_only=True,training_eligible=False,checkpoint_sha256=plan['checkpoint_sha256'],
        source_episode=d['source_episode'],source_split='train',policy_uses_current_state=True,history_inputs='actual completed applied commands',
        no_privileged_geometry_controller=True,maximum_sim_seconds=d['max_sim_seconds'])
    e['save']()
    q0=np.r_[np.asarray(cfg['robot']['home_joint_positions_isaac_rad'])+params['joint_jitter'],0.,0.]
    from ramped_joint_executor import install,enable_contact_reporting
    enable_contact_reporting(e)
    initial=e['reset'](params,q0)
    if not np.isfinite(initial).all():raise RuntimeError('Nonfinite reset scene')
    from prephysics_asset import snapshot
    snapshot(e)
    warmup=D/'render_warmup';warmup.mkdir(exist_ok=False)
    for warm_index in range(6):
        warm=e['render']()
        for warm_view in ['global','wrist']:
            im=cv2.resize(warm[warm_view],(384,384),interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(warmup/f'{warm_index:02d}_{warm_view}.jpg'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])
    write(D/'FIXED_RENDER_WARMUP.json',dict(render_calls=6,physics_not_advanced=True,render_synchronization=e['report'].get('render_synchronization'),policy_actions=0))

    raw=lambda q:np.r_[-q[:6],np.mean(q[6:])/.007]
    active=False;physical_tick=0;contact_max=0.;interval_contact=0.;recent={'left':-99999,'right':-99999};events=[]
    physics={k:[] for k in ['tick','q','v','wire_position','wire_quaternion','tcp','bilateral','penetration_m','joint_gap_m']}
    contact_log=(run/'all_contact_reports.jsonl').open('w',encoding='utf-8',buffering=65536)
    drive={k:[] for k in ['tick','joint_position_target','joint_velocity_target','velocity_target_supplied']}
    original_apply=e['art'].apply_action
    def observed_apply(action,*args,**kwargs):
        if active:
            jp=getattr(action,'joint_positions',None);jv=getattr(action,'joint_velocities',None)
            drive['tick'].append(physical_tick+1)
            drive['joint_position_target'].append(np.asarray(jp).copy())
            drive['joint_velocity_target'].append(np.asarray(jv).copy() if jv is not None else np.zeros(8))
            drive['velocity_target_supplied'].append(jv is not None)
        return original_apply(action,*args,**kwargs)
    e['art'].apply_action=observed_apply
    def contacts(headers,data):
        nonlocal contact_max,interval_contact
        if not active:return
        for header in headers:
            if header.type==ContactEventType.CONTACT_LOST or not header.num_contact_data:continue
            pair=[e['actor_path'](header.actor0),e['actor_path'](header.actor1)]
            wire=any('/Cable/seg_' in x for x in pair)
            moving=any('gripper_' in x or '/link' in x for x in pair)
            fixture=any('/HorizontalFixture' in x or '/FixtureSupport' in x for x in pair)
            support=any('/WhiteBoard' in x or '/Table' in x for x in pair)
            relevant=(wire and (moving or fixture)) or (moving and (fixture or support))
            if wire:
                for side in recent:
                    if any('gripper_'+side in x for x in pair):recent[side]=physical_tick
            if relevant:
                pen=max(max(0.,-float(data[j].separation)) for j in range(header.contact_data_offset,header.contact_data_offset+header.num_contact_data))
                contact_max=max(contact_max,pen);interval_contact=max(interval_contact,pen)
                payload=dict(tick=physical_tick,pair=pair,penetration_m=pen)
                impulses=[]
                for j in range(header.contact_data_offset,header.contact_data_offset+header.num_contact_data):
                    value=getattr(data[j],'impulse',None)
                    if value is not None:impulses.append(np.asarray(value).reshape(-1).tolist())
                if impulses:payload['raw_PhysX_report_impulses']=impulses
                contact_log.write(json.dumps(payload)+'\n')
                if len(events)<500:events.append(payload)  # Full contact stream above is not truncated.
    subscription=get_physx_simulation_interface().subscribe_contact_report_events(contacts)
    world_step=e['m'].world.step
    def checked_step(*args,**kwargs):
        nonlocal physical_tick,interval_contact
        interval_contact=0.;world_step(*args,**kwargs)
        if not active:return
        physical_tick+=1
        q=np.asarray(e['art'].get_joint_positions()).copy();v=np.asarray(e['art'].get_joint_velocities()).copy()
        centers,quats=e['wire_poses']();matrices=Rotation.from_quat(quats[:,[1,2,3,0]]).as_matrix()
        gap=joint_gap(centers,matrices,params['lengths']);origin,R=e['tool_pose']();tcp=origin+R@e['tcp_offset']
        values=[physical_tick,q,v,centers,quats,tcp,all(physical_tick-x<=120 for x in recent.values()),interval_contact,gap]
        for k,value in zip(physics,values):physics[k].append(value)
        if not np.isfinite(np.r_[q,v,centers.ravel(),quats.ravel(),tcp,gap]).all():raise RuntimeError('nonfinite_physics')
    e['m'].world.step=checked_step
    history=collections.deque(maxlen=32);control=[];video=None;started=time.monotonic();failure=None;kind=None
    request_start=0;request=0  # Fresh server starts only after actual-image admission.
    previous=q0.copy();chunk=None;active=True;captured=0
    for view in ['global','wrist']:(run/'observations'/view).mkdir(parents=True)
    try:
        video=cv2.VideoWriter(str(run/'dual_rgb.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(768,384));assert video.isOpened()
        for frame in range(int(d['max_control_frames'])):
            if (D/'STOP_DIAGNOSTIC').exists():raise RuntimeError('External diagnostic stop requested')
            assert physical_tick==frame*16
            state=np.asarray(e['art'].get_joint_positions()).copy();centers=e['positions']().copy();tick=physical_tick
            images=e['render']()
            assert physical_tick==tick and np.allclose(state,e['art'].get_joint_positions(),rtol=0,atol=1e-8)
            assert np.allclose(centers,e['positions'](),rtol=0,atol=1e-8)
            rgb={}
            for view in ['global','wrist']:
                im=images[view];assert im.shape==(540,960,3)
                path=run/'observations'/view/f'{frame:06d}.jpg'
                resized=cv2.resize(im,(384,384),interpolation=cv2.INTER_AREA)
                assert cv2.imwrite(str(path),cv2.cvtColor(resized,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])
                rgb[view]=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            if frame==0:
                checks={}
                for v in ['global','wrist']:
                    good=cv2.cvtColor(cv2.imread(str(D/'reference'/('source_'+v+'.jpg'))),cv2.COLOR_BGR2RGB)
                    bad=cv2.cvtColor(cv2.imread(str(D/'reference'/('missing_'+v+'.jpg'))),cv2.COLOR_BGR2RGB)
                    a=float(np.abs(rgb[v].astype(np.float64)-good.astype(np.float64)).mean())
                    b=float(np.abs(rgb[v].astype(np.float64)-bad.astype(np.float64)).mean())
                    checks[v]=dict(distance_to_source_MAE=a,distance_to_missing_robot_MAE=b)
                    if not a<b:raise RuntimeError('Actual initial RGB is closer to known missing-robot input than matching source: '+v)
                with np.load(D/'reference/source_state.npz',allow_pickle=False) as z:source_state=z['state']
                delta=float(np.max(np.abs(raw(state)-source_state)))
                assert delta<1e-7,'Initial physical state differs from source reference'
                write(D/'INITIAL_ACTUAL_INPUT_REVIEW.json',dict(status='passed_same_pose_reference_consistency',state_max_abs=delta,checks=checks,images={v:str(run/'observations'/v/'000000.jpg') for v in ['global','wrist']},scope='Known same-scene input consistency before first action; full trajectory still needs sampled review'))
                hold_until=time.monotonic()+1200
                while not (D/'MODEL_READY_TO_RUN.json').exists():
                    if (D/'STOP_DIAGNOSTIC').exists():raise RuntimeError('Explicit diagnostic stop')
                    if time.monotonic()>hold_until:raise RuntimeError('Scene-first model hold exceeded bound')
                    time.sleep(.25)
                assert physical_tick==0 and np.array_equal(state,np.asarray(e['art'].get_joint_positions()))
            captured+=1;video.write(cv2.cvtColor(np.hstack([rgb['global'],rgb['wrist']]),cv2.COLOR_RGB2BGR))
            state_raw=raw(state)
            if frame%4==0:
                target=server/f'request_{request:05d}.npz';temp=target.with_suffix('.tmp')
                h=list(history);n=len(h)
                with temp.open('wb') as f:np.savez(f,trial_index=trial,current_frame=frame,current_timestamp=frame/30,
                    global_rgb=rgb['global'],wrist_rgb=rgb['wrist'],state_raw=state_raw,
                    history_frame=np.asarray([x[0] for x in h],dtype=np.int64),history_timestamp=np.asarray([x[1] for x in h]),
                    history_state=np.asarray([x[2] for x in h]).reshape(n,7),history_applied_command=np.asarray([x[3] for x in h]).reshape(n,7))
                replace_file(temp,target);response=server/f'response_{request:05d}.npz';until=time.monotonic()+120
                while not response.exists():
                    assert time.monotonic()<until,'Inference timeout'
                    assert read_json(server/'status.json')['status'] not in ['failed_needs_analysis','complete']
                    time.sleep(.03)
                with load_npz(response,allow_pickle=False) as z:chunk=z['actions_raw'].copy()
                assert chunk.shape==(16,7) and np.isfinite(chunk).all();request+=1
                assert physical_tick==tick and np.array_equal(state,np.asarray(e['art'].get_joint_positions()))
            row=chunk[frame%4];desired=np.r_[-row[:6],row[6]*.007,row[6]*.007]
            command=desired.copy()  # Raw target; no joint-range or speed clipping.
            assert np.isfinite(command).all()
            control.append(dict(frame=frame,timestamp=frame/30,physics_step=physical_tick,state=state_raw.tolist(),
                requested_action_raw=row.tolist(),desired_command_isaac=desired.tolist(),
                applied_command=raw(command).tolist(),command_isaac=command.tolist(),image_order='before_action',image_std={k:float(v.std()) for k,v in rgb.items()},
                policy_chunk_index=frame//4,checkpoint_sha256=plan['checkpoint_sha256']))
            e['step'](command)
            # Only a completed physical control step becomes command history.
            history.append((frame,frame/30,state_raw.copy(),raw(command).copy()));previous=command.copy()
            if frame%30==0:
                write(folder/'runtime_pointer.json',dict(run=str(run),pid=__import__('os').getpid(),status='running',
                    frame=frame,simulated_seconds=physical_tick/480,requests=request-request_start))
        kind='bounded_rollout_complete'
    except Exception as exc:failure=repr(exc);kind='technical_error';e['report']['traceback']=traceback.format_exc()
    finally:
        active=False;e['m'].world.step=world_step;e['art'].apply_action=original_apply;subscription=None;contact_log.close()
        np.savez_compressed(run/'low_level_drive_trace.npz',**{k:np.asarray(v) for k,v in drive.items()})
        if video is not None:video.release()
        np.savez_compressed(run/'physics_trace.npz',**{k:np.asarray(v) for k,v in physics.items()},initial_wire_positions=initial)
        (run/'control_trace.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in control),encoding='utf-8')
        write(run/'contact_events.json',events)
        result=dict(status=kind,failure=failure,trial_index=trial,seed=params['seed'],shape_family=params['shape_family'],
            checkpoint_sha256=plan['checkpoint_sha256'],training_eligible=False,diagnostic_only=True,
            frames=captured,completed_steps=physical_tick//16,
            recorded_commands=len(control),physics_steps=physical_tick,simulated_seconds=physical_tick/480,
            wall_seconds=time.monotonic()-started,requests=request-request_start,
            physical_stop_gates=False,software_target_clipping=False,software_rate_limiting=False,extra_smoothing=False,
            task_success_evaluated=False,source_split='train',geometry_policy_input=False,
            pause_physics_during_inference=True,io_retry_stats=dict(STATS),initial_state_isaac=q0.tolist())
        write(run/'diagnostic_result.json',result);write(folder/'runtime_pointer.json',dict(run=str(run),status=kind,summary=result))
        e['report'].update(status=kind,diagnostic=result);e['save']()
