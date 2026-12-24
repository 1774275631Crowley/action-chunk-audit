from task_acceptance_policy import final_retained_depth
"""Pre-action, full-rate observations for full insertion demonstrations.

Candidates remain ineligible until an independent geometry and synchronization
audit has passed. Privileged geometry is audit data, never a policy input.
"""
from pathlib import Path
import json
import time
import numpy as np


class InsertionEpisodeRecorder:
    def __init__(self, env, diagnostic_folder, seed, params):
        import cv2
        self.cv2=cv2;self.e=env;self.params=params
        from image_quality import image_std_rgb
        self.image_std=image_std_rgb if env['cfg'].get('dataset_collection',{}).get('fast_image_validation',False) else np.std
        self.fps=env['cfg']['simulation']['control_hz'];assert self.fps==30
        self.scale=env['cfg']['policy']['finger_m_per_raw_unit']
        self.storage=env['cfg'].get('dataset_collection',{})
        self.dataset=env['run']/'dataset'
        self.episode_id=f'isaac_insert_{env["run"].name}_seed_{seed:06}'
        self.folder=self.dataset/'episodes'/self.episode_id;self.folder.mkdir(parents=True)
        self.frames=self.dataset/'frames'/self.episode_id
        for view in ['global','wrist']:(self.frames/view).mkdir(parents=True)
        self.diagnostic_folder=diagnostic_folder;self.rows=[];self.actions=[];self.states=[]
        self.commands=[];self.physics_states=[];self.ticks=[];self.phases=[];self.retries=0
        self.last_images=None;self.timing_seconds={'render':0.,'image_validation':0.,'image_write':0.,'total':0.}
        (self.folder/'parameters.json').write_text(json.dumps(params,indent=2))

    def raw(self, joints):
        return np.r_[-joints[:6],joints[6:].mean()/self.scale]

    def record_pre_action(self, command, phase):
        started=time.perf_counter()
        e=self.e;index=len(self.rows);tick=e['clock']
        state=np.asarray(e['art'].get_joint_positions()).copy()
        wire_before=e['positions']().copy()
        render_started=time.perf_counter()
        for retry in range(6):
            images=e['render']()
            if all(images.get(v,np.empty(0)).shape==(540,960,3)
                   and self.image_std(images[v])>5 for v in ['global','wrist']):break
            if retry==5:raise RuntimeError('invalid pre-action camera frame after bounded retries')
            self.retries+=1
        self.timing_seconds['render']+=time.perf_counter()-render_started
        self.last_images=images
        checks_started=time.perf_counter()
        if e['clock']!=tick:raise RuntimeError('render advanced the physics clock')
        if not np.allclose(state,e['art'].get_joint_positions(),rtol=0,atol=1e-8):
            raise RuntimeError('robot moved while acquiring pre-action observations')
        if not np.allclose(wire_before,e['positions'](),rtol=0,atol=1e-8):
            raise RuntimeError('wire moved while acquiring pre-action observations')
        command=np.asarray(command).copy()
        if state.shape!=(8,) or command.shape!=(8,) or not np.isfinite(np.r_[state,command]).all():
            raise RuntimeError('invalid pre-action robot state or command')
        self.timing_seconds['image_validation']+=time.perf_counter()-checks_started
        row={'frame_index':index,'timestamp':index/self.fps,'physics_step':tick,
             'observation_order':'before_action','phase_for_audit_only':phase}
        writing_started=time.perf_counter()
        for view in ['global','wrist']:
            suffix=self.storage.get('image_format','png');assert suffix in ['png','jpg']
            path=self.frames/view/f'{index:06}.{suffix}'
            image=self.cv2.resize(images[view],(384,384),interpolation=self.cv2.INTER_AREA)
            options=[self.cv2.IMWRITE_JPEG_QUALITY,self.storage.get('jpeg_quality',95)] if suffix=='jpg' else [self.cv2.IMWRITE_PNG_COMPRESSION,3]
            if not self.cv2.imwrite(str(path),self.cv2.cvtColor(image,self.cv2.COLOR_RGB2BGR),options):
                raise RuntimeError('failed to write pre-action observation image')
            row[view]=str(path.relative_to(self.dataset)).replace('\\','/')
        self.timing_seconds['image_write']+=time.perf_counter()-writing_started
        self.rows.append(row);self.actions.append(self.raw(command));self.states.append(self.raw(state))
        self.commands.append(command);self.physics_states.append(state);self.ticks.append(tick);self.phases.append(phase)
        self.timing_seconds['total']+=time.perf_counter()-started

    def finish(self, result, expected_steps):
        count=len(self.rows)
        np.savez_compressed(self.folder/'trajectory.npz',action=np.asarray(self.actions).reshape(-1,7),
                            state=np.asarray(self.states).reshape(-1,7),command_isaac=np.asarray(self.commands).reshape(-1,8),
                            state_isaac=np.asarray(self.physics_states).reshape(-1,8),
                            timestamp=np.arange(count)/self.fps,physics_step=np.asarray(self.ticks,dtype=np.int64),
                            phase=np.asarray(self.phases))
        (self.folder/'frame_paths.json').write_text(json.dumps(self.rows,indent=2))
        entry={'episode_id':self.episode_id,'seed':self.params['seed'],'shape_family':self.params['shape_family'],
               'split':self.storage.get('seed_splits',{}).get(str(self.params['seed']),'development'),
               'task_scope':'full_wire_insert_release','success':bool(result['success']),
               'qualification_only':bool(self.storage.get('qualification_only',False)),
               'material_EI_multiplier':float(self.storage.get('material_EI_multiplier',1.0)),
               'candidate_for_training':bool(result['success'] and count==expected_steps and count>0),
               'training_eligible':False,'requires_independent_audit':True,'frames':count,
               'expected_diagnostic_steps':expected_steps,'capture_hz':self.fps,'capture_stride':1,
               'observation_order':'before_action','policy_input_views':['global','wrist'],
               'tactile_policy_input':False,'robot_state_policy_input':False,'camera_render_retries':self.retries,
               'diagnostic_folder':str(self.diagnostic_folder),'minimum_retained_depth_m':final_retained_depth(self.e['cfg'],self.params),'insertion_required_depth_m':self.params['required_depth_m'],
               'rejection_reason':result.get('rejection_reason')}
        entry['capture_timing_seconds']=self.timing_seconds.copy()
        (self.folder/'result.json').write_text(json.dumps(entry,indent=2))
        return entry
