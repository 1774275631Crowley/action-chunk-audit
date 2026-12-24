"""Flush authored visual changes without stepping the simulation."""
import numpy as np

def flush(e):
    world=e['m'].world;art=e['art']
    q=np.asarray(art.get_joint_positions()).copy();v=np.asarray(art.get_joint_velocities()).copy()
    wp,wq=e['wire_poses']();wp=np.asarray(wp).copy();wq=np.asarray(wq).copy()
    links=np.asarray(art._articulation_view._physics_view.get_link_transforms()).copy()
    t=float(world.current_time);step=int(world.current_time_step_index)
    world.render()
    p,r=e['wire_poses']()
    differences=dict(q=float(np.max(np.abs(q-art.get_joint_positions()))),v=float(np.max(np.abs(v-art.get_joint_velocities()))),
        wire=float(np.max(np.abs(wp-p))),wire_quaternion=float(np.max(np.abs(wq-r))),
        links=float(np.max(np.abs(links-art._articulation_view._physics_view.get_link_transforms()))),
        physics_time=float(world.current_time)-t,physics_steps=int(world.current_time_step_index)-step)
    assert max(differences[k] for k in ['q','v','wire','wire_quaternion','links'])<=1e-10,differences
    assert differences['physics_time']==0 and differences['physics_steps']==0,differences
    stats=e['report'].setdefault('render_synchronization',dict(calls=0,max_differences={k:0. for k in differences}))
    stats['calls']+=1
    for k,value in differences.items():stats['max_differences'][k]=max(stats['max_differences'][k],abs(value))
