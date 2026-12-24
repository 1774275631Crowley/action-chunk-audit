"""USD joint-frame forward kinematics, checked against PhysX before use."""
import numpy as np

def rotation(q):
    w,x,y,z=np.asarray(q,dtype=float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def transform(pos,quat):
    t=np.eye(4);t[:3,:3]=rotation(quat);t[:3,3]=pos;return t

class Kinematics:
    def __init__(self,probe):
        self.base='/World/reBotArm/Geometry/base_link'
        self.tool=self.base+'/link1/link2/link3/link4/link5/link6/gripper_end'
        self.base_transform=np.array(probe['base_transform'])
        self.joints=[]
        self.names=[f'joint{i}' for i in range(1,7)]+['joint_left','joint_right']
        for j in probe['joints']:
            if not j['body0'] or not j['body1']:continue
            self.joints.append((j['path'].split('/')[-1],j['body0'][0],j['body1'][0],
                transform(j['p0'],j['r0']),np.linalg.inv(transform(j['p1'],j['r1'])),j['type'],j['axis']))
    def forward(self,q):
        poses={self.base:self.base_transform.copy()};remaining=self.joints.copy()
        for _ in range(12):
            todo=[]
            for name,parent,child,t0,t1,kind,axis in remaining:
                if parent not in poses:todo.append((name,parent,child,t0,t1,kind,axis));continue
                motion=np.eye(4)
                if name in self.names:
                    value=q[self.names.index(name)];v=np.eye(3)['XYZ'.index(axis)]
                    if kind=='PhysicsRevoluteJoint':
                        motion[:3,:3]=rotation(np.r_[np.cos(value/2),v*np.sin(value/2)])
                    elif kind=='PhysicsPrismaticJoint':motion[:3,3]=v*value
                poses[child]=poses[parent]@t0@motion@t1
            if len(todo)==len(remaining):break
            remaining=todo
        assert self.tool in poses
        return poses
    def tcp(self,q,offset):
        t=self.forward(q)[self.tool];return t[:3,3]+t[:3,:3]@offset,t[:3,:3]
    def solve(self,position,orientation,initial,offset,lower,upper):
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation
        initial=np.clip(np.asarray(initial)[:6],lower[:6]+1e-6,upper[:6]-1e-6)
        def error(x):
            point,rot=self.tcp(np.r_[x,0,0],offset)
            return np.r_[(point-position)*20,Rotation.from_matrix(orientation@rot.T).as_rotvec()*.5,(x-initial)*.0001]
        result=least_squares(error,initial,bounds=(lower[:6]+1e-7,upper[:6]-1e-7),max_nfev=250,xtol=1e-10,ftol=1e-10,gtol=1e-10)
        point,rot=self.tcp(np.r_[result.x,0,0],offset)
        return result.x,float(np.linalg.norm(point-position)),float(np.linalg.norm(Rotation.from_matrix(orientation@rot.T).as_rotvec()))
