"""Compile and call the headless controller against the installed MuJoCo wheel."""
import ctypes as ct
from dataclasses import dataclass, astuple
import subprocess
from .scene import *

@dataclass
class Params:
    variant: float=1
    drive: float=1
    steer: float=1
    power: float=1
    rise: float=0
    kroll: float=0
    damping: float=.24

def build():
    path=Path(mj.__file__).parent
    source=ROOT/'hl'
    target=source/'core.so'
    if not target.exists() or max((source/file).stat().st_mtime for file in ('core.cpp','policy.h'))>target.stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-fPIC','-O3','-shared','-I'+str(path/'include'),
                        str(source/'core.cpp'),str(path/('libmujoco.so.'+mj.__version__)),
                        '-o',str(target)],check=True)
    lib=ct.CDLL(str(target))
    pointer=ct.c_void_p
    lib.create.argtypes=[pointer,pointer]
    lib.create.restype=pointer
    lib.destroy.argtypes=[pointer]
    lib.init.argtypes=[pointer,pointer,ct.c_int]
    lib.control.argtypes=[pointer,pointer]
    return lib

lib=build()
class Session:
    def __init__(self,s,params=Params(),m=None):
        self.m=m or model(s.grade)
        m=self.m
        self.d=d=mj.MjData(m)
        mj.mj_resetData(m,d)
        self.p=lib.create(m._address,np.array(astuple(params),float).ctypes.data_as(ct.c_void_p))
        a=s.phase
        w=s.speed/(RADIUS*GEAR)
        d.qpos[43:]=[GEAR*a,0,GEAR*a,0,a,-a,-a]
        d.qvel[41:]=[GEAR*w,0,GEAR*w,0,w,-w,-w]
        mj.mj_forward(m,d)
        lib.init(self.p,d._address,int(bool(w)))
        origin=np.array([s.x,s.y,0.])
        c,r=math.cos(s.heading/2),math.sin(s.heading/2)
        y=np.array([c,0.,0.,r])
        tilt=np.array([math.cos(s.tilt/2),math.sin(s.tilt/2),0.,0.])
        q=np.zeros(4)
        mj.mju_mulQuat(q,y,tilt)
        d.qpos[36:39]=origin
        d.qpos[38]=.035*abs(math.sin(s.tilt))-.00003
        d.qpos[39:43]=q
        qr=q if w else y
        mj.mju_rotVecQuat(d.qpos[:3],d.qpos[:3].copy(),qr)
        d.qpos[:3]+=origin
        d.qpos[3:7]=qr
        d.qvel[35:38]=d.qvel[:3]=[s.speed*math.cos(s.heading),s.speed*math.sin(s.heading),0]
        mj.mj_forward(m,d)
    def __del__(self):
        if getattr(self,'p',None):lib.destroy(self.p)
