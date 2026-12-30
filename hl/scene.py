"""Build a two-free-body scene. Only the G1's joints have motors."""
import math
from pathlib import Path
from xml.etree import ElementTree as ET
import mujoco as mj
import numpy as np
from .rules import RULES as R

ROOT = Path(__file__).resolve().parents[1]
SPEED = np.array([32,20,32,20,30,30]*2 + [32,30,30] + [37]*5+[22]*2+[37]*5+[22]*2)
TORQUE = np.array([88,139,88,139,35,35]*2 + [88,35,35] + ([25]*5+[5,5])*2)
RADIUS, GEAR, ARM = .24, 2.35, .092
CRANK = np.array([.396,0,.232])
HANDLE = np.array([.333,0,.938])
SADDLE = .53
SEATED = SADDLE + .14
PEDAL_Y, GRIP_Y = .132, .156
# Collision classes. No filtering between human and bicycle.
FLOOR, HUMAN, FRAME, TIRE, DRIVE, LINK = (1,2,4,8,16,32)
STEEL, SKY, DARK, AMBER, MINT = ('.30 .36 .42 1','.30 .66 .94 1','.10 .13 .16 1','.97 .52 .10 1','.05 .60 .50 1')

def vec(x):
    return ' '.join(map(str,x))

def add(parent,tag,**kwargs):
    return ET.SubElement(parent,tag,{k:vec(v) if isinstance(v,(list,tuple,np.ndarray)) else str(v)
                                    for k,v in kwargs.items()})

def shape(b,name,kind,size,pos=None,group=HUMAN,color=STEEL,mu=1.,**kw):
    mask = {FLOOR:62, HUMAN:FLOOR|FRAME|TIRE|DRIVE|LINK,
            FRAME:FLOOR, TIRE:FLOOR|DRIVE, DRIVE:FLOOR, LINK:FLOOR}
    if pos is not None:
        kw['pos'] = pos
    return add(b,'geom',name=name,type=kind,size=size,contype=group,
               conaffinity=mask[group],rgba=color,friction=[mu,.003,.0001],
               **kw)

def rod(b,name,a,c,r,group=HUMAN,color=STEEL):
    return shape(b,name,'capsule',r,group=group,color=color,fromto=[*a,*c])

def sphere(b,name,p,r,**kw):
    return shape(b,name,'sphere',r,p,**kw)

def robot(root,world):
    base = ET.parse(ROOT/'assets/g1/g1.xml').find('worldbody/body')
    base.attrib.pop('childclass')
    world.append(base)
    for b in base.iter('body'):
        for e in list(b):
            if e.tag in ('geom','site'):
                b.remove(e)
    def body(name):
        return base.find(f".//body[@name='{name}_link']")
    for s in ('left','right'):
        def link(part):
            return body(f'{s}_{part}')
        sign = 1 if s=='left' else -1
        sphere(link('hip_pitch'),s+'_hip',[0,sign*.036,-.03],.040,color=DARK)
        rod(link('hip_roll'),s+'_thigh_top',[0,0,0],[.019,0,-.115],.045)
        rod(link('hip_yaw'),s+'_thigh',[0,0,0],[-.078,0,-.177],.044,color=SKY)
        rod(link('knee'),s+'_shin',[0,0,0],[0,0,-.282],.039)
        foot=link('ankle_roll')
        shape(foot,s+'_shoe','box',[.089,.036,.021],[.035,0,-.014],mu=1.3,color=DARK)
        add(foot,'site',name=s+'_sole',size=.004,pos=[.035,0,-.035])
        rod(link('shoulder_roll'),s+'_upper',[0,0,0],[0,0,-.103],.035,color=SKY)
        rod(link('shoulder_yaw'),s+'_bicep',[0,0,0],[.016,0,-.08],.032,color=SKY)
        rod(link('elbow'),s+'_forearm',[0,0,0],[.17,0,-.01],.028)
        hand=link('wrist_yaw')
        rod(hand,s+'_wrist',[0,0,0],[.071,0,0],.017)
        sphere(hand,s+'_palm',[.072,0,0],.032,mu=1.25,color=DARK)
        add(hand,'site',name=s+'_hand',size=.004,pos=[.072,0,0])
    rod(base,'seat_contact',[-.02,-.053,-.075],[-.02,.053,-.075],.065,color=DARK)
    torso=body('torso')
    shape(torso,'chest','box',[.078,.098,.123],[0,0,.15],color=SKY)
    sphere(torso,'head',[.01,0,.366],.096,color=DARK)
    motors=add(root,'actuator')
    for j,cap in zip(base.iter('joint'),TORQUE,strict=True):
        assert float(j.get('actuatorfrcrange').split()[1]) >= cap
        j.set('actuatorfrcrange',vec([-cap,cap]))
        j.set('armature','.01')
        j.set('frictionloss','.3')
        add(motors,'motor',name=j.get('name'),joint=j.get('name'),ctrlrange=[-cap,cap])
    return base

def bike(root,world):
    b=add(world,'body',name='bike')
    add(b,'freejoint',name='chassis')
    add(b,'inertial',pos=[.196,0,.34],mass=7.5,diaginertia=[.50,1.58,1.25])
    def tube(name,p,q,r=.018):
        rod(b,name,p,q,r,FRAME,MINT)
    tube('stay',[-.32,0,.24],[-.05,0,.49])
    tube('seatpost',[-.04,0,.51],[-.04,0,.071])
    tube('low',[-.04,0,.071],[.384,0,.071])
    tube('bracket',[.384,0,.071],CRANK)
    tube('down',CRANK,[.794,0,.447])
    tube('stem',[.794,0,.447],[.65,0,.878])
    tube('reach',[.65,0,.878],[.333,0,.878],.016)
    shape(b,'saddle','box',[.050,.038,.024],[-.037,0,SADDLE-.024],FRAME,DARK,mu=1.15)
    shape(b,'back','box',[.018,.082,.096],[-.103,0,SADDLE+.083],FRAME,DARK,mu=.70)
    eq=add(root,'equality')
    def couple(j1,j2,ratio):
        add(eq,'joint',joint1=j1,joint2=j2,polycoef=[0,ratio,0,0,0],
            solref=[.003,1],solimp=[.998,.998,.001])
    def hinge(base,name,p,axis,mass,diag,damp,**kw):
        h=add(base,'body',name=name,pos=p)
        add(h,'inertial',pos=[0,0,0],mass=mass,diaginertia=diag)
        add(h,'joint',name=name,axis=axis,damping=damp,**kw)
        return h
    def wheel(base,name,p):
        w=hinge(base,name,p,[0,1,0],1.35,[.029,.055,.029],.019)
        shape(w,name+'_tire','cylinder',[RADIUS,.035],[0,0,0],TIRE,DARK,
              quat=[1,1,0,0],priority=1,mu=1.05)
        for i in range(4):
            x,z=.222*math.cos(i*math.pi/4),.222*math.sin(i*math.pi/4)
            add(w,'geom',type='capsule',size=.006,fromto=[-x,.036,-z,x,.036,z],
                contype=0,conaffinity=0,rgba=STEEL)
    wheel(b,'rear',[-.32,0,RADIUS])
    fork=hinge(b,'fork',[.845,0,.45],[0,0,1],.68,[.022,.022,.006],.28,range=[-.52,.52])
    rod(fork,'blade',[0,0,0],[-.025,0,-.21],.018,LINK)
    wheel(fork,'front',[-.025,0,-.21])
    bar=hinge(b,'bar',HANDLE,[0,0,1],.45,[.009,.002,.01],.38,stiffness=.9)
    rod(bar,'handle',[0,-.208,-.053],[0,.208,-.053],.013,LINK)
    couple('fork','bar',1)
    crank=hinge(b,'crank',CRANK,[0,1,0],.62,[.008,.006,.01],.04)
    couple('rear','crank',GEAR)
    rod(crank,'spindle',[0,-.054,0],[0,.054,0],.010,DRIVE)
    for side,i in [('left',1),('right',-1)]:
        y=GRIP_Y*i
        shape(bar,side+'_grip','box',[.049,.046,.012],[0,y,-.044],LINK,AMBER,mu=1.2)
        for k in [-1,1]:
            shape(bar,side+'_lip'+str(k),'box',[.009,.047,.014],[k*.043,y,-.026 if k==1 else -.037],LINK,DARK)
        rod(crank,side+'_arm',[0,i*.054,0],[i*ARM,i*.054,0],.010,DRIVE)
        name=side+'_pedal'
        rod(crank,side+"_axle",[i*ARM,i*.054,0],[i*ARM,i*.080,0],.008,DRIVE)
        h=hinge(crank,name,[i*ARM,i*PEDAL_Y,0],[0,1,0],.21,[.0004,.0007,.001],.002)
        shape(h,side+'_tread','box',[.092,.058,.013],[0,0,0],DRIVE,AMBER,mu=1.4)
        # Passive 1:1 counter-rotation like paired sprockets on a timing belt.
        couple(name,'crank',-1)

def model(grade=.035, *, bicycle_only=False):
    root=ET.Element('mujoco',model='HL city bicycle')
    add(root,'compiler',angle='radian',autolimits='true')
    add(root,'option',timestep=R.dt,integrator='implicitfast',cone='elliptic',
        impratio=50,iterations=15,tolerance=1e-9)
    add(add(root,'default'),'geom',solref=[.004,1],solimp=[.93,.98,.001])
    w=add(root,'worldbody')
    add(w,'light',pos=[0,0,5],dir=[.4,-.3,-1],directional='true')
    shape(w,'ground','plane',[0,0,.1],[0,0,0],FLOOR,'.67 .70 .74 1')
    a,b,c=R.hill
    for j,(u,v,g) in enumerate([(a,b,grade),(b,c,-grade)]):
        angle=-math.atan(g)
        length=(v-u)/math.cos(angle)
        thick=.08
        shape(w,'slope'+str(j),'box',[length/2,12,thick],
              [(u+v)/2-thick*math.sin(angle),0,(b-a)*grade/2-thick*math.cos(angle)],
              FLOOR,'.64 .67 .72 1',euler=[0,angle,0])
    if not bicycle_only:
        robot(root,w)
    bike(root,w)
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
