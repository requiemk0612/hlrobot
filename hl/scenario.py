"""One seed tree per experiment. Visible map is independent of policy feedback."""
from dataclasses import dataclass, asdict
import secrets
import numpy as np
from .rules import RULES as R

SPLITS=('train','validation','test','stress')

@dataclass(frozen=True)
class Scenario:
    seed: int
    split: str
    family: int
    pattern: int
    grade: float
    bend: float
    gates: tuple
    obstacles: tuple
    grip: tuple
    x: float
    y: float
    heading: float
    phase: float
    tilt: float
    speed: float

    @property
    def difficulty(self):
        return 'hard' if self.grade>.0345 or self.bend>2.38 else 'moderate'

def generate(master,split,count,rolling=False):
    part=SPLITS.index(split)
    for stream in np.random.SeedSequence([master,part,0]).spawn(count):
        seed=int(stream.generate_state(1,np.uint64)[0])
        a,b=np.random.SeedSequence(seed).spawn(2)
        u,v=np.random.default_rng(a),np.random.default_rng(b)
        scale=1.6 if split=='stress' else 1.
        family=4*int(u.integers(0,32))+part
        pattern=4*int(u.integers(0,32))+part
        motion=(u.uniform(*R.moving_amplitude),u.uniform(*R.moving_hz),u.uniform(-np.pi,np.pi))
        obstacles=[]
        for j,x in enumerate(R.obstacle_x):
            side=(1 if (pattern//4)%2 else -1)*(-1)**j
            moving=j==(pattern//8)%2
            obstacles.append((x+u.uniform(-R.obstacle_jitter,R.obstacle_jitter),
                              side,*(motion if moving else (0.,0.,0.))))
        # Interleaved disjoint bands reserve whole families of approach and sweep.
        bend=R.bend_range[0]+(family+u.random())/128*np.ptp(R.bend_range)
        pos=v.uniform(*R.grip_x)
        yield Scenario(seed,split,family,pattern,u.uniform(*R.grade_range),float(bend),
                       tuple(x+u.uniform(-R.gate_jitter,R.gate_jitter) for x in R.gate_x),
                       tuple(obstacles),(pos,pos+v.uniform(*R.grip_length),
                                        v.uniform(*R.grip)/scale),
                       u.uniform(-.25,.25),u.uniform(-R.offset,R.offset)*scale,
                       u.uniform(-R.heading,R.heading)*scale,
                       u.uniform(-R.initial_phase,R.initial_phase)*scale,
                       u.uniform(-R.initial_tilt,R.initial_tilt)*scale,
                       u.uniform(*R.drill_rolling) if rolling else 0.)

def master_seed():
    return secrets.randbits(128)
