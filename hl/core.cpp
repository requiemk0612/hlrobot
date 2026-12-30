#include "policy.h"
extern "C" Policy* create(const mjModel* m,Params* params){
    return new Policy(m,*params);
}
extern "C" void init(Policy* policy,mjData* d,int ride){
    policy->mode=ride;
    auto &ik=policy->ik;
    Pose p=ride?policy->ride(d):policy->stand();
    ik.solve(p,40);
    ik.remember();
    mju_copy(d->qpos,ik.k->qpos,36);
    if(ride){
        auto a=d->qpos[47];
        d->qpos[47]+=d->qvel[45]*DT;
        ik.solve(policy->ride(d),4);
        for(int i=0;i<29;i++)d->qvel[6+i]=(ik.k->qpos[7+i]-ik.prev[i])/DT;
        d->qpos[47]=a;
        ik.solve(p,4);
    }
}
extern "C" void control(Policy* p,mjData* d){
    p->action(d,d->ctrl);
}
extern "C" void destroy(Policy* p){delete p;}
