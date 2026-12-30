// Direct joint torques. The kinematic copy is only used for inverse kinematics.
#pragma once
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

using std::clamp;
using V = std::array<double,3>;
inline V operator+(V a,V b){for(int i=0;i<3;i++)a[i]+=b[i];return a;}
inline V operator-(V a,V b){for(int i=0;i<3;i++)a[i]-=b[i];return a;}
inline V operator*(V a,double k){for(auto &x:a)x*=k;return a;}
inline V read3(const double *x){return {x[0],x[1],x[2]};}
inline double bound(double x,double k){return clamp(x,-k,k);}
inline V rotate(V p,double a){
    return {p[0]*cos(a)-p[1]*sin(a),p[1]*cos(a)+p[0]*sin(a),p[2]};
}
constexpr double DT=.002, ARM=.092, RATIO=.564;
constexpr int N=48;
constexpr double TAU=2*M_PI;
struct Params {
    double variant=1, drive=1, steer=1, power=1, rise=0, kroll=0, damping=1;
};
struct Pose {
    V hip={0,0,.67};
    double lean=0, pitch=0, yaw=0;
    V limbs[4]{}, force[4]{};
    double foot_pitch[2]{};
};
inline V pedal(int i,double a){
    double s=i?-1:1;
    return {.396+s*ARM*cos(a),s*.132,.245-s*ARM*sin(a)};
}
inline V hand(int i,double turn){
    return V{.333,0,.938}+rotate({0,i?-.156:.156,0},turn);
}

struct IK {
    const mjModel *m;
    mjData *k;
    double jac[4][6*N]{}, prev[29]{};
    IK(const mjModel* model):m(model),k(mj_makeData(model)) {
        for(int i=0;i<2;i++){
            double *leg=k->qpos+7+6*i;
            leg[0]=-.7;leg[3]=1.2;leg[4]=-.5;
            double *arm=k->qpos+22+7*i;
            arm[0]=-.4;arm[1]=i?-.3:.3;arm[3]=0;
        }
    }
    ~IK(){mj_deleteData(k);}
    // Damped least squares on sole position and orientation, or palm position.
    void solve(const Pose &p,int iterations){
        mju_copy3(k->qpos,p.hip.data());
        k->qpos[19]=p.yaw;k->qpos[20]=p.lean;k->qpos[21]=p.pitch;
        for(int it=0;it<iterations;it++){
            mj_kinematics(m,k);
            mj_comPos(m,k);
            for(int j=0;j<4;j++){
                bool foot=j<2;
                int n=foot?6:7, start=foot?6+6*j:21+7*(j-2);
                int b=foot?7+j*6:23+7*(j-2);
                auto *J=jac[j];
                auto *rot=k->xmat+9*b;
                V local=foot?V{.035,0,-.035}:V{.072,0,0},x;
                mju_mulMatVec3(x.data(),rot,local.data());
                x=x+read3(k->xpos+3*b);
                mj_jac(m,k,J,J+3*N,x.data(),b);
                V delta=p.limbs[j]-x;
                double err[]={delta[0],delta[1],delta[2],(rot[5]-rot[7])*.5,
                             (rot[6]-rot[2])*.5+p.foot_pitch[foot?j:0],(rot[1]-rot[3])*.5};
                double a[49]={},rhs[7]={},dq[7];
                auto q=k->qpos+start+1;
                for(int u=0;u<n;u++){
                    double reg=foot?.000016:.00004;
                    a[u*n+u]=reg;
                    if(!foot){
                        double rest[]={-.70,(j==2?.68:-.68),0,-.22,0,.94,0};
                        rhs[u]+=reg*(rest[u]-q[u]);
                    }
                    for(int r=0;r<(foot?6:3);r++){
                        double t=J[r*N+start+u]*(r<3?1:.012);
                        rhs[u]+=t*err[r];
                        for(int v=0;v<=u;v++)a[u*n+v]+=t*J[r*N+start+v];
                    }
                }
                mju_cholFactor(a,n,1e-10);
                mju_cholSolve(dq,a,rhs,n);
                for(int u=0;u<n;u++){
                    auto lim=m->jnt_range+2*(start+u-5);
                    q[u]=clamp(q[u]+bound(dq[u],.22),lim[0]+.025,lim[1]-.025);
                }
            }
        }
    }
    void remember(){mju_copy(prev,k->qpos+7,29);}
    void command(const mjData* d,const Pose &p,double* out,const Params& par){
        solve(p,2);
        // Feedforward support wrench projected onto each chain plus joint PD.
        double load[29]={};
        for(int j=0;j<4;j++){
            for(int i=0;i<29;i++)
                for(int r=0;r<3;r++)
                    load[i]+=jac[j][r*N+6+i]*p.force[j][r];
        }
        double kp[]={2600,2600,1250,2350,950,650, 2600,2600,1250,2350,950,650,
                     1600,1600,1800, 600,520,340,510,125,110,100, 600,520,340,510,125,110,100};
        double kd[]={46,46,17,35,9,6, 46,46,17,35,9,6,
                     27,35,38, 11,10,6,8,1.8,1.7,1.7, 11,10,6,8,1.8,1.7,1.7};
        for(int i=0;i<29;i++){
            double a=k->qpos[7+i];
            double vel=bound((a-prev[i])/DT,12);
            double t=kp[i]*(a-d->qpos[7+i])+par.damping*kd[i]*(vel-d->qvel[6+i])
                     +d->qfrc_bias[6+i]+load[i];
            out[i]=bound(t,m->actuator_ctrlrange[2*i+1]);
        }
        remember();
    }
};

struct Policy {
    IK ik;
    Params par;
    int mode=0;
    double age=0, turn=0, effort=0;
    Pose pose;
    Policy(const mjModel*m,Params params):ik(m),par(params){}
    Pose stand(){
        Pose p;
        p.hip={.046,.143,.765}; p.pitch=.18;
        p.limbs[0]={.115,.244,-.0001};p.limbs[1]={.115,.068,-.0001};
        for(int i=0;i<2;i++)p.limbs[2+i]=hand(i,0)+V{0,0,-.0001};
        return p;
    }
    Pose ride(const mjData*d){
        Pose p;
        double a=d->qpos[47],v=d->qvel[35],w=d->qvel[45];
        auto rot=d->xmat+9*31;
        double yaw=atan2(rot[3],rot[0]);
        double roll=atan2(rot[7],rot[8]);
        double desired=par.variant?par.steer*bound(-.057*d->qpos[37]-.5*yaw-par.kroll*roll,.19):0;
        turn+=bound(desired-turn,.8*DT);
        effort=par.drive*par.power*bound(260*(6.95-v),205.);
        p.pitch=.02;
        for(int i=0;i<2;i++){
            double s=i?-1:1;
            p.limbs[i]=pedal(i,a+w*.001);
            p.limbs[2+i]=hand(i,turn);
            p.force[2+i]={0,0,-13};
            double tangential=std::max(0.,s*effort*(cos(a)-.95*sin(a)));
            p.force[i]={.96*tangential+15,0,-26-tangential};
        }
        return p;
    }
    void action(const mjData*d,double*out){
        age+=DT;
        pose=mode==0?stand():ride(d);
        ik.command(d,pose,out,par);
        if(par.variant<0)mju_zero(out,29);
    }
};
