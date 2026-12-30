// Direct joint torques. The kinematic copy is only used for inverse kinematics.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mujoco/mujoco.h>

using std::clamp;
using V = std::array<double, 3>;
inline V operator+(V a, V b) {
    for (int i = 0; i < 3; i++)
        a[i] += b[i];
    return a;
}
inline V operator-(V a, V b) {
    for (int i = 0; i < 3; i++)
        a[i] -= b[i];
    return a;
}
inline V operator*(V a, double k) {
    for (auto &x : a)
        x *= k;
    return a;
}
inline V read3(const double *x) { return {x[0], x[1], x[2]}; }
inline double bound(double x, double k) { return clamp(x, -k, k); }
inline V rotate(V p, double a) {
    return {p[0] * cos(a) - p[1] * sin(a), p[1] * cos(a) + p[0] * sin(a), p[2]};
}
constexpr double DT = .002, ARM = .092, RATIO = .564;
constexpr int N = 48;
constexpr double TAU = 2 * M_PI;
struct Params {
    double variant, drive, steer, power, rise, kroll, damping, preload, boost, offset, press, shove,
        lean, grasp, bends, bank, single, hold, cruise, exitShift, exitLean, step, back,
        liftAdvance, returnSpeed, returnPressure, exitRate, bypass;
};
struct Pose {
    V hip = {0, 0, .67};
    double lean = 0, pitch = 0, yaw = 0;
    V limbs[4]{}, force[4]{};
    double foot_pitch[2]{};
};
inline V pedal(int i, double a) {
    double s = i ? -1 : 1;
    return {.396 + s * ARM * cos(a), s * .132, .245 - s * ARM * sin(a)};
}
inline V hand(int i, double turn) {
    return V{.333, 0, .938} + rotate({0, i ? -.156 : .156, 0}, turn);
}

struct IK {
    const mjModel *m;
    mjData *k;
    double jac[4][6 * N]{}, prev[29]{};
    IK(const mjModel *model) : m(model), k(mj_makeData(model)) {
        for (int i = 0; i < 2; i++) {
            double *leg = k->qpos + 7 + 6 * i;
            leg[0] = -.7;
            leg[3] = 1.2;
            leg[4] = -.5;
            double *arm = k->qpos + 22 + 7 * i;
            arm[0] = -.4;
            arm[1] = i ? -.3 : .3;
            arm[3] = 0;
        }
    }
    ~IK() { mj_deleteData(k); }
    // Damped least squares on sole position and orientation, or palm position.
    void solve(const Pose &p, int iterations) {
        mju_copy3(k->qpos, p.hip.data());
        k->qpos[19] = p.yaw;
        k->qpos[20] = p.lean;
        k->qpos[21] = p.pitch;
        for (int it = 0; it < iterations; it++) {
            mj_kinematics(m, k);
            mj_comPos(m, k);
            for (int j = 0; j < 4; j++) {
                bool foot = j < 2;
                int n = foot ? 6 : 7, start = foot ? 6 + 6 * j : 21 + 7 * (j - 2);
                int b = foot ? 7 + j * 6 : 23 + 7 * (j - 2);
                auto *J = jac[j];
                auto *rot = k->xmat + 9 * b;
                V local = foot ? V{.035, 0, -.035} : V{.072, 0, 0}, x;
                mju_mulMatVec3(x.data(), rot, local.data());
                x = x + read3(k->xpos + 3 * b);
                mj_jac(m, k, J, J + 3 * N, x.data(), b);
                V delta = p.limbs[j] - x;
                double err[] = {delta[0],
                                delta[1],
                                delta[2],
                                (rot[5] - rot[7]) * .5,
                                (rot[6] - rot[2]) * .5 + p.foot_pitch[foot ? j : 0],
                                (rot[1] - rot[3]) * .5};
                double a[49] = {}, rhs[7] = {}, dq[7];
                auto q = k->qpos + start + 1;
                for (int u = 0; u < n; u++) {
                    double reg = foot ? .000016 : .00004;
                    a[u * n + u] = reg;
                    if (!foot) {
                        double rest[] = {-.70, (j == 2 ? .68 : -.68), 0, -.22, 0, .94, 0};
                        rhs[u] += reg * (rest[u] - q[u]);
                    }
                    for (int r = 0; r < (foot ? 6 : 3); r++) {
                        double t = J[r * N + start + u] * (r < 3 ? 1 : .012);
                        rhs[u] += t * err[r];
                        for (int v = 0; v <= u; v++)
                            a[u * n + v] += t * J[r * N + start + v];
                    }
                }
                mju_cholFactor(a, n, 1e-10);
                mju_cholSolve(dq, a, rhs, n);
                for (int u = 0; u < n; u++) {
                    auto lim = m->jnt_range + 2 * (start + u - 5);
                    q[u] = clamp(q[u] + bound(dq[u], .22), lim[0] + .025, lim[1] - .025);
                }
            }
        }
    }
    void remember() { mju_copy(prev, k->qpos + 7, 29); }
    void command(const mjData *d, const Pose &p, double *out, const Params &par) {
        solve(p, 2);
        // Feedforward support wrench projected onto each chain plus joint PD.
        double load[29] = {};
        for (int j = 0; j < 4; j++) {
            for (int i = 0; i < 29; i++)
                for (int r = 0; r < 3; r++)
                    load[i] += jac[j][r * N + 6 + i] * p.force[j][r];
        }
        double kp[] = {2600, 2600, 1250, 2350, 950,  650, 2600, 2600, 1250, 2350,
                       950,  650,  1600, 1600, 1800, 600, 520,  340,  510,  125,
                       110,  100,  600,  520,  340,  510, 125,  110,  100};
        double kd[] = {46, 46, 17, 35, 9,   6,   46,  46, 17, 35, 9, 6,   27,  35, 38,
                       11, 10, 6,  8,  1.8, 1.7, 1.7, 11, 10, 6,  8, 1.8, 1.7, 1.7};
        for (int i = 0; i < 29; i++) {
            double a = k->qpos[7 + i];
            double vel = bound((a - prev[i]) / DT, 12);
            double t = kp[i] * (a - d->qpos[7 + i]) + par.damping * kd[i] * (vel - d->qvel[6 + i]) +
                       d->qfrc_bias[6 + i] + load[i];
            out[i] = bound(t, m->actuator_ctrlrange[2 * i + 1]);
        }
        remember();
    }
};

// The labels describe the current feedback law. Every transition is triggered
// by measured pose, contacts, speed or position along the visible course.
enum Mode { Mount, Ride, Single, Recover, Brake, Dismount };

struct Policy {
    IK ik;
    Params par;
    Mode mode = Mount;
    double phaseAlongMount = 0, turn = 0, effort = 0;
    Pose pose;
    Policy(const mjModel *m, Params params) : ik(m), par(params) {}
    Pose stand() {
        Pose p;
        p.hip = {.046, .143, .765};
        p.pitch = .18;
        p.limbs[0] = {.115, .21, -.0001};
        p.limbs[1] = {.115, .068, -.0001};
        for (int i = 0; i < 2; i++)
            p.limbs[2 + i] = hand(i, 0) + V{0, 0, -.0001};
        return p;
    }
    // Smooth inverse-kinematics targets for sitting down, crossing the low
    // frame, then loading each tread. Dismount shifts weight over the left
    // foot before standing. transfer() pauses the path if support is missing.
    Pose mount(const mjData *d) {
        Pose p = stand();
        auto smooth = [](double x) {
            x = clamp(x, 0., 1.);
            return x * x * (3 - 2 * x);
        };
        double f = phaseAlongMount;
        double t = smooth(f / 1.4);
        p.hip = {.046 * (1 - smooth((f - .6) / .8)), .143 - .139 * smooth(f / 1.1),
                 .765 - .095 * t};
        p.pitch = .18 - .10 * t;
        p.lean = .04 * t;
        double lift = smooth((f - 1.4) / .5), cross = smooth((f - 1.7) / .80);
        p.hip[1] -= .004 * cross;
        p.lean += .025 * lift - .065 * cross;
        double retreat = mode == Mount ? par.back : 0;
        p.limbs[1] = p.limbs[1] + V{-(.005 + retreat) * lift, -.2 * cross, .145 * lift};
        double a = d->qpos[47];
        for (int i = 0; i < 2; i++) {
            // Start the second lift while crossing, before the shin reaches
            // the high pedal. Allow toe clearance above the actual tread.
            double early = (mode == Mount && i) ? par.liftAdvance : 0;
            double lift2 = smooth((f - (i ? 2.26 - early : 2.65)) / .65);
            double swing = smooth((f - (i ? 2.93 : 3.32)) / .73);
            double lower = smooth((f - (i ? 3.72 : 4.07)) / .48);
            V target = pedal(i, a);
            double top = .325;
            if (mode == Mount && par.step > 0)
                top = std::max(top, target[2] + par.step);
            p.limbs[i][2] += lift2 * (top - p.limbs[i][2]);
            p.limbs[i] = p.limbs[i] * (1 - swing) + target * swing;
            p.limbs[i][2] += (top - target[2]) * swing * (1 - lower);
            p.foot_pitch[i] = .36 * lift2 * (1 - smooth((f - (i ? 3.16 : 3.55)) / .42));
            p.force[i] = {0, 0, -12 * lower};
        }
        p.pitch -= .06 * smooth((f - 2.3) / 1.7);
        if (mode == Dismount) {
            double rise = smooth((1.75 - f) / .55) * smooth(f / .88);
            p.hip[1] += par.exitShift * rise;
            p.lean -= par.exitLean * rise;
        }
        for (int i = 0; i < 2; i++)
            p.force[i + 2] = {0, 0, -16};
        return p;
    }
    double unload = 0;
    double path[3]{}, seenX[2] = {-100, -100}, side[2]{};
    bool bendVisible = false;
    double targetSpeed = 6.95, soloTime = 0, raised = 0, goal = 0, still = 0;
    Pose ride(const mjData *d) {
        Pose p;
        double a = d->qpos[47], v = d->qvel[35], w = d->qvel[45];
        auto rot = d->xmat + 9 * 31;
        double yaw = atan2(rot[3], rot[0]);
        double roll = atan2(rot[7], rot[8]);
        // Preview heading and curvature. Steer towards a fall to bring the
        // ground support back underneath the center of mass.
        double aim = atan2(path[2] - path[0], 5.);
        double curve = (path[0] + path[2] - 2 * path[1]) / 6.25;
        double desired = par.variant ? par.steer * bound(.075 * (path[1] - d->qpos[37]) +
                                                             .56 * (aim - yaw) + 1.16 * curve -
                                                             par.kroll * (roll + .13 * d->qvel[38]),
                                                         .19)
                                     : 0;
        turn += bound(desired - turn, .8 * DT);
        if (d->qpos[36] > 72 && bendVisible)
            targetSpeed = par.bends;
        if (d->qpos[36] > 161)
            targetSpeed = par.cruise;
        if (d->qpos[36] >= 175 && d->qpos[36] < 188 && v > 3.65 && mode == Ride)
            mode = Single;
        if (mode == Single) {
            raised = std::min(1., raised + DT * 2);
            if (raised >= 1. && v > 3.55)
                soloTime += DT;
            if (soloTime > 3.16)
                mode = Recover;
        } else if (mode == Recover)
            raised = std::max(0., raised - DT * 1.9);
        double x = d->qpos[36];
        if (x >= 210 && mode < Brake) {
            mode = Brake;
            goal = TAU * round((a + (233. - x) / RATIO) / TAU);
        }
        // Negative pedal work slows the fixed-gear drivetrain. Approach
        // the nearest level crank at the stop point with v² = 2 a s.
        double remaining = (goal - a) * RATIO;
        if (mode == Recover && par.returnSpeed > 0)
            targetSpeed = par.returnSpeed;
        if (mode == Brake)
            targetSpeed = sqrt(std::max(0., .88 * remaining));
        effort = par.drive * par.power * bound(260 * (targetSpeed - v), 205.);
        if (mode == Brake) {
            effort = bound(320 * (targetSpeed - v) - 125., 235.);
            if (remaining < 1.)
                effort = bound(280 * remaining - 300 * v, 235.);
        }
        p.pitch = .02;
        p.hip[1] = par.rise;
        p.lean = bound(-par.bank * curve, .28);
        double lift = raised * raised * (3 - 2 * raised);
        if (par.drive == 0)
            unload = std::min(1., unload + DT * 2.5);
        if (mode == Single)
            effort = par.single;
        for (int i = 0; i < 2; i++) {
            double s = i ? -1 : 1;
            p.limbs[i] = pedal(i, a + w * .001 +
                                      (mode == Brake ? bound(.3 * (goal - a) - .14 * v, .11) *
                                                           clamp(1. - remaining, 0., 1.)
                                                     : par.offset * clamp(1.0 - v, 0., 1.)));
            double fast = clamp(v - 4, 0., 1.);
            if (d->qpos[36] > 170)
                fast = par.hold;
            if (mode == Recover && par.returnPressure > 0)
                fast += (par.returnPressure - fast) * (1 - lift);
            p.limbs[i][0] += par.shove * .001 * fast;
            p.limbs[i][2] -= par.press * .001 * fast;
            p.pitch += .5 * par.lean * fast;
            p.limbs[2 + i] = hand(i, turn);
            p.limbs[2 + i][2] -= par.grasp * .001 * fast;
            p.force[2 + i] = {0, 0, -13};
            // Project a forward/down force onto each crank tangent. During
            // launch an extra fore-aft pair carries it across dead center.
            double tangential = std::max(0., s * effort * (cos(a) - .95 * sin(a)));
            p.force[i] = {.96 * tangential + par.preload -
                              s * sin(a) * par.boost * (mode == Brake ? 0 : clamp(1 - v, 0., 1.)),
                          0, -11 - par.preload - tangential};
            if (i == 1 && lift > 0) {
                p.limbs[i] = p.limbs[i] * (1 - lift) + V{.305, -.12, .437} * lift;
                p.force[i] = p.force[i] * (1 - lift);
                p.foot_pitch[i] = .24 * lift;
            }
            if (par.drive == 0) {
                p.force[i] = {0, 0, 0};
                p.limbs[i] = pedal(i, a) * (1 - unload) + V{.335, s * .12, .375} * unload;
            }
        }
        return p;
    }
    // A geometric path parameter for the transfer. Contact and measured
    // progress decide whether each load transfer can proceed.
    void transfer(const mjData *d) {
        bool onSeat = false, leftGround = false, rightGround = false, l = false, r = false;
        for (int j = 0; j < d->ncon; j++) {
            auto &c = d->contact[j];
            if (c.dist > 0)
                continue;
            int a = ik.m->geom_bodyid[c.geom[0]], b = ik.m->geom_bodyid[c.geom[1]];
            if (a > b)
                std::swap(a, b);
            if (a == 1 && b == 31)
                onSeat = true;
            if (a == 0 && b == 7)
                leftGround = true;
            if (a == 0 && b == 13)
                rightGround = true;
            if (a == 7 && b == 37)
                l = true;
            if (a == 13 && b == 38)
                r = true;
        }
        V feet[2];
        for (int i = 0; i < 2; i++) {
            V rel = read3(d->site_xpos + 3 * i) - read3(d->qpos + 36);
            mju_mulMatTVec3(feet[i].data(), d->xmat + 9 * 31, rel.data());
        }
        if (mode == Mount) {
            // Do not lift the inside leg before sitting, or the outside leg
            // while the inside leg is still on the same side of the tube.
            if (phaseAlongMount >= 1.39 && phaseAlongMount < 1.41 && (!onSeat || d->qpos[2] > .681))
                return;
            if (phaseAlongMount >= 2.55 && phaseAlongMount < 2.57 && feet[1][1] > -.09)
                return;
            if (phaseAlongMount >= 4.54) {
                if (l && r && !leftGround && !rightGround && onSeat)
                    mode = Ride;
                return;
            }
            phaseAlongMount += DT;
        } else {
            if (phaseAlongMount <= 2.65 && phaseAlongMount > 2.63 && !leftGround)
                return;
            if (phaseAlongMount <= 1.4 && phaseAlongMount > 1.38 &&
                (feet[1][1] < .04 || feet[1][2] > .015))
                return;
            phaseAlongMount = std::max(0., phaseAlongMount - DT * par.exitRate);
        }
    }
    void action(const mjData *d, double *out) {

        if (mode == Brake) {
            if (fabs(d->qvel[35]) < .03 && fabs(goal - d->qpos[47]) < .32)
                still += DT;
            else
                still = 0;
            if (still > .45) {
                mode = Dismount;
                phaseAlongMount = 4.55;
            }
        }
        if (par.variant < 0) {
            mju_zero(out, 29);
            return;
        }
        if (mode == Mount || mode == Dismount)
            transfer(d);
        pose = mode == Mount || mode == Dismount ? mount(d) : ride(d);
        ik.command(d, pose, out, par);
    }
};
