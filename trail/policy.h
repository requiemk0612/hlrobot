#pragma once
#include "../hl/policy.h"

// Public onboard observations, with all distances in the local route frame.
struct Window {
    double distance, center, velocity, omega, light;
};
struct Vision {
    double station, cross, heading, curvature, untilBend, afterBend, toLedge;
    Window seen[5]{};
    int count = 0;
};
struct Gains {
    double corner, traverse, ledge, feed, bank, preview, cross, yaw, anticipate, sensing, sync,
        balance, aimPad, brakeAt, exitDamping, returnLead, holdTime, supportDamping, footBias;
};

struct Rider {
    Policy &base;
    const Gains &g;
    double waist = 0;
    double lastBarrier = -1000, lastTarget = 0, filtered = 0, lateral = 0;
    double intercept(const Window &w, double speed) {
        if (!w.omega)
            return w.center + g.aimPad * w.light;
        // Integrate the measured harmonic motion over estimated time to arrival.
        double phase = w.omega * g.anticipate * w.distance / speed;
        return w.center * cos(phase) + w.velocity / w.omega * sin(phase);
    }
    // Superpose smooth lateral excursions. After passing an opening retain its
    // last observed target just long enough to steer the rear wheel through.
    void plan(const Vision &obs, double v, double &slope, double &curve) {
        filtered += .012 * (v - filtered);
        double offset[3]{};
        auto add = [&](double distance, double target) {
            for (int i = 0; i < 3; i++) {
                double u = bound((distance + (1 - i) * 2.5) / 16., 1.);
                offset[i] += target * .5 * (1 + cos(M_PI * u));
            }
        };
        if (lastBarrier < obs.station)
            add(lastBarrier - obs.station, lastTarget);
        for (int j = 0; j < obs.count; j++) {
            auto w = obs.seen[j];
            double target = g.sensing * intercept(w, std::max(1.5, filtered));
            add(w.distance, target);
            // Remember the crossing only when the chassis reaches the plane.
            if (w.distance < .025) {
                lastBarrier = obs.station + w.distance;
                lastTarget = target;
            }
        }
        lateral = offset[1];
        slope = atan2(offset[2] - offset[0], 5.);
        curve = obs.curvature + (offset[0] + offset[2] - 2 * offset[1]) / 6.25;
    }

    void act(const Vision &obs, const mjData *d, double *out) {
        auto &par = base.par;
        auto &mode = base.mode;
        if (mode == Dismount && g.exitDamping > 0) {
            base.transfer(d);
            Pose target = base.mount(d);
            // Shift the torso back over the feet if the bike starts to tip
            // during the final transfer. Avoid feeding high-frequency rate
            // changes directly into the derivative term in the joint PD.
            const double *rot = d->xmat + 9 * 31;
            double roll = atan2(rot[7], rot[8]);
            double ramp = clamp((1.7 - base.phaseAlongMount) / .55, 0., 1.);
            double correction = bound(g.exitDamping * (roll + .26 * d->qvel[38]), .13);
            waist += .025 * (ramp * correction - waist);
            target.lean -= waist;
            base.ik.command(d, target, out, par);
            return;
        }
        if (par.variant < 0 || mode == Mount || mode == Dismount) {
            base.action(d, out);
            return;
        }
        auto rot = d->xmat + 9 * 31;
        double yaw = atan2(rot[3], rot[0]);
        double roll = atan2(rot[7], rot[8]);
        double v = cos(yaw) * d->qvel[35] + sin(yaw) * d->qvel[36];
        double a = d->qpos[47], w = d->qvel[45];
        auto &goal = base.goal;
        auto &still = base.still;
        if (mode == Brake) {
            still = fabs(v) < .03 && fabs(goal - a) < .32 ? still + DT : 0;
            if (still > .45) {
                mode = Dismount;
                base.phaseAlongMount = 4.55;
                base.action(d, out);
                return;
            }
        }
        auto &turn = base.turn;
        auto &targetSpeed = base.targetSpeed;
        auto &raised = base.raised;
        auto &soloTime = base.soloTime;
        auto &effort = base.effort;
        auto &unload = base.unload;
        double slope, curve;
        plan(obs, v, slope, curve);
        double heading = remainder(obs.heading - yaw, TAU);
        double desired =
            par.steer * bound(g.cross * (lateral - obs.cross) + g.yaw * (heading + slope) +
                                  g.feed * curve - par.kroll * (roll + .13 * d->qvel[38]),
                              .28);
        turn += bound(desired - turn, .8 * DT);
        if (obs.station > 72)
            targetSpeed = g.corner;
        if (obs.afterBend >= 0 && obs.untilBend > 12)
            targetSpeed = g.traverse;
        if (obs.toLedge < 10 && obs.toLedge > -7)
            targetSpeed = g.ledge;
        double x = obs.afterBend;
        if (obs.untilBend > 0)
            x = -1000;
        if (x >= 2)
            targetSpeed = par.cruise;
        if (x >= 22 && x < 35 && v > 3.65 && mode == Ride &&
            (g.sync < 0 || fmod(a + TAU - g.sync, TAU) < .04))
            mode = Single;
        Pose p;
        if (mode == Single) {
            raised = std::min(1., raised + DT * 2);
            if (raised >= 1. && v > 3.55)
                soloTime += DT;
            if (soloTime > g.holdTime)
                mode = Recover;
        } else if (mode == Recover)
            raised = std::max(0., raised - DT * 1.9);
        if (x >= g.brakeAt && mode < Brake) {
            mode = Brake;
            goal = TAU * round((a + (80. - x) / RATIO) / TAU);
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
        p.lean = bound(-g.bank * curve, .28);
        double lift = raised * raised * (3 - 2 * raised);
        if (par.drive == 0)
            unload = std::min(1., unload + DT * 2.5);
        if (mode == Single)
            effort = par.single;
        for (int i = 0; i < 2; i++) {
            double s = i ? -1 : 1;
            p.limbs[i] = pedal(
                i, a + w * .001 + (mode == Recover ? g.returnLead * .001 * w * (1 - lift) : 0.) +
                       (mode == Brake
                            ? bound(.3 * (goal - a) - .14 * v, .11) * clamp(1. - remaining, 0., 1.)
                            : par.offset * clamp(1.0 - v, 0., 1.)));
            double fast = clamp(v - 4, 0., 1.);
            if (x > 17)
                fast = par.hold;
            if (mode == Recover && par.returnPressure > 0)
                fast += (par.returnPressure - fast) * (1 - lift);
            p.limbs[i][0] += par.shove * .001 * fast;
            p.limbs[i][2] -= par.press * .001 * fast;
            // The straight lower leg is stiffer than the folded upper one.
            if (mode == Recover)
                p.limbs[i][2] += .001 * (g.balance * sin(a) - g.footBias) * s * (1 - lift);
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
        Params feedback = par;
        if (mode == Recover && g.supportDamping > 0) {
            feedback.damping += (g.supportDamping - par.damping) * (1 - lift);
        }
        base.ik.command(d, p, out, feedback);
    }
};
