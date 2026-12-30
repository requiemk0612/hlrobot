#include "policy.h"
extern "C" int layout() { return sizeof(Params) / sizeof(double); }
extern "C" Policy *create(const mjModel *m, Params *params) { return new Policy(m, *params); }
extern "C" void init(Policy *policy, mjData *d, int ride) {
    policy->mode = ride ? Ride : Mount;
    auto &ik = policy->ik;
    Pose p = policy->stand();
    if (ride) {
        p.hip = {0, 0, .67};
        p.pitch = .02;
        for (int j = 0; j < 2; j++) {
            p.limbs[j] = pedal(j, d->qpos[47]) + V{0, 0, -.00008};
        }
    } else {
        // Tilt only the bike. Reach both grips with the soles on the floor.
        for (int j = 2; j < 4; j++) {
            V u = p.limbs[j];
            mju_rotVecQuat(p.limbs[j].data(), u.data(), d->qpos + 39);
            p.limbs[j][2] += d->qpos[38];
        }
    }
    ik.solve(p, 40);
    ik.remember();
    mju_copy(d->qpos, ik.k->qpos, 36);
    if (ride) {
        auto next = p;
        for (int j = 0; j < 2; j++)
            next.limbs[j] = pedal(j, d->qpos[47] + d->qvel[45] * DT) + V{0, 0, -.00008};
        ik.solve(next, 4);
        for (int i = 0; i < 29; i++)
            d->qvel[6 + i] = (ik.k->qpos[7 + i] - ik.prev[i]) / DT;

        ik.solve(p, 4);
    }
}
extern "C" void control(Policy *p, mjData *d) { p->action(d, d->ctrl); }
extern "C" void destroy(Policy *p) { delete p; }

// Sampling is outside the controller. Each line corresponds to the state at
// the start of the step and the constraint forces just solved at that state.
struct Signals {
    double time, x, y, z, vx, vy, vz, yaw, roll, rate, steer, phase, cadence, rear, front;
    double hipx, hipy, hipz, torso, sole_y[2], sole_z[2], clearance[2], gap[2];
    double wheel[2], foot[2], palm[2], seat, pedal[2], work[2], illegal;
    double limit, speed, saturation, mode, effort, turn, edge, gate, narrow, space;
};
static_assert(sizeof(Signals) == 49 * sizeof(double));
// A conservative footprint for every collision shape, including both wheels,
// when crossing painted boundaries, gate planes or moving obstacle volumes.
inline double lane(const double *road, double x) {
    double u = clamp(x * 10, 0., 2599.);
    int i = int(u);
    return road[12 + i] + (u - i) * (road[13 + i] - road[12 + i]);
}
inline double object_y(const double *road, int j, double t) {
    const double *o = road + j * 5;
    double phi = TAU * o[3] * t + o[4], warp = (road[10] - 1.5) * .13;
    return lane(road, o[0]) + o[1] * (o[2] > .0 ? .8 : .49) + o[2] * sin(phi + warp * sin(2 * phi));
}
inline void sense(Policy *p, const double *road, const mjData *d) {
    double x = d->qpos[36];
    if (fabs(lane(road, x + 20)) > .05)
        p->bendVisible = true;
    for (int i = 0; i < 2; i++) {
        double ox = road[5 * i];
        if (ox > x && ox - x <= road[11]) {
            p->seenX[i] = ox;
            p->side[i] = object_y(road, i, d->time) > lane(road, ox) ? -1 : 1;
        }
    }
    for (int k = 0; k < 3; k++) {
        double at = x + (k - 1) * 2.5;
        p->path[k] = lane(road, at);
        for (int j = 0; j < 2; j++) {
            double r = bound((at - p->seenX[j]) / 18., 1);
            p->path[k] += p->side[j] * (.5 * p->par.bypass) * (1 + cos(M_PI * r));
        }
    }
}
inline void clearance(const mjModel *m, const mjData *d, const double *road, Signals &r) {
    const double *gate = road + 2613;
    double gx = 1e5, ox = 1e5, oy = 0;
    for (int i = 0; i < 8; i++)
        if (fabs(gate[i] - r.x) < 2.)
            gx = gate[i];
    for (int i = 0; i < 2; i++)
        if (fabs(road[5 * i] - r.x) < 3.) {
            ox = road[5 * i];
            oy = object_y(road, i, r.time);
        }
    r.gate = r.narrow = r.space = 10.;
    double gy = lane(road, gx);
    for (int i = 0; i < m->ngeom; i++) {
        if (!m->geom_bodyid[i] || !m->geom_contype[i])
            continue;
        auto rot = d->geom_xmat + 9 * i;
        auto dims = m->geom_aabb + 6 * i + 3;
        auto width = [&](int j) {
            return fabs(rot[j]) * dims[0] + fabs(rot[j + 1]) * dims[1] + fabs(rot[j + 2]) * dims[2];
        };
        double x = d->geom_xpos[3 * i], y = d->geom_xpos[3 * i + 1], rx = width(0), ry = width(3);
        // Worst possible chord error for the bounded curvature of this map.
        double side =
            std::max(fabs(y - lane(road, x - rx)), fabs(y - lane(road, x + rx))) + ry + .002;
        r.edge = std::max(r.edge, side);
        if (x + rx >= gate[8] && x - rx <= gate[9])
            r.narrow = std::min(r.narrow, gate[10] - side);
        if (fabs(gx - x) <= rx + .012)
            r.gate = std::min(r.gate, gate[11] - fabs(gy - y) - ry);
        if (ox < 1e4) {
            double dx = std::max(0., fabs(ox - x) - rx), dy = std::max(0., fabs(oy - y) - ry);
            r.space = std::min(r.space, sqrt(dx * dx + dy * dy) - gate[12] - .012);
        }
    }
}
struct Record {
    int rear, front, shoe[2], tread[2], hand[2];
    Record(const mjModel *m) {
        auto id = [&](const char *s) { return mj_name2id(m, mjOBJ_GEOM, s); };
        rear = id("rear_tire");
        front = id("front_tire");
        shoe[0] = id("left_shoe");
        shoe[1] = id("right_shoe");
        tread[0] = id("left_tread");
        tread[1] = id("right_tread");
        hand[0] = id("left_palm");
        hand[1] = id("right_palm");
    }
    void sample(const mjModel *m, const mjData *d, const Policy *p, Signals &r,
                const double *limits) {
        auto q = d->qpos;
        auto v = d->qvel;
        auto rot = d->xmat + 31 * 9;
        r.time = d->time;
        r.x = q[36];
        r.y = q[37];
        r.z = q[38];
        r.vx = v[35];
        r.vy = v[36];
        r.vz = v[37];
        r.yaw = atan2(rot[3], rot[0]);
        r.roll = atan2(rot[7], rot[8]);
        r.rate = v[38];
        r.steer = q[44];
        r.phase = q[47];
        r.cadence = v[45];
        r.rear = v[41];
        r.front = v[43];
        r.torso = acos(bound(d->xmat[16 * 9 + 8], 1));
        r.hipz = q[2] - q[38];
        V hip = read3(q) - read3(q + 36), local;
        mju_mulMatTVec3(local.data(), rot, hip.data());
        r.hipx = local[0];
        r.hipy = local[1];
        for (int j = 0; j < 2; j++) {
            V pos = read3(d->site_xpos + 3 * j);
            mju_mulMatTVec3(local.data(), rot, (pos - read3(q + 36)).data());
            r.sole_y[j] = local[1];
            r.sole_z[j] = pos[2];
            V diff = pos - read3(d->xpos + 3 * (37 + j));
            mju_mulMatTVec3(local.data(), rot, diff.data());
            local[2] -= .013;
            r.clearance[j] = local[2];
            r.gap[j] = mju_norm3(local.data());
        }
        r.limit = 100;
        for (int j = 0; j < 29; j++) {
            auto l = m->jnt_range + 2 * (j + 1);
            r.limit = std::min({r.limit, q[7 + j] - l[0], l[1] - q[7 + j]});
            r.speed = std::max(r.speed, fabs(v[6 + j]) / limits[j]);
            r.saturation =
                std::max(r.saturation, fabs(d->ctrl[j]) / m->actuator_ctrlrange[2 * j + 1]);
        }
        r.mode = p->mode;
        r.effort = p->effort;
        r.turn = p->turn;
    }
    void forces(const mjModel *m, const mjData *d, Signals &r) {
        for (int k = 0; k < d->ncon; k++) {
            auto &c = d->contact[k];
            if (c.efc_address < 0 || c.dist > 0)
                continue;
            int a = c.geom[0], b = c.geom[1];
            double f = d->efc_force[c.efc_address];
            if (f <= 0)
                continue;
            if (m->geom_bodyid[b] == 0)
                std::swap(a, b);
            if (m->geom_bodyid[a] == 0) {
                if (b == rear)
                    r.wheel[0] += f;
                else if (b == front)
                    r.wheel[1] += f;
                else if (b == shoe[0])
                    r.foot[0] += f;
                else if (b == shoe[1])
                    r.foot[1] += f;
                else
                    r.illegal += f;
                continue;
            }
            if ((m->geom_bodyid[a] == 1 && m->geom_bodyid[b] == 31) ||
                (m->geom_bodyid[b] == 1 && m->geom_bodyid[a] == 31))
                r.seat += f;
            for (int j = 0; j < 2; j++) {
                if ((a == hand[j] && m->geom_bodyid[b] == 35) ||
                    (b == hand[j] && m->geom_bodyid[a] == 35))
                    r.palm[j] += f;
                if (!((a == shoe[j] && b == tread[j]) || (b == shoe[j] && a == tread[j])))
                    continue;
                r.pedal[j] += f;
                double force[6];
                V world, local;
                mj_contactForce(m, d, k, force);
                mju_mulMatTVec3(world.data(), c.frame, force);
                mju_mulMatTVec3(local.data(), d->xmat + 9 * 31, world.data());
                // Relative pedal velocity per radian of crank rotation, in the frame.
                double sign = (j ? -1 : 1) * (b == tread[j] ? 1 : -1);
                r.work[j] += -sign * ARM * (sin(r.phase) * local[0] + cos(r.phase) * local[2]) *
                             r.cadence * m->opt.timestep;
            }
        }
    }
};
extern "C" int simulate(Policy *p, mjModel *m, mjData *d, int count, Signals *out, double *states,
                        const double *limits, const double *grip, const double *road) {
    Record record(m);
    for (int i = 0; i < count; i++) {
        auto &r = out[i];
        double mu = (d->qpos[36] >= grip[0] && d->qpos[36] <= grip[1]) ? grip[2] : 1.05;
        m->geom_friction[3 * record.front] = m->geom_friction[3 * record.rear] = mu;
        mj_step1(m, d);
        if (i % 2 == 0) {
            sense(p, road, d);
            p->action(d, d->ctrl);
        }
        record.sample(m, d, p, r, limits);
        clearance(m, d, road, r);
        if (states)
            mju_copy(states + i * m->nq, d->qpos, m->nq);
        mj_step2(m, d);
        record.forces(m, d, r);
        for (int w = 0; w < mjNWARNING; w++)
            if (d->warning[w].number)
                return -i - 1;
        if (!std::isfinite(r.x) || !std::isfinite(r.vx))
            return -i - 1;
        if (fabs(r.roll) > .55 || r.hipz < .43 || r.illegal > 0)
            return i + 1;
    }
    return count;
}
