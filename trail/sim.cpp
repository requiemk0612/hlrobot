#include "../hl/core.cpp"
#include "policy.h"

struct Knot {
    double x, y, c, t, k;
};
struct Barrier {
    double at, base, amplitude, hz, phase;
    Window observe(double s, double time) const {
        double omega = TAU * hz, theta = phase + time * omega;
        return {at - s, base + amplitude * sin(theta), amplitude * omega * cos(theta), omega, 0.};
    }
};
struct Push {
    double at, force, steps;
};
struct Map {
    double bends[4], gates[12], stone[3];
    Barrier barriers[5];
    Push pulses[2];
    double grip[3], sight, narrowA, narrowB, narrowHalf, gateHalf, opening, thick, guard, spacing,
        maxS;
    double pads[3], visibility;
};
struct Row {
    Signals r;
    double station, cross, heading, along, frontZ, rearZ, frontStone, rearStone, push, mu, target;
    double frontStation, frontCross, rearStation, rearCross;
};
static_assert(sizeof(Row) == 64 * sizeof(double));
static_assert(sizeof(Map) == 67 * sizeof(double));

struct Path {
    const Map &map;
    const Knot *grid;
    double s = 0;
    Knot point(double q) const {
        q = clamp(q, -3., map.maxS - .01) / map.spacing;
        int i = std::max(0, int(q));
        double w = q - i;
        auto &a = grid[i], &b = grid[i + 1];
        return {a.x + w * (b.x - a.x), a.y + w * (b.y - a.y), a.c + w * (b.c - a.c),
                a.t + w * (b.t - a.t), a.k + w * (b.k - a.k)};
    }
    Knot project(const mjData *d, Row &r) {
        double x = d->qpos[36], y = d->qpos[37];
        for (int i = 0; i < 2; i++) {
            Knot p = point(s);
            double across = (y - p.y) * p.c - (x - p.x) * p.t;
            s += ((x - p.x) * p.c + (y - p.y) * p.t) / std::max(.5, 1. - p.k * across);
        }
        Knot p = point(s);
        r.station = s;
        r.cross = (y - p.y) * p.c - (x - p.x) * p.t;
        r.heading = atan2(p.t, p.c);
        r.along = d->qvel[35] * p.c + d->qvel[36] * p.t;
        return p;
    }
    Vision look(double time, const Row &r, double preview) const {
        auto &b = map.bends;
        double ahead = s < b[1] ? b[0] - s : (s < b[3] ? b[2] - s : -1);
        double after = s < b[1] ? -1 : (s < b[2] ? s - b[1] : s - b[3]);
        Vision v{s, r.cross, r.heading, point(s + preview).k, ahead, after, map.stone[0] - s};
        for (int j = 0; j < 5; j++) {
            const auto &o = map.barriers[j];
            if (o.at < s || o.at - s > map.sight)
                continue;
            Window &w = v.seen[v.count++];
            w = o.observe(s, time);
            if (j % 2 == 0 && w.distance <= map.visibility)
                w.light = map.pads[j / 2];
        }
        return v;
    }
    void judgeGeometry(const mjModel *m, const mjData *d, Knot p, Signals &r) const {
        Knot gate{};
        bool nearby = false;
        for (double at : map.gates)
            if (fabs(at - s) < 3) {
                gate = point(at);
                nearby = true;
            }
        double distance = 1e6, center = 0;
        for (auto &o : map.barriers)
            if (fabs(o.at - s) < 3) {
                distance = o.at - s;
                center = o.observe(s, r.time).center;
            }
        r.gate = r.narrow = r.space = 10.;
        for (int i = 0; i < m->ngeom; i++) {
            if (!m->geom_bodyid[i] || !m->geom_contype[i])
                continue;
            auto a = m->geom_aabb + 6 * i, rot = d->geom_xmat + 9 * i;
            double x = d->geom_xpos[3 * i], y = d->geom_xpos[3 * i + 1];
            for (int j = 0; j < 3; j++) {
                x += rot[j] * a[j];
                y += rot[3 + j] * a[j];
            }
            auto radius = [&](double c, double t) {
                return fabs(c * rot[0] + t * rot[3]) * a[3] + fabs(c * rot[1] + t * rot[4]) * a[4] +
                       fabs(c * rot[2] + t * rot[5]) * a[5];
            };
            double dx = (x - p.x) * p.c + (y - p.y) * p.t, dy = (y - p.y) * p.c - (x - p.x) * p.t;
            double rx = radius(p.c, p.t), ry = radius(-p.t, p.c);
            // Bound the departure of the centreline from the local tangent
            // by k_max * longitudinal_extent^2 / 2 on both arcs.
            double l = fabs(dx) + rx;
            double side = fabs(dy) + ry + .067 * l * l + .002;
            r.edge = std::max(r.edge, side);
            if (s + dx + rx >= map.narrowA && s + dx - rx <= map.narrowB)
                r.narrow = std::min(r.narrow, map.narrowHalf - fabs(dy) - ry - map.guard);
            if (nearby && fabs((x - gate.x) * gate.c + (y - gate.y) * gate.t) <=
                              radius(gate.c, gate.t) + map.guard)
                r.gate = std::min(r.gate, map.gateHalf -
                                              fabs((y - gate.y) * gate.c - (x - gate.x) * gate.t) -
                                              radius(-gate.t, gate.c) - map.guard);
            if (fabs(dx - distance) <= rx + map.thick + map.guard)
                r.space = std::min(r.space, map.opening - fabs(dy - center) - ry - map.guard);
        }
    }
};

// This only bounds the rollout cost. The offline judge independently
// evaluates the entire prefix and can reject a stopped ride at any phase.
struct Terminal {
    double start, lo, hi, work, travel, slow, slowSteps, footSide, hipSide, height, still, torso,
        roll, standSteps;
};
struct StopWatch {
    int slowing = 0, standing = 0;
    double from = 0, net = 0;
    bool complete(const Terminal &test, const Row &row) {
        auto &r = row.r;
        if (!from && row.station < test.start)
            return false;
        if (!from)
            from = row.station;
        else
            net -= r.work[0] + r.work[1];
        bool zone = row.station >= test.lo && row.station <= test.hi;
        double v = std::hypot(r.vx, r.vy);
        if (slowing < test.slowSteps) {
            slowing =
                zone && v <= test.slow && row.station - from >= test.travel && net >= test.work
                    ? slowing + 1
                    : 0;
            return false;
        }
        double hip = (r.hipy - r.hipz * sin(r.roll)) / cos(r.roll);
        bool beside = hip >= test.hipSide && r.hipz >= test.height &&
                      r.sole_y[0] >= test.footSide && r.sole_y[1] >= test.footSide &&
                      r.foot[0] > 0 && r.foot[1] > 0 && r.palm[0] + r.palm[1] > 0 && !r.seat &&
                      r.wheel[0] > 0 && r.wheel[1] > 0;
        standing =
            zone && beside && v <= test.still && r.torso <= test.torso && fabs(r.roll) <= test.roll
                ? standing + 1
                : 0;
        return standing >= test.standSteps;
    }
};
static_assert(sizeof(Terminal) == 14 * sizeof(double));

extern "C" int runtrail(Policy *p, mjModel *m, mjData *d, int count, Row *out, double *states,
                        const double *limits, const Map *map, const Knot *grid, const Gains *g,
                        double initialS, int stopEarly, const Terminal *terminal) {
    StopWatch finish;
    Rider rider{*p, *g};
    Record record(m);
    int stone = mj_name2id(m, mjOBJ_GEOM, "stone");
    Path path{*map, grid, initialS};
    int start[2] = {-1, -1};
    for (int i = 0; i < count; i++) {
        auto &row = out[i];
        auto &r = row.r;
        Knot local = path.project(d, row);
        row.mu = (path.s >= map->grip[0] && path.s <= map->grip[1]) ? map->grip[2] : 1.05;
        m->geom_friction[3 * record.front] = m->geom_friction[3 * record.rear] = row.mu;
        for (int j = 0; j < 2; j++) {
            auto &pulse = map->pulses[j];
            if (path.s >= pulse.at && start[j] < 0)
                start[j] = i;
            if (start[j] >= 0 && i - start[j] < pulse.steps)
                row.push = pulse.force;
        }
        d->xfrc_applied[6 * 16] = -local.t * row.push;
        d->xfrc_applied[6 * 16 + 1] = local.c * row.push;
        mj_step1(m, d);
        if (i % 2 == 0)
            rider.act(path.look(d->time, row, g->preview), d, d->ctrl);
        record.sample(m, d, p, r, limits);
        row.target = rider.lateral;
        row.frontZ = d->geom_xpos[3 * record.front + 2];
        row.rearZ = d->geom_xpos[3 * record.rear + 2];
        // Exact in the straight containing all pads. Use the actual tire
        // centres rather than assuming a rigid front wheel with zero steer.
        auto wheel = [&](int id, double &along, double &across) {
            double x = d->geom_xpos[3 * id] - local.x, y = d->geom_xpos[3 * id + 1] - local.y;
            along = path.s + x * local.c + y * local.t;
            across = y * local.c - x * local.t;
        };
        wheel(record.front, row.frontStation, row.frontCross);
        wheel(record.rear, row.rearStation, row.rearCross);
        path.judgeGeometry(m, d, local, r);
        if (states)
            mju_copy(states + i * m->nq, d->qpos, m->nq);
        mj_step2(m, d);
        record.forces(m, d, r);
        if (fabs(path.s - map->stone[0]) < 10)
            for (int j = 0; j < d->ncon; j++) {
                auto &c = d->contact[j];
                if (c.dist > 0 || c.efc_address < 0)
                    continue;
                int a = c.geom[0], b = c.geom[1];
                if (b == stone)
                    std::swap(a, b);
                if (a != stone)
                    continue;
                double f = d->efc_force[c.efc_address];
                if (b == record.front)
                    row.frontStone += f;
                if (b == record.rear)
                    row.rearStone += f;
            }
        for (int j = 0; j < mjNWARNING; j++)
            if (d->warning[j].number)
                return -i - 1;
        if (!std::isfinite(r.x) || !std::isfinite(r.vx))
            return -i - 1;
        if (fabs(r.roll) > .55 || r.hipz < .43 || r.illegal > 0)
            return i + 1;
        if (terminal && finish.complete(*terminal, row))
            return i + 1;
        if (stopEarly &&
            (r.space <= 0 || r.edge > 2.4 || r.gate < 0 || r.speed > 1.00001 || r.limit < -.00001))
            return i + 1;
    }
    return count;
}
