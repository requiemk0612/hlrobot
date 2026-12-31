// Training only. Clone a training state on the last straight so a pressure
// sweep need not re-simulate the same two minutes of identical riding.
// This translation unit is never linked to the evaluation library.
#include "../hl/policy.h"

extern "C" int copy_training_state(Policy *dst, const Policy *src, mjData *out, const mjData *in) {
    if (src->mode != Ride || dst->ik.m != src->ik.m)
        return 0;
    Params candidate = dst->par;
    mjData *scratch = dst->ik.k;
    *dst = *src;
    dst->ik.k = scratch;
    dst->par = candidate;
    mj_copyData(scratch, dst->ik.m, src->ik.k);
    mj_copyData(out, dst->ik.m, in);
    return 1;
}
