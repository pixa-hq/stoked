// The stress solve of rigid.metal in one launch: the same work on the same numbers in the same order, so the answer is
// the same to the last bit. The whole solve in one launch, from `recall` to the end, or, if `on`, further rounds from
// the answer there is, with no direction to start from. Its groups meet after every pass, which only NVIDIA cards can:
// all groups must be on the card at once, or the launch is refused. gate[2] is set when one has waited too long for the
// others; the numbers are then worthless.
struct Whole {
    uint pieces, layers, rounds, absent, on, none;
    float enough, least;
    uint2 layer[12];
};
#define EACH(n) for (uint id = g.x + G.x * t; id < (n); id += G.x * T.x)
#define MEET grid_barrier(gate, G.x)
#define SUMS                                                                                                           \
    EACH(m.blocks) part_sum_one(m, dots, some, id);                                                                    \
    MEET;                                                                                                              \
    EACH(m.parts)
#define SPRING EACH(n) spring_one(n, first, held, glue, alive, sag, nodes, p, q, dots, r, id)
#define GO_ON                                                                                                          \
    SUMS part_pq_one(part_all(m, some, id), kp + id * 12);                                                             \
    MEET;                                                                                                              \
    EACH(n) ease_one(n, kp + m.part[id] * 12, u, r, p, q, low, id);                                                    \
    MEET
kernel void glue_whole(constant Whole &w [[buffer(0)]], NET, device const uint *starts [[buffer(7)]],
                       device const Hold *holds [[buffer(8)]], device const uint *kin [[buffer(9)]],
                       device const uint2 *brood [[buffer(10)]], device const float *undo [[buffer(11)]],
                       device Six *y [[buffer(12)]], device Six *r [[buffer(13)]], device Six *z [[buffer(14)]],
                       device Six *rest [[buffer(15)]], device Six *p [[buffer(16)]], device Six *q [[buffer(17)]],
                       device Six *u [[buffer(18)]], device Six *low [[buffer(19)]], device float2 *dots [[buffer(20)]],
                       device float2 *some [[buffer(21)]], device float *k [[buffer(22)]],
                       device const uint *net [[buffer(23)]], device float *kp [[buffer(24)]],
                       device atomic_uint *gate [[buffer(25)]], device Six *tot [[buffer(26)]],
                       uint t [[thread_index_in_threadgroup]], uint3 T [[threads_per_threadgroup]],
                       uint3 g [[threadgroup_position_in_grid]], uint3 G [[threadgroups_per_grid]]) {
    uint n = w.pieces, chunks = (net[0] + 63) / 64;
    Parts m = parts_in(net, n);
    bool first_one = g.x == 0 && t == 0;
    if (w.absent > 0 && g.x + 1 == w.absent) return; // for a test: a group that never comes
    grid_barrier(gate, G.x);
    float2 share = share_of(m, float2(w.enough, w.least));
    if (w.on) {
        EACH(m.parts) {
            device float *a = kp + id * 12;
            a[1] = a[6] = 0;
        }
        if (first_one) k[1] = k[6] = 0;
        MEET;
    } else {
        EACH(n) recall_one(nodes, u, r, p, dots, low, z, id);
        if (first_one) start_all_one(k);
        MEET;
        SUMS part_rz_one(part_all(m, some, id), share, 0, true, kp + id * 12);
        MEET;
        SPRING;
        MEET;
        GO_ON;
    }
    for (uint round = 0; round < w.rounds; round++) {
        if (atomic_load_explicit(&gate[2], memory_order_relaxed)) return;
        for (uint j = 0; j < w.layers; j++) {
            Layer l = {n, w.layer[j].x, w.layer[j].y, 0};
            EACH(l.count) halve_one(l, nodes, kin, undo, r, y, id);
            MEET;
            EACH(l.count) calm_one(l, nodes, kin, undo, y, z, id);
            MEET;
            if (j + 1 < w.layers) {
                Layer up = {n, w.layer[j + 1].x, w.layer[j + 1].y, 0};
                EACH(l.count) leave_one(first, held, glue, alive, sag, nodes, l, starts, holds, r, z, rest, id);
                MEET;
                EACH(up.count) hand_up_one(up, nodes, kin, brood, rest, r, id);
                MEET;
            }
        }
        for (uint j = w.layers; j-- > 0;) {
            Layer l = {n, w.layer[j].x, w.layer[j].y, 0}, back = {n, w.layer[j].x, w.layer[j].y, 1};
            if (j + 1 < w.layers) {
                EACH(l.count) leave_one(first, held, glue, alive, sag, nodes, back, starts, holds, r, z, rest, id);
                MEET;
                EACH(l.count) halve_one(back, nodes, kin, undo, rest, y, id);
                MEET;
            }
            if (j == 0 || j + 1 < w.layers) {
                EACH(l.count) calm_up_one(l, nodes, kin, undo, r, z, y, dots, q, id);
                MEET;
            }
        }
        SUMS part_rz_one(part_all(m, some, id), share, k[11], false, kp + id * 12);
        MEET;
        // Whether it is good is added up on the side, so that nobody waits for it: the answer is the one of this round.
        EACH(n) aim_on_one(n, kp + m.part[id] * 12, z, p, id);
        EACH(chunks) part_tot_one(m.parts, kp, tot, id);
        MEET;
        SPRING;
        if (first_one) settle_all_one(chunks, w.enough, w.least, tot, k);
        MEET;
        if (k[6] != 0) return;
        GO_ON;
    }
}
