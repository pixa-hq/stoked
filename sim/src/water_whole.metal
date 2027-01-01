// The multigrid-preconditioned conjugate-gradient solve of water.metal in one launch (NVIDIA only):
// solve_begin and up to max_rounds of solve_round, with groups of 256 threads (2 CELLS blocks or 4 HALF blocks each)
// that wait for each other at `grid_barrier`. It takes the place of about 400 launches.
struct WaterWhole {
    int4 n[8], nb[8];
    uint at[8], list_at[8];
    uint depth, small_start, max_rounds, pad;
    float tolerance;
    uint pad2[3];
};
#define W_MEET grid_barrier(gate, Gx)

static inline float w_reduce1(device const float *dots, device float *part, uint count, uint tid, uint sg, uint gx,
                              uint Gx, device atomic_uint *gate, threadgroup float *sp) {
    float s = 0.0f;
    for (uint i = gx * 256u + tid; i < count; i += Gx * 256u) s += dots[i];
    sp[sg] = simd_sum(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint j = 0; j < 8; j++) t += sp[j];
        part[gx] = t;
    }
    W_MEET;
    float s2 = 0.0f;
    for (uint i = tid; i < Gx; i += 256u) s2 += part[i];
    sp[sg] = simd_sum(s2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = sp[0] + sp[1] + sp[2] + sp[3] + sp[4] + sp[5] + sp[6] + sp[7];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

static inline float2 w_reduce2(device const float *dots, uint half_dots, device float *part, uint count, uint tid,
                               uint sg, uint gx, uint Gx, device atomic_uint *gate, threadgroup float *sp) {
    float sa = 0.0f, sb = 0.0f;
    for (uint i = gx * 256u + tid; i < count; i += Gx * 256u) {
        sa += dots[i];
        sb += dots[half_dots + i];
    }
    sp[sg] = simd_sum(sa);
    sp[8u + sg] = simd_sum(sb);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ta = 0.0f, tb = 0.0f;
        for (uint j = 0; j < 8; j++) {
            ta += sp[j];
            tb += sp[8u + j];
        }
        part[gx] = ta;
        part[1024u + gx] = tb;
    }
    W_MEET;
    float s2a = 0.0f, s2b = 0.0f;
    for (uint i = tid; i < Gx; i += 256u) {
        s2a += part[i];
        s2b += part[1024u + i];
    }
    sp[sg] = simd_sum(s2a);
    sp[8u + sg] = simd_sum(s2b);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 total = float2(sp[0] + sp[1] + sp[2] + sp[3] + sp[4] + sp[5] + sp[6] + sp[7],
                          sp[8] + sp[9] + sp[10] + sp[11] + sp[12] + sp[13] + sp[14] + sp[15]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

static inline void w_relax_lv(int3 n, int3 nb, device const uint *list, uint cnt, device float *x,
                              device const float *b, device const uint *links, device const float *diag, int color,
                              uint tid, uint gx, uint Gx, device atomic_uint *gate) {
    uint q4 = tid >> 6, t64 = tid & 63u;
    uint lx = t64 & 3u, ly = (t64 >> 2) & 3u, lz = t64 >> 4;
    int3 e = stride(n);
    for (uint bquad = gx * 4u; bquad < cnt; bquad += Gx * 4u) {
        uint bi = bquad + q4;
        if (bi < cnt) {
            int3 c = corner(list[bi], nb) + int3(int(lx * 2u + ((ly + lz + uint(color)) & 1u)), int(ly), int(lz));
            if (!any(c >= n)) {
                int i = at(c, n);
                float d = diag[i];
                if (d > 0) {
                    uint lk = links[i];
                    if (lk == ALL_OPEN && d == 6.0f) {
                        float sum = (x[i - 1] + x[i + 1]) + (x[i - e.y] + x[i + e.y]) + (x[i - e.z] + x[i + e.z]);
                        x[i] = (b[i] + sum) / 6.0f;
                    } else {
                        x[i] = (b[i] + around(x, i, e, lk)) / d;
                    }
                }
            }
        }
    }
    W_MEET;
}

static inline void w_small_relax(int3 n, device float *x, device const float *b, device const uint *links,
                                 device const float *diag, int color, uint tid) {
    int hx = (n.x + 1) >> 1;
    int half_count = hx * n.y * n.z;
    int3 e = stride(n);
    for (int j = int(tid); j < half_count; j += 256) {
        int yz = j / hx;
        int y = yz % n.y, z = yz / n.y;
        int cx = (j - yz * hx) * 2 + ((y + z + color) & 1);
        if (cx >= n.x) continue;
        int i = at(int3(cx, y, z), n);
        float d = diag[i];
        if (d > 0) {
            uint lk = links[i];
            if (lk == ALL_OPEN && d == 6.0f) {
                float sum = (x[i - 1] + x[i + 1]) + (x[i - e.y] + x[i + e.y]) + (x[i - e.z] + x[i + e.z]);
                x[i] = (b[i] + sum) / 6.0f;
            } else {
                x[i] = (b[i] + around(x, i, e, lk)) / d;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
}

static inline void w_vcycle(constant WaterWhole &w, device const uint *free_args, device const uint *mg_list,
                            device float *mg_x, device float *mg_b, device const uint *mg_links,
                            device const float *mg_diag, uint tid, uint gx, uint Gx, device atomic_uint *gate) {
    uint c2 = tid >> 7, t128 = tid & 127u;
    uint lx8 = t128 & 7u, ly4 = (t128 >> 3) & 3u, lz4 = t128 >> 5;
    uint q4 = tid >> 6, t64 = tid & 63u;
    uint hlx = t64 & 3u, hly = (t64 >> 2) & 3u, hlz = t64 >> 4;
    uint split = min(w.small_start, w.depth - 1u);
    // Down-sweeps on large levels 0 .. split - 1.
    for (uint l = 0; l < split; l++) {
        int3 n = w.n[l].xyz, nb = w.nb[l].xyz;
        device const uint *list = mg_list + w.list_at[l];
        uint cnt = free_args[l * 3u];
        device float *x = mg_x + w.at[l], *b = mg_b + w.at[l];
        device const uint *links = mg_links + w.at[l];
        device const float *diag = mg_diag + w.at[l];
        w_relax_lv(n, nb, list, cnt, x, b, links, diag, 1, tid, gx, Gx, gate);
        w_relax_lv(n, nb, list, cnt, x, b, links, diag, 0, tid, gx, Gx, gate);
        w_relax_lv(n, nb, list, cnt, x, b, links, diag, 1, tid, gx, Gx, gate);
        // Restrict residual into l + 1 fused with relax_zero on l + 1 (2 blocks per 256-thread group).
        int3 m = w.n[l + 1u].xyz, mb = w.nb[l + 1u].xyz;
        device const uint *mlist = mg_list + w.list_at[l + 1u];
        uint mcnt = free_args[(l + 1u) * 3u];
        device float *cx = mg_x + w.at[l + 1u], *cb = mg_b + w.at[l + 1u];
        device const float *cdiag = mg_diag + w.at[l + 1u];
        int3 ef = stride(n);
        for (uint bpair = gx * 2u; bpair < mcnt; bpair += Gx * 2u) {
            uint bi = bpair + c2;
            if (bi >= mcnt) continue;
            int3 c = corner(mlist[bi], mb) + int3(int(lx8), int(ly4), int(lz4));
            if (any(c >= m)) continue;
            int i = at(c, m);
            float sum = 0.0f;
            for (int kk = 0; kk < 4; kk++) {
                int y = kk & 1, z = kk >> 1;
                int jf = at(c * 2 + int3((y + z) & 1, y, z), n);
                float df = diag[jf];
                if (df > 0) sum += b[jf] - (df * x[jf] - around(x, jf, ef, links[jf]));
            }
            float rhs = 0.5f * sum;
            cb[i] = rhs;
            float cd = cdiag[i];
            cx[i] = cd > 0 && ((c.x + c.y + c.z) & 1) == 0 ? rhs / cd : 0.0f;
        }
        W_MEET;
    }
    // Small coarse tiers (<= 2048 cells) inside block 0 with zero grid_barriers.
    if (w.small_start < w.depth) {
        if (gx == 0) {
            for (uint lv = w.small_start; lv + 1u < w.depth; lv++) {
                int3 n = w.n[lv].xyz, m = w.n[lv + 1u].xyz;
                device float *x = mg_x + w.at[lv], *b = mg_b + w.at[lv];
                device const uint *links = mg_links + w.at[lv];
                device const float *diag = mg_diag + w.at[lv];
                w_small_relax(n, x, b, links, diag, 1, tid);
                w_small_relax(n, x, b, links, diag, 0, tid);
                w_small_relax(n, x, b, links, diag, 1, tid);
                device float *cx = mg_x + w.at[lv + 1u], *cb = mg_b + w.at[lv + 1u];
                device const float *cdiag = mg_diag + w.at[lv + 1u];
                int3 ef = stride(n);
                int mcount = m.x * m.y * m.z;
                for (int j = int(tid); j < mcount; j += 256) {
                    int3 c = int3(j % m.x, j / m.x % m.y, j / (m.x * m.y));
                    int i = at(c, m);
                    float sum = 0.0f;
                    for (int kk = 0; kk < 4; kk++) {
                        int y = kk & 1, z = kk >> 1;
                        int jf = at(c * 2 + int3((y + z) & 1, y, z), n);
                        float df = diag[jf];
                        if (df > 0) sum += b[jf] - (df * x[jf] - around(x, jf, ef, links[jf]));
                    }
                    float rhs = 0.5f * sum;
                    cb[i] = rhs;
                    float cd = cdiag[i];
                    cx[i] = cd > 0 && ((c.x + c.y + c.z) & 1) == 0 ? rhs / cd : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_device);
            }
            uint last = w.depth - 1u;
            int3 nb_bot = w.n[last].xyz;
            device float *xb = mg_x + w.at[last], *bb = mg_b + w.at[last];
            device const uint *lb = mg_links + w.at[last];
            device const float *db = mg_diag + w.at[last];
            for (int r = 0; r < 23; r++) {
                int color = (r + (r > 11 ? 0 : 1)) & 1;
                w_small_relax(nb_bot, xb, bb, lb, db, color, tid);
            }
            for (int lv = int(w.depth) - 2; lv >= int(w.small_start); lv--) {
                int3 n = w.n[lv].xyz, m = w.n[lv + 1].xyz;
                device float *x = mg_x + w.at[lv], *b = mg_b + w.at[lv];
                device const uint *links = mg_links + w.at[lv];
                device const float *diag = mg_diag + w.at[lv];
                device const float *cx = mg_x + w.at[lv + 1], *cdiag = mg_diag + w.at[lv + 1];
                int hx = (n.x + 1) >> 1;
                int half_count = hx * n.y * n.z;
                for (int j = int(tid); j < half_count; j += 256) {
                    int yz = j / hx;
                    int y = yz % n.y, z = yz / n.y;
                    int x0 = (j - yz * hx) * 2 + ((y + z) & 1);
                    if (x0 >= n.x) continue;
                    int3 c = int3(x0, y, z);
                    int i = at(c, n);
                    if (diag[i] > 0) x[i] += prolong_at(c, m, cx, cdiag);
                }
                threadgroup_barrier(mem_flags::mem_device);
                w_small_relax(n, x, b, links, diag, 1, tid);
                w_small_relax(n, x, b, links, diag, 0, tid);
                w_small_relax(n, x, b, links, diag, 1, tid);
                w_small_relax(n, x, b, links, diag, 0, tid);
            }
        }
        W_MEET;
    } else {
        uint last = w.depth - 1u;
        int3 n = w.n[last].xyz, nb = w.nb[last].xyz;
        device const uint *list = mg_list + w.list_at[last];
        uint cnt = free_args[last * 3u];
        device float *x = mg_x + w.at[last], *b = mg_b + w.at[last];
        device const uint *links = mg_links + w.at[last];
        device const float *diag = mg_diag + w.at[last];
        for (int r = 0; r < 23; r++) {
            int color = (r + (r > 11 ? 0 : 1)) & 1;
            w_relax_lv(n, nb, list, cnt, x, b, links, diag, color, tid, gx, Gx, gate);
        }
    }
    // Up-sweeps on large levels split - 1 .. 0.
    for (int l = int(split) - 1; l >= 0; l--) {
        int3 n = w.n[l].xyz, nb = w.nb[l].xyz, m = w.n[l + 1].xyz;
        device const uint *list = mg_list + w.list_at[l];
        uint cnt = free_args[l * 3];
        device float *x = mg_x + w.at[l], *b = mg_b + w.at[l];
        device const uint *links = mg_links + w.at[l];
        device const float *diag = mg_diag + w.at[l];
        device const float *cx = mg_x + w.at[l + 1], *cdiag = mg_diag + w.at[l + 1];
        for (uint bquad = gx * 4u; bquad < cnt; bquad += Gx * 4u) {
            uint bi = bquad + q4;
            if (bi < cnt) {
                int3 c = corner(list[bi], nb) + int3(int(hlx * 2u + ((hly + hlz) & 1u)), int(hly), int(hlz));
                if (!any(c >= n)) {
                    int i = at(c, n);
                    if (diag[i] > 0) x[i] += prolong_at(c, m, cx, cdiag);
                }
            }
        }
        W_MEET;
        w_relax_lv(n, nb, list, cnt, x, b, links, diag, 1, tid, gx, Gx, gate);
        w_relax_lv(n, nb, list, cnt, x, b, links, diag, 0, tid, gx, Gx, gate);
        w_relax_lv(n, nb, list, cnt, x, b, links, diag, 1, tid, gx, Gx, gate);
        w_relax_lv(n, nb, list, cnt, x, b, links, diag, 0, tid, gx, Gx, gate);
    }
}

kernel void mgpcg_whole(constant Sea &s [[buffer(0)]], constant WaterWhole &w [[buffer(1)]],
                        device const uint *free_args [[buffer(2)]], device const uint *mg_list [[buffer(3)]],
                        device float *mg_x [[buffer(4)]], device float *mg_b [[buffer(5)]],
                        device const uint *mg_links [[buffer(6)]], device const float *mg_diag [[buffer(7)]],
                        device float *q [[buffer(8)]], device float *d [[buffer(9)]], device float *ad [[buffer(10)]],
                        device float *dots [[buffer(11)]], device float *part [[buffer(12)]],
                        device float *k [[buffer(13)]], device atomic_uint *gate [[buffer(14)]],
                        constant uint &half_dots [[buffer(15)]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]],
                        uint3 G [[threadgroups_per_grid]]) {
    uint l0_cnt = free_args[0];
    if (l0_cnt == 0) return;
    threadgroup float sp[16];
    uint gx = g.x, Gx = G.x;
    uint c2 = tid >> 7, t128 = tid & 127u, sg4 = sg & 3u;
    uint lx = t128 & 7u, ly = (t128 >> 3) & 3u, lz = t128 >> 5;
    int3 n0 = s.n.xyz, nb0 = s.nb.xyz, e0 = stride(n0);
    uint dot_cnt = l0_cnt * 4u;
    float iters = k[6];
    // 1. solve_begin: b2 = |b|^2 (already in dots[0..dot_cnt]), V-cycle, d = z, rz = r.z.
    float b2 = w_reduce1(dots, part, dot_cnt, tid, sg, gx, Gx, gate, sp);
    w_vcycle(w, free_args, mg_list, mg_x, mg_b, mg_links, mg_diag, tid, gx, Gx, gate);
    for (uint bpair = gx * 2u; bpair < l0_cnt; bpair += Gx * 2u) {
        uint bi = bpair + c2;
        float prod = 0.0f;
        if (bi < l0_cnt) {
            int i = at(corner(mg_list[bi], nb0) + int3(int(lx), int(ly), int(lz)), n0);
            float zi = mg_x[i];
            d[i] = zi;
            prod = mg_b[i] * zi;
        }
        float ws = simd_sum(prod);
        if (bi < l0_cnt) dots[bi * 4u + sg4] = ws;
    }
    W_MEET;
    float rz = w_reduce1(dots, part, dot_cnt, tid, sg, gx, Gx, gate, sp);
    float dAd = 0.0f, r2 = 0.0f;
    float tol2 = w.tolerance * w.tolerance * b2;
    // 2. CG rounds.
    for (uint round = 0; round < w.max_rounds; round++) {
        if (atomic_load_explicit(&gate[2], memory_order_relaxed)) return;
        // apply: ad = A d, dots = d.ad
        for (uint bpair = gx * 2u; bpair < l0_cnt; bpair += Gx * 2u) {
            uint bi = bpair + c2;
            float prod = 0.0f;
            if (bi < l0_cnt) {
                int i = at(corner(mg_list[bi], nb0) + int3(int(lx), int(ly), int(lz)), n0);
                float di = mg_diag[i];
                float v = di > 0 ? di * d[i] - around(d, i, e0, mg_links[i]) : 0.0f;
                ad[i] = v;
                prod = v * d[i];
            }
            float ws = simd_sum(prod);
            if (bi < l0_cnt) dots[bi * 4u + sg4] = ws;
        }
        W_MEET;
        dAd = w_reduce1(dots, part, dot_cnt, tid, sg, gx, Gx, gate, sp);
        float alpha = dAd > 0 ? rz / dAd : 0.0f;
        // advance: q += a*d, r -= a*ad, x = relax_zero(r), dots = |r|^2
        for (uint bpair = gx * 2u; bpair < l0_cnt; bpair += Gx * 2u) {
            uint bi = bpair + c2;
            float prod = 0.0f;
            if (bi < l0_cnt) {
                int3 c = corner(mg_list[bi], nb0) + int3(int(lx), int(ly), int(lz));
                int i = at(c, n0);
                float next = mg_b[i] - alpha * ad[i];
                q[i] += alpha * d[i];
                mg_b[i] = next;
                float di = mg_diag[i];
                mg_x[i] = di > 0 && ((c.x + c.y + c.z) & 1) == 0 ? next / di : 0.0f;
                prod = next * next;
            }
            float ws = simd_sum(prod);
            if (bi < l0_cnt) dots[bi * 4u + sg4] = ws;
        }
        W_MEET;
        r2 = w_reduce1(dots, part, dot_cnt, tid, sg, gx, Gx, gate, sp);
        iters += 1.0f;
        if (!(r2 > tol2) || round + 1u == w.max_rounds) {
            if (gx == 0 && tid == 0) {
                k[0] = rz;
                k[1] = dAd;
                k[3] = r2;
                k[4] = b2;
                k[6] = iters;
            }
            return;
        }
        // V-cycle: z = M^{-1} r
        w_vcycle(w, free_args, mg_list, mg_x, mg_b, mg_links, mg_diag, tid, gx, Gx, gate);
        // products_2: z.ad and r.z
        for (uint bpair = gx * 2u; bpair < l0_cnt; bpair += Gx * 2u) {
            uint bi = bpair + c2;
            float p1 = 0.0f, p2 = 0.0f;
            if (bi < l0_cnt) {
                int i = at(corner(mg_list[bi], nb0) + int3(int(lx), int(ly), int(lz)), n0);
                float zi = mg_x[i];
                p1 = zi * ad[i];
                p2 = mg_b[i] * zi;
            }
            float w1 = simd_sum(p1), w2 = simd_sum(p2);
            if (bi < l0_cnt) {
                uint idx = bi * 4u + sg4;
                dots[idx] = w1;
                dots[half_dots + idx] = w2;
            }
        }
        W_MEET;
        float2 zr = w_reduce2(dots, half_dots, part, dot_cnt, tid, sg, gx, Gx, gate, sp);
        float beta = dAd > 0 ? zr.x / dAd : 0.0f;
        rz = zr.y;
        // direction: d = z - beta * d
        for (uint bpair = gx * 2u; bpair < l0_cnt; bpair += Gx * 2u) {
            uint bi = bpair + c2;
            if (bi < l0_cnt) {
                int i = at(corner(mg_list[bi], nb0) + int3(int(lx), int(ly), int(lz)), n0);
                d[i] = mg_x[i] - beta * d[i];
            }
        }
        W_MEET;
    }
}
