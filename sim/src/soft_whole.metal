// The conjugate-gradient solve of soft.metal in one launch (NVIDIA only). Its groups wait for each other
// at `grid_barrier`, six times a round, instead of a launch for each pass. set_step is part of ease_coarsen here, and
// set_blend of aim_on.
struct CgWhole {
    uint rounds, folds, tets, springs, arches, before, last_newton, solve;
};
#define SOFT_MEET grid_barrier(gate, G.x)
kernel void cg_whole(constant Step &s [[buffer(0)]], constant CgWhole &w [[buffer(1)]],
                     device const float4 *x [[buffer(2)]], device float4 *p [[buffer(3)]],
                     device float4 *q [[buffer(4)]], device float4 *go [[buffer(5)]],
                     device float4 *rest [[buffer(6)]], device float4 *z [[buffer(7)]],
                     device const Tri *tri [[buffer(8)]], device const float4 *skin_uv [[buffer(9)]],
                     device const Taut *taut [[buffer(10)]], device Two *cloth [[buffer(11)]],
                     device const Hinge *hinge [[buffer(12)]], device const Bent *bent [[buffer(13)]],
                     device float *fold [[buffer(14)]], device const Tet *tet [[buffer(15)]],
                     device const Firm *firm [[buffer(16)]], device Three *solid [[buffer(17)]],
                     device const Spring *spring [[buffer(18)]], device const Pull *rope [[buffer(19)]],
                     device packed_float3 *tug [[buffer(20)]], device const Arch *arch [[buffer(21)]],
                     device packed_float3 *arched [[buffer(22)]], device const uint2 *edge [[buffer(23)]],
                     device const uint *hits [[buffer(24)]], device const Hit *hit [[buffer(25)]],
                     device packed_float3 *touch [[buffer(26)]], device const uint *hit_list [[buffer(27)]],
                     device const uint *hit_args [[buffer(28)]], device const uint *first [[buffer(29)]],
                     device const uint *uses [[buffer(30)]], device const uint *part_first [[buffer(31)]],
                     device const uint *parts [[buffer(32)]], device const uchar *has_hit [[buffer(33)]],
                     device const Six *own [[buffer(34)]], device float4 *left [[buffer(35)]],
                     device const Six *groups [[buffer(36)]], device float *some [[buffer(37)]],
                     device float *k [[buffer(38)]], device float *told [[buffer(39)]],
                     device atomic_uint *tally [[buffer(40)]], device float *course [[buffer(41)]],
                     device Peak *peaks [[buffer(42)]], device Peak *worst [[buffer(43)]],
                     device atomic_uint *gate [[buffer(44)]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]],
                     uint3 G [[threadgroups_per_grid]]) {
    threadgroup float4 s_tmp[288];
    threadgroup float3 s_coarse[32];
    threadgroup float s_part[8];
    uint gid = g.x * 256 + tid;
    uint stride = G.x * 256;
    uint chunks = (s.verts + 255) / 256;
    uint n8 = (s.verts + 7) / 8;
    uint n64 = (s.verts + 63) / 64;
    uint cf_total = s.soft + w.folds;
    uint hits_n = hit_args[3];
    // Keep CG scalars in registers across rounds (identical across all threads/blocks).
    float rz = 0.0f, rz0 = 0.0f, alpha = 0.0f, broken = 0.0f;
    for (uint round = 0; round <= w.rounds; round++) {
        if (atomic_load_explicit(&gate[2], memory_order_relaxed)) return;
        if (round > 0) {
            // 1. All element matvecs concurrently before one grid barrier.
            for (uint idx = gid; idx < cf_total; idx += stride) {
                if (idx < s.soft) {
                    Taut tq = taut[idx];
                    if (tq.mu == 0) {
                        cloth[idx] = {};
                    } else {
                        Tri tr = tri[idx];
                        float4 uv = skin_uv[idx];
                        float2 u = uv.xy, v = uv.zw;
                        float3 a = p[tr.a].xyz, b = p[tr.b].xyz - a, c = p[tr.c].xyz - a,
                               d0 = b * u.x + c * v.x, d1 = b * u.y + c * v.y, f0 = tq.f0, f1 = tq.f1;
                        float xx = dot(f0, d0), yy = dot(f1, d1), xy = tq.mu * (dot(f0, d1) + dot(f1, d0)),
                              tr_v = tq.lam * (xx + yy);
                        xx = 2 * tq.mu * xx + tr_v;
                        yy = 2 * tq.mu * yy + tr_v;
                        cloth[idx] = {packed_float3(f0 * xx + f1 * xy + d0 * tq.xx + d1 * tq.xy),
                                      packed_float3(f0 * xy + f1 * yy + d0 * tq.xy + d1 * tq.yy)};
                    }
                } else {
                    uint e = idx - s.soft;
                    device const Hinge &hq = hinge[e];
                    device const Bent &hb = bent[e];
                    fold[e] = hb.k * (dot(float3(hb.g[0]), p[hq.a].xyz) + dot(float3(hb.g[1]), p[hq.b].xyz) +
                                      dot(float3(hb.g[2]), p[hq.c].xyz) + dot(float3(hb.g[3]), p[hq.d].xyz));
                }
            }
            if (w.tets) {
                for (uint e = gid; e < w.tets; e += stride) {
                    device const Tet &tt = tet[e];
                    Firm fq = firm[e];
                    float3 a = p[tt.a].xyz, b = p[tt.b].xyz - a, c = p[tt.c].xyz - a, d = p[tt.d].xyz - a,
                           gb = tt.gb, gc = tt.gc, gd = tt.gd, f0 = fq.f0, f1 = fq.f1, f2 = fq.f2;
                    float3 d0 = b * gb.x + c * gc.x + d * gd.x, d1 = b * gb.y + c * gc.y + d * gd.y,
                           d2 = b * gb.z + c * gc.z + d * gd.z, c0 = cross(f1, f2), c1 = cross(f2, f0),
                           c2 = cross(f0, f1);
                    float grow = fq.lam * (dot(c0, d0) + dot(c1, d1) + dot(c2, d2));
                    float3 o0 = fq.mu * d0 + grow * c0 + fq.c * (cross(d1, f2) + cross(f1, d2)),
                           o1 = fq.mu * d1 + grow * c1 + fq.c * (cross(d2, f0) + cross(f2, d0)),
                           o2 = fq.mu * d2 + grow * c2 + fq.c * (cross(d0, f1) + cross(f0, d1));
                    if (fq.damp > 0) {
                        float3x3 F(f0, f1, f2), E = transpose(F) * float3x3(d0, d1, d2);
                        E = fq.damp * (F * (E + transpose(E)));
                        o0 += E[0];
                        o1 += E[1];
                        o2 += E[2];
                    }
                    solid[e] = {packed_float3(o0), packed_float3(o1), packed_float3(o2)};
                }
            }
            if (w.springs) {
                for (uint e = gid; e < w.springs; e += stride) {
                    float3 d = p[spring[e].b].xyz - p[spring[e].a].xyz, n = rope[e].n;
                    tug[e] = packed_float3(rope[e].side * d + (rope[e].k - rope[e].side) * dot(n, d) * n);
                }
            }
            if (w.arches) {
                for (uint e = gid; e < w.arches; e += stride) {
                    Arch aq = arch[e];
                    if (aq.rest > 0) {
                        float3 n, d = p[aq.a].xyz - 2 * p[aq.b].xyz + p[aq.c].xyz;
                        float side = sideways(aq, x, n);
                        arched[e] = packed_float3(aq.stiff * ((side + aq.damp / s.dt) * d + (1 - side) * dot(n, d) * n));
                    } else {
                        arched[e] =
                            packed_float3(aq.stiff * (1 + aq.damp / s.dt) * (p[aq.a].xyz - 2 * p[aq.b].xyz + p[aq.c].xyz));
                    }
                }
            }
            for (uint idx = gid; idx < hits_n; idx += stride) {
                uint me = hit_list[idx];
                uint hc = hits[me];
                const Part a = part(me, s, edge, tri);
                for (uint hk = 0; hk < hc; hk++) {
                    Hit h = hit[me * SLOTS + hk];
                    const Part o = met(a, h.other, tri);
                    float3 d = mix3(three(h.p), a.v, p), n = h.n;
                    if (o.v.x < s.verts) d -= mix3(three(h.o), o.v, p);
                    touch[me * SLOTS + hk] = packed_float3(h.rub * d + (h.k - h.rub) * dot(n, d) * n);
                }
            }
            SOFT_MEET;
            // 2. multiply (fuses dot(p, q) reduction per 256-vertex chunk).
            for (uint blk = g.x; blk < chunks; blk += G.x) {
                uint i = blk * 256 + tid;
                float dot_pq = 0.0f;
                if (i < s.verts) {
                    float mw = x[i].w;
                    if (mw == 0) {
                        q[i] = 0;
                    } else {
                        float3 pi = p[i].xyz;
                        float3 f = mw / (s.dt * s.dt) * pi;
                        uint u_end = first[i + 1];
                        for (uint uk = first[i]; uk < u_end; uk++) {
                            uint use = uses[uk], kind = use >> 29, corner = use >> 27 & 3, e = use & 0x7ffffff;
                            if (kind == 0) {
                                float4 uv = skin_uv[e];
                                float2 u = uv.xy, v = uv.zw, b = corner == 0 ? -(u + v) : corner == 1 ? u : v;
                                f += float3(cloth[e].a) * b.x + float3(cloth[e].b) * b.y;
                            } else if (kind == 1)
                                f += fold[e] * float3(bent[e].g[corner]);
                            else if (kind == 2) {
                                float3 gb = tet[e].gb, gc = tet[e].gc, gd = tet[e].gd,
                                       gv = corner == 0   ? -(gb + gc + gd)
                                            : corner == 1 ? gb
                                            : corner == 2 ? gc
                                                          : gd;
                                f += float3(solid[e].a) * gv.x + float3(solid[e].b) * gv.y + float3(solid[e].c) * gv.z;
                            } else if (kind == 3)
                                f += (corner ? 1 : -1) * float3(tug[e]);
                            else
                                f += (corner == 1 ? -2 : 1) * float3(arched[e]);
                        }
                        if (has_hit[i]) {
                            EACH_PART (i) {
                                uint hc = hits[me];
                                for (uint hk = 0; hk < hc; hk++)
                                    f += at(three(hit[me * SLOTS + hk].p), corner_of) * float3(touch[me * SLOTS + hk]);
                            }
                        }
                        dot_pq = dot(f, pi);
                        q[i] = float4(f, dot_pq);
                    }
                }
                s_part[sg] = simd_sum(dot_pq);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    float total = 0.0f;
                    for (uint j = 0; j < 8; j++) total += s_part[j];
                    some[blk] = total;
                }
                // Nobody goes on to the next block, and writes its s_part, before this one is added up.
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            SOFT_MEET;
            // 3. Fused set_step (replicated per block from L2-hot some[0..chunks]): one meeting less.
            float sum = 0.0f;
            for (uint i = tid; i < chunks; i += 256) sum += some[i];
            s_part[sg] = simd_sum(sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float pq = s_part[0] + s_part[1] + s_part[2] + s_part[3] + s_part[4] + s_part[5] + s_part[6] + s_part[7];
            alpha = pq > 0 && rz > 0 ? rz / pq : 0.0f;
            if (alpha == 0.0f && abs(rz) > 1e-12f * rz0) broken = 1.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // 4. ease_coarsen (256 verts per block = 32 L0 groups of 8 + 4 L1 groups of 64).
        for (uint blk = g.x; blk < chunks; blk += G.x) {
            uint idx = blk * 256 + tid;
            float3 r = 0.0f;
            if (idx < s.verts) {
                if (round > 0) {
                    go[idx] += alpha * p[idx];
                    r = rest[idx].xyz - alpha * q[idx].xyz;
                    rest[idx].xyz = r;
                } else {
                    r = rest[idx].xyz;
                }
            }
            if (s.level_count > 0) {
                s_tmp[tid] = float4(r, 0.0f);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 32) {
                    uint g8 = blk * 32 + tid;
                    if (g8 < n8) {
                        float3 s8 = s_tmp[tid * 8].xyz + s_tmp[tid * 8 + 1].xyz + s_tmp[tid * 8 + 2].xyz +
                                    s_tmp[tid * 8 + 3].xyz + s_tmp[tid * 8 + 4].xyz + s_tmp[tid * 8 + 5].xyz +
                                    s_tmp[tid * 8 + 6].xyz + s_tmp[tid * 8 + 7].xyz;
                        left[s.tops[0] + g8] = float4(s8, 0.0f);
                        s_tmp[256 + tid] = float4(s8, 0.0f);
                    } else {
                        s_tmp[256 + tid] = float4(0.0f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (s.level_count >= 2 && tid < 4) {
                    uint g64 = blk * 4 + tid;
                    if (g64 < n64) {
                        float3 s64 = s_tmp[256 + tid * 8].xyz + s_tmp[256 + tid * 8 + 1].xyz +
                                     s_tmp[256 + tid * 8 + 2].xyz + s_tmp[256 + tid * 8 + 3].xyz +
                                     s_tmp[256 + tid * 8 + 4].xyz + s_tmp[256 + tid * 8 + 5].xyz +
                                     s_tmp[256 + tid * 8 + 6].xyz + s_tmp[256 + tid * 8 + 7].xyz;
                        left[s.tops[1] + g64] = float4(s64, 0.0f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        SOFT_MEET;
        // 5. coarsen_top (levels >= 2) on block 0.
        if (s.level_count > 2) {
            if (g.x == 0) {
                for (uint l = 2; l < s.level_count; l++) {
                    uint prev_off = s.tops[l - 1];
                    uint prev_cnt = uint((ulong(s.verts) + (1ul << (3 * l)) - 1ul) >> (3 * l));
                    uint cur_off = s.tops[l];
                    uint cur_cnt = (prev_cnt + 7) / 8;
                    for (uint cg = tid; cg < cur_cnt; cg += 256) {
                        float3 sum = 0.0f;
                        uint end = min(cg * 8 + 8, prev_cnt);
                        for (uint ck = cg * 8; ck < end; ck++) sum += left[prev_off + ck].xyz;
                        left[cur_off + cg] = float4(sum, 0.0f);
                    }
                    if (l + 1 < s.level_count) threadgroup_barrier(mem_flags::mem_device);
                }
            }
            SOFT_MEET;
        }
        // 6. relax (fuses dot(z, rest) AND final-round peak reduction reusing s_tmp).
        bool do_peak = round == w.rounds && w.before == 0;
        for (uint blk = g.x; blk < chunks; blk += G.x) {
            if (tid < 32) {
                uint base_i = blk * 256 + tid * 8;
                float3 cs = 0.0f;
                if (base_i < s.verts) {
                    for (uint l = 0; l < s.level_count; l++) {
                        uint gi = s.tops[l] + (base_i >> (3 * l + 3));
                        cs += times(groups[gi], left[gi].xyz);
                    }
                }
                s_coarse[tid] = cs;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint i = blk * 256 + tid;
            float dot_tr = 0.0f;
            if (i < s.verts) {
                if (x[i].w == 0) {
                    z[i] = 0;
                } else {
                    float3 r = rest[i].xyz, t = times(own[i], r) + s_coarse[tid >> 3];
                    dot_tr = dot(t, r);
                    z[i] = float4(t, dot_tr);
                }
            }
            s_part[sg] = simd_sum(dot_tr);
            if (do_peak) s_tmp[tid] = float4(dot_tr > 0.0f ? dot_tr : 0.0f, as_type<float>(dot_tr > 0.0f ? i : 0xffffffffu), 0, 0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float total = 0.0f;
                for (uint j = 0; j < 8; j++) total += s_part[j];
                some[blk] = total;
            }
            if (do_peak) {
                for (uint st = 128; st > 0; st >>= 1) {
                    if (tid < st) {
                        float am = s_tmp[tid].x, bm = s_tmp[tid + st].x;
                        uint ap = as_type<uint>(s_tmp[tid].y), bp = as_type<uint>(s_tmp[tid + st].y);
                        if (bm > am || (bm == am && bp < ap)) s_tmp[tid] = s_tmp[tid + st];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid == 0) peaks[blk] = Peak{s_tmp[0].x, as_type<uint>(s_tmp[0].y)};
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        SOFT_MEET;
        // 7a. Final round: tell on block 0 and exit.
        if (round == w.rounds) {
            if (g.x == 0) {
                float sum = 0.0f;
                Peak best = {0.0f, 0xffffffffu};
                for (uint i = tid; i < chunks; i += 256) {
                    sum += some[i];
                    if (!w.before) {
                        Peak pk = peaks[i];
                        if (pk.most > best.most || (pk.most == best.most && pk.point < best.point)) best = pk;
                    }
                }
                float sg_sum = simd_sum(sum);
                s_tmp[tid] = float4(best.most, as_type<float>(best.point), 0, 0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (!w.before) {
                    for (uint st = 128; st > 0; st >>= 1) {
                        if (tid < st) {
                            float am = s_tmp[tid].x, bm = s_tmp[tid + st].x;
                            uint ap = as_type<uint>(s_tmp[tid].y), bp = as_type<uint>(s_tmp[tid + st].y);
                            if (bm > am || (bm == am && bp < ap)) s_tmp[tid] = s_tmp[tid + st];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                if ((tid & 31) == 0) s_part[sg] = sg_sum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    float t = s_part[0] + s_part[1] + s_part[2] + s_part[3] + s_part[4] + s_part[5] + s_part[6] + s_part[7];
                    k[0] = rz;
                    k[1] = alpha;
                    k[3] = rz0;
                    k[4] = broken;
                    if (unreal(t) || unreal(rz) || unreal(alpha) || unreal(rz0)) {
                        atomic_fetch_add_explicit(tally + 1, 1, memory_order_relaxed);
                    } else {
                        if (broken > 0) atomic_fetch_add_explicit(tally, 1, memory_order_relaxed);
                        if (w.before) {
                            if (w.solve == 0) told[2] += rz0;
                            if (w.last_newton) told[3] += t;
                        } else {
                            told[0] += rz0;
                            told[1] += t;
                            course[w.rounds] += t;
                            Peak wp = {s_tmp[0].x, as_type<uint>(s_tmp[0].y)};
                            if (wp.most > worst->most) *worst = wp;
                        }
                    }
                }
            }
            return;
        }
        // 7b. Fused set_blend (replicated per block from L2-hot some[0..chunks]) + aim_on: one meeting less.
        float sum = 0.0f;
        for (uint i = tid; i < chunks; i += 256) sum += some[i];
        s_part[sg] = simd_sum(sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t_rz = s_part[0] + s_part[1] + s_part[2] + s_part[3] + s_part[4] + s_part[5] + s_part[6] + s_part[7];
        float beta = round > 0 && rz > 0 ? t_rz / rz : 0.0f;
        rz = t_rz;
        if (round == 0) {
            rz0 = t_rz;
            broken = 0.0f;
        }
        if (g.x == 0 && tid == 0 && !w.before) course[round] += t_rz;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 8. aim_on.
        for (uint i = gid; i < s.verts; i += stride) {
            p[i] = float4(z[i].xyz + beta * p[i].xyz, 0);
        }
        SOFT_MEET;
    }
}
