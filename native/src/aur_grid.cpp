// Wave-band grid builder, bit for bit with the Python reference: build with -ffp-contract=off.
#include "aur_native.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

namespace {

// fdtd._dot3: fixed summation order, as the reference (never BLAS)
inline double dot3(const double* a, const double* b) {
    return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
}

inline double np_min(double a, double b) {
    if (a != a) return a;
    if (b != b) return b;
    return a < b ? a : b;
}

inline double np_clip01(double x) {
    if (x != x) return x;
    double y = x < 0.0 ? 0.0 : x;
    return y > 1.0 ? 1.0 : y;
}

double seg_dist(const double* P, const double* p, const double* q) {
    double pq[3], pp[3], r[3];
    for (int k = 0; k < 3; ++k) { pq[k] = q[k] - p[k]; pp[k] = P[k] - p[k]; }
    double t = np_clip01(dot3(pp, pq) / dot3(pq, pq));
    for (int k = 0; k < 3; ++k) r[k] = P[k] - (p[k] + t * pq[k]);
    return std::sqrt(dot3(r, r));
}

/** fdtd._point_tri_dist for one point. */
double point_tri_dist(const double* P, const double* a, const double* b, const double* c) {
    double ab[3], ac[3], ap[3], bp[3], cp[3];
    for (int k = 0; k < 3; ++k) {
        ab[k] = b[k] - a[k]; ac[k] = c[k] - a[k];
        ap[k] = P[k] - a[k]; bp[k] = P[k] - b[k]; cp[k] = P[k] - c[k];
    }
    double d1 = dot3(ap, ab), d2 = dot3(ap, ac), d3 = dot3(bp, ab);
    double d4 = dot3(bp, ac), d5 = dot3(cp, ab), d6 = dot3(cp, ac);
    double va = d3 * d6 - d5 * d4;
    double vb = d5 * d2 - d1 * d6;
    double vc = d1 * d4 - d3 * d2;
    double denom = (va + vb) + vc;
    if (std::fabs(denom) < 1e-30) denom = 1e-30;
    double v = vb / denom, w = vc / denom;
    if (va >= 0 && vb >= 0 && vc >= 0) {
        double r[3];
        for (int k = 0; k < 3; ++k) r[k] = P[k] - ((a[k] + v * ab[k]) + w * ac[k]);
        return std::sqrt(dot3(r, r));
    }
    return np_min(np_min(seg_dist(P, a, b), seg_dist(P, b, c)), seg_dist(P, c, a));
}

inline void cross3(const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

int resolve_threads(int32_t n_threads) {
    if (n_threads > 0) return n_threads;
#if defined(__linux__)
    // the CPUs this process may run on (a batch job's share), not all those of the node
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0 && CPU_COUNT(&set) > 0)
        return CPU_COUNT(&set);
#endif
    unsigned h = std::thread::hardware_concurrency();
    return h ? static_cast<int>(h) : 4;
}

/** Runs fn(chunk) for chunk in [0, n_chunks) on a pool, dynamic scheduling. */
template <class Fn>
void parallel_chunks(int64_t n_chunks, int n_threads, Fn fn) {
    std::atomic<int64_t> next(0);
    auto work = [&]() {
        for (;;) {
            int64_t c = next.fetch_add(1);
            if (c >= n_chunks) break;
            fn(c);
        }
    };
    int nt = static_cast<int>(std::min<int64_t>(n_threads, n_chunks));
    if (nt <= 1) { work(); return; }
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; ++t) pool.emplace_back(work);
    for (auto& th : pool) th.join();
}

/** dst[0, n) = v on all threads: the pages are first touched by the threads that use them. */
template <class T>
void parallel_fill(T* dst, int64_t n, T v, int n_threads) {
    const int64_t chunk = std::max<int64_t>(1 << 16, n / (8 * n_threads) + 1);
    parallel_chunks((n + chunk - 1) / chunk, n_threads, [&](int64_t c) {
        std::fill(dst + c * chunk, dst + std::min(n, (c + 1) * chunk), v);
    });
}

struct TriBox { int64_t i0[3], i1[3]; bool ok; };

/** Box [i0, i1) of the cells (centres origin + i dx) within rad of the triangle bbox. */
TriBox tri_box(const double* a, const double* b, const double* c, const double* origin,
               double d, double rad, const int64_t* n) {
    TriBox t;
    t.ok = true;
    for (int k = 0; k < 3; ++k) {
        double lo = std::min(std::min(a[k], b[k]), c[k]) - rad;
        double hi = std::max(std::max(a[k], b[k]), c[k]) + rad;
        t.i0[k] = std::max<int64_t>(static_cast<int64_t>(std::floor((lo - origin[k]) / d)), 0);
        t.i1[k] = std::min<int64_t>(static_cast<int64_t>(std::ceil((hi - origin[k]) / d)) + 1, n[k]);
        if (t.i0[k] >= t.i1[k]) t.ok = false;
    }
    return t;
}

/** Triangles of each x chunk, in ascending index order (the per-cell update order). */
std::vector<std::vector<int32_t>> bucket_by_x(const std::vector<TriBox>& boxes, int64_t chunk,
                                              int64_t n_chunks) {
    std::vector<std::vector<int32_t>> out(n_chunks);
    for (size_t t = 0; t < boxes.size(); ++t) {
        if (!boxes[t].ok) continue;
        int64_t c0 = boxes[t].i0[0] / chunk, c1 = (boxes[t].i1[0] - 1) / chunk;
        for (int64_t c = c0; c <= c1; ++c) out[c].push_back(static_cast<int32_t>(t));
    }
    return out;
}

const int OFFS6[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};

}  // namespace

extern "C" {

/** fdtd.voxelize, triangle loop: solid / matid / nrmq from the triangle soup (tv: n_tri x 9). */
AUR_API int32_t aur_grid_voxelize(const double* tv, int32_t n_tri, const int32_t* tri_mat,
                                  const double* origin, double dx, const int32_t* n32,
                                  uint8_t* solid, int32_t* matid, uint8_t* nrmq,
                                  int32_t n_threads) {
    const int64_t n[3] = {n32[0], n32[1], n32[2]};
    const int64_t n_cells = n[0] * n[1] * n[2];
    const int nt = resolve_threads(n_threads);
    std::unique_ptr<float[]> best_buf(new float[static_cast<size_t>(n_cells)]);
    float* best = best_buf.get();
    const int64_t plane = n[1] * n[2];
    parallel_chunks(n[0], nt, [&](int64_t i) {
        const int64_t a = i * plane, b = a + plane;
        std::memset(solid + a, 0, static_cast<size_t>(plane));
        std::fill(matid + a, matid + b, -1);
        std::memset(nrmq + 3 * a, 255, static_cast<size_t>(3 * plane));
        std::fill(best + a, best + b, std::numeric_limits<float>::infinity());
    });
    const double rad = (0.5 * std::sqrt(3.0)) * dx;
    std::vector<uint8_t> tnq(static_cast<size_t>(3) * n_tri);
    std::vector<TriBox> boxes(n_tri);
    for (int32_t t = 0; t < n_tri; ++t) {
        const double* a = tv + 9 * t; const double* b = a + 3; const double* c = a + 6;
        double e1[3], e2[3], tn[3];
        for (int k = 0; k < 3; ++k) { e1[k] = b[k] - a[k]; e2[k] = c[k] - a[k]; }
        cross3(e1, e2, tn);
        double nl = std::max(std::sqrt(dot3(tn, tn)), 1e-30);
        for (int k = 0; k < 3; ++k) {
            double q = std::min(std::fabs(tn[k] / nl) * 255.0, 255.0);
            tnq[3 * t + k] = static_cast<uint8_t>(q);
        }
        boxes[t] = tri_box(a, b, c, origin, dx, rad, n);
    }
    const int64_t chunk = std::max<int64_t>(1, n[0] / (8 * nt));
    const int64_t n_chunks = (n[0] + chunk - 1) / chunk;
    auto buckets = bucket_by_x(boxes, chunk, n_chunks);
    parallel_chunks(n_chunks, nt, [&](int64_t ch) {
        const int64_t x_lo = ch * chunk, x_hi = std::min(n[0], x_lo + chunk);
        for (int32_t t : buckets[ch]) {
            const TriBox& bx = boxes[t];
            const double* a = tv + 9 * t; const double* b = a + 3; const double* c = a + 6;
            for (int64_t i = std::max(bx.i0[0], x_lo); i < std::min(bx.i1[0], x_hi); ++i)
                for (int64_t j = bx.i0[1]; j < bx.i1[1]; ++j)
                    for (int64_t k = bx.i0[2]; k < bx.i1[2]; ++k) {
                        double P[3] = {origin[0] + dx * static_cast<double>(i),
                                       origin[1] + dx * static_cast<double>(j),
                                       origin[2] + dx * static_cast<double>(k)};
                        double d = point_tri_dist(P, a, b, c);
                        if (!(d <= rad)) continue;
                        const int64_t id = (i * n[1] + j) * n[2] + k;
                        solid[id] = 1;
                        if (d < static_cast<double>(best[id])) {
                            matid[id] = tri_mat[t];
                            nrmq[3 * id] = tnq[3 * t];
                            nrmq[3 * id + 1] = tnq[3 * t + 1];
                            nrmq[3 * id + 2] = tnq[3 * t + 2];
                            best[id] = static_cast<float>(d);
                        }
                    }
        }
    });
    return 0;
}

/** fdtd._flood_air: the 6-connected non-solid component of the seed cell; returns its size.
 *  All hardware threads (aur_grid_flood_mt takes a count). */
AUR_API int64_t aur_grid_flood(const uint8_t* solid, const int32_t* n32, int64_t seed,
                               uint8_t* air) {
    return aur_grid_flood_mt(solid, n32, seed, air, 0);
}

/** aur_grid_flood on n_threads threads, without a step per distance from the seed: the
 *  non-solid cells form runs along k, runs that touch (same k in a neighbour row) are joined
 *  in a lock-free union-find, and the air is the set of runs joined to the seed's. The
 *  component is the same whatever the order of the joins. */
AUR_API int64_t aur_grid_flood_mt(const uint8_t* solid, const int32_t* n32, int64_t seed,
                                  uint8_t* air, int32_t n_threads) {
    const int64_t n[3] = {n32[0], n32[1], n32[2]};
    const int64_t n_cells = n[0] * n[1] * n[2];
    const int nt = resolve_threads(n_threads);
    parallel_fill<uint8_t>(air, n_cells, 0, nt);
    if (seed < 0 || seed >= n_cells || solid[seed]) return 0;
    const int64_t n_rows = n[0] * n[1];
    // runs [k0, k1) of non-solid cells, row by row: counts, then offsets, then the runs
    std::vector<int64_t> row0(static_cast<size_t>(n_rows) + 1, 0);
    parallel_chunks(n[0], nt, [&](int64_t i) {
        for (int64_t j = 0; j < n[1]; ++j) {
            const uint8_t* s = solid + (i * n[1] + j) * n[2];
            int64_t c = 0;
            for (int64_t k = 0; k < n[2]; ++k)
                c += (!s[k] && (k == 0 || s[k - 1])) ? 1 : 0;
            row0[static_cast<size_t>(i * n[1] + j) + 1] = c;
        }
    });
    for (int64_t r = 0; r < n_rows; ++r) row0[static_cast<size_t>(r) + 1] += row0[static_cast<size_t>(r)];
    const int64_t n_runs = row0[static_cast<size_t>(n_rows)];
    std::unique_ptr<int32_t[]> k0(new int32_t[static_cast<size_t>(n_runs)]);
    std::unique_ptr<int32_t[]> k1(new int32_t[static_cast<size_t>(n_runs)]);
    std::unique_ptr<std::atomic<int64_t>[]> parent(new std::atomic<int64_t>[static_cast<size_t>(n_runs)]);
    parallel_chunks(n[0], nt, [&](int64_t i) {
        for (int64_t j = 0; j < n[1]; ++j) {
            const int64_t row = i * n[1] + j;
            const uint8_t* s = solid + row * n[2];
            int64_t q = row0[static_cast<size_t>(row)];
            for (int64_t k = 0; k < n[2];) {
                if (s[k]) { ++k; continue; }
                int64_t e = k;
                while (e < n[2] && !s[e]) ++e;
                k0[q] = static_cast<int32_t>(k);
                k1[q] = static_cast<int32_t>(e);
                parent[q].store(q, std::memory_order_relaxed);
                ++q;
                k = e;
            }
        }
    });
    // roots are linked larger index under smaller, so no cycle can form; finds halve paths
    auto find = [&](int64_t x) {
        for (;;) {
            int64_t p = parent[x].load(std::memory_order_relaxed);
            if (p == x) return x;
            const int64_t g = parent[p].load(std::memory_order_relaxed);
            if (g != p) parent[x].compare_exchange_weak(p, g, std::memory_order_relaxed);
            x = g;
        }
    };
    auto unite = [&](int64_t a, int64_t b) {
        for (;;) {
            a = find(a);
            b = find(b);
            if (a == b) return;
            if (a < b) std::swap(a, b);
            int64_t expect = a;
            if (parent[a].compare_exchange_strong(expect, b, std::memory_order_relaxed)) return;
        }
    };
    // join the runs of two rows wherever their k ranges overlap (sorted runs, one sweep)
    auto join_rows = [&](int64_t ra, int64_t rb) {
        int64_t p = row0[static_cast<size_t>(ra)], pe = row0[static_cast<size_t>(ra) + 1];
        int64_t q = row0[static_cast<size_t>(rb)], qe = row0[static_cast<size_t>(rb) + 1];
        while (p < pe && q < qe) {
            if (k0[p] < k1[q] && k0[q] < k1[p]) unite(p, q);
            if (k1[p] < k1[q]) ++p;
            else ++q;
        }
    };
    parallel_chunks(n[0], nt, [&](int64_t i) {
        for (int64_t j = 0; j < n[1]; ++j) {
            const int64_t row = i * n[1] + j;
            if (j + 1 < n[1]) join_rows(row, row + 1);
            if (i + 1 < n[0]) join_rows(row, row + n[1]);
        }
    });
    const int64_t s_row = seed / n[2], s_k = seed % n[2];
    int64_t s_run = row0[static_cast<size_t>(s_row)];
    while (!(k0[s_run] <= s_k && s_k < k1[s_run])) ++s_run;
    const int64_t root = find(s_run);
    std::vector<int64_t> cnt(static_cast<size_t>(n[0]), 0);
    parallel_chunks(n[0], nt, [&](int64_t i) {
        int64_t c = 0;
        for (int64_t row = i * n[1]; row < (i + 1) * n[1]; ++row)
            for (int64_t q = row0[static_cast<size_t>(row)]; q < row0[static_cast<size_t>(row) + 1]; ++q) {
                if (find(q) != root) continue;
                std::memset(air + row * n[2] + k0[q], 1, static_cast<size_t>(k1[q] - k0[q]));
                c += k1[q] - k0[q];
            }
        cnt[static_cast<size_t>(i)] = c;
    });
    int64_t count = 0;
    for (int64_t v : cnt) count += v;
    return count;
}

/** conformal.fine_air_fractions after its RAM check: fine conservative raster at dx_f (centres
 *  org_f + i dx_f), fine air = open subcells of coarse air cells grown by at most n_iter
 *  6-connected steps through open subcells, frac = air subcells / F^3 per coarse cell. */
AUR_API int32_t aur_grid_fine_fraction(const double* tv, int32_t n_tri, const double* org_f,
                                       double dx_f, const int32_t* nc32, int32_t F,
                                       const uint8_t* air_coarse, int32_t n_iter, double* frac,
                                       int32_t n_threads) {
    const int64_t nc[3] = {nc32[0], nc32[1], nc32[2]};
    const int64_t n[3] = {nc[0] * F, nc[1] * F, nc[2] * F};
    const int64_t n_fine = n[0] * n[1] * n[2];
    const int64_t sx = n[1] * n[2], sy = n[2];
    const int nt = resolve_threads(n_threads);
    // 0 = open, 1 = fine solid, 2 = fine air
    std::unique_ptr<uint8_t[]> mark_buf(new uint8_t[static_cast<size_t>(n_fine)]);
    uint8_t* mark = mark_buf.get();
    parallel_chunks(n[0], nt, [&](int64_t i) { std::memset(mark + i * sx, 0, static_cast<size_t>(sx)); });
    const double rad = (0.5 * std::sqrt(3.0)) * dx_f;
    std::vector<TriBox> boxes(n_tri);
    std::vector<double> nrms(static_cast<size_t>(3) * n_tri);
    for (int32_t t = 0; t < n_tri; ++t) {
        const double* a = tv + 9 * t; const double* b = a + 3; const double* c = a + 6;
        double e1[3], e2[3], nr[3];
        for (int k = 0; k < 3; ++k) { e1[k] = b[k] - a[k]; e2[k] = c[k] - a[k]; }
        cross3(e1, e2, nr);
        double nl = std::sqrt(dot3(nr, nr));
        if (nl < 1e-14) { boxes[t].ok = false; continue; }
        for (int k = 0; k < 3; ++k) nrms[3 * t + k] = nr[k] / nl;
        boxes[t] = tri_box(a, b, c, org_f, dx_f, rad, n);
    }
    const int64_t chunk = std::max<int64_t>(1, n[0] / (8 * nt));
    const int64_t n_chunks = (n[0] + chunk - 1) / chunk;
    auto buckets = bucket_by_x(boxes, chunk, n_chunks);
    parallel_chunks(n_chunks, nt, [&](int64_t ch) {
        const int64_t x_lo = ch * chunk, x_hi = std::min(n[0], x_lo + chunk);
        for (int32_t t : buckets[ch]) {
            const TriBox& bx = boxes[t];
            const double* a = tv + 9 * t; const double* b = a + 3; const double* c = a + 6;
            const double* nr = &nrms[3 * t];
            for (int64_t i = std::max(bx.i0[0], x_lo); i < std::min(bx.i1[0], x_hi); ++i)
                for (int64_t j = bx.i0[1]; j < bx.i1[1]; ++j)
                    for (int64_t k = bx.i0[2]; k < bx.i1[2]; ++k) {
                        double P[3] = {org_f[0] + dx_f * static_cast<double>(i),
                                       org_f[1] + dx_f * static_cast<double>(j),
                                       org_f[2] + dx_f * static_cast<double>(k)};
                        double pa[3] = {P[0] - a[0], P[1] - a[1], P[2] - a[2]};
                        if (!(std::fabs(dot3(pa, nr)) <= rad)) continue;
                        if (point_tri_dist(P, a, b, c) <= rad)
                            mark[(i * n[1] + j) * n[2] + k] = 1;
                    }
        }
    });
    // open subcells of the coarse air cells become fine air; rows of F subcells per coarse
    // cell, without an index division per subcell
    parallel_chunks(n[0], nt, [&](int64_t i) {
        const int64_t I = i / F;
        for (int64_t J = 0; J < nc[1]; ++J) {
            const uint8_t* ac = air_coarse + (I * nc[1] + J) * nc[2];
            for (int64_t b = 0; b < F; ++b) {
                uint8_t* row = mark + i * sx + (J * F + b) * sy;
                for (int64_t K = 0; K < nc[2]; ++K) {
                    if (!ac[K]) continue;
                    uint8_t* c = row + K * F;
                    for (int64_t q = 0; q < F; ++q)
                        if (c[q] == 0) c[q] = 2;
                }
            }
        }
    });
    auto neighbours = [&](int64_t id, int64_t* nb) {
        const int64_t i = id / sx, r = id - i * sx, j = r / sy, k = r - j * sy;
        nb[0] = i + 1 < n[0] ? id + sx : -1; nb[1] = i > 0 ? id - sx : -1;
        nb[2] = j + 1 < n[1] ? id + sy : -1; nb[3] = j > 0 ? id - sy : -1;
        nb[4] = k + 1 < n[2] ? id + 1 : -1; nb[5] = k > 0 ? id - 1 : -1;
    };
    // the front: fine air next to an open subcell, plane by plane in index order. The grown
    // set does not depend on the order of the work, so both passes are threaded; a cell is
    // claimed once by an atomic exchange
    std::vector<std::vector<int64_t>> part(static_cast<size_t>(n[0]));
    parallel_chunks(n[0], nt, [&](int64_t i) {
        std::vector<int64_t>& v = part[static_cast<size_t>(i)];
        for (int64_t j = 0; j < n[1]; ++j) {
            const int64_t base = i * sx + j * sy;
            for (int64_t k = 0; k < n[2]; ++k) {
                const int64_t id = base + k;
                if (mark[id] != 2) continue;
                if ((i + 1 < n[0] && mark[id + sx] == 0) || (i > 0 && mark[id - sx] == 0)
                    || (j + 1 < n[1] && mark[id + sy] == 0) || (j > 0 && mark[id - sy] == 0)
                    || (k + 1 < n[2] && mark[id + 1] == 0) || (k > 0 && mark[id - 1] == 0))
                    v.push_back(id);
            }
        }
    });
    std::vector<int64_t> cur;
    for (auto& v : part) { cur.insert(cur.end(), v.begin(), v.end()); std::vector<int64_t>().swap(v); }
    for (int32_t it = 0; it < n_iter && !cur.empty(); ++it) {
        const int64_t m = static_cast<int64_t>(cur.size());
        const int64_t n_par = std::max<int64_t>(1, std::min<int64_t>(8 * nt, m / 4096 + 1));
        std::vector<std::vector<int64_t>> nx(static_cast<size_t>(n_par));
        parallel_chunks(n_par, nt, [&](int64_t c) {
            std::vector<int64_t>& v = nx[static_cast<size_t>(c)];
            for (int64_t e = c * m / n_par; e < (c + 1) * m / n_par; ++e) {
                int64_t nb[6];
                neighbours(cur[static_cast<size_t>(e)], nb);
                for (int64_t q : nb)
                    if (q >= 0 && __atomic_load_n(&mark[q], __ATOMIC_RELAXED) == 0
                        && __atomic_exchange_n(&mark[q], static_cast<uint8_t>(2), __ATOMIC_RELAXED) == 0)
                        v.push_back(q);
            }
        });
        cur.clear();
        for (auto& v : nx) cur.insert(cur.end(), v.begin(), v.end());
    }
    const double vol = static_cast<double>(F) * static_cast<double>(F) * static_cast<double>(F);
    parallel_chunks(nc[0], nt, [&](int64_t I) {
        for (int64_t J = 0; J < nc[1]; ++J)
            for (int64_t K = 0; K < nc[2]; ++K) {
                int64_t cnt = 0;
                for (int64_t a = 0; a < F; ++a)
                    for (int64_t b = 0; b < F; ++b) {
                        const int64_t base = ((I * F + a) * n[1] + (J * F + b)) * n[2] + K * F;
                        for (int64_t c = 0; c < F; ++c) cnt += mark[base + c] == 2;
                    }
                frac[(I * nc[1] + J) * nc[2] + K] = static_cast<double>(cnt) / vol;
            }
    });
    return F;
}

}  // extern "C"

namespace {

struct Poly {
    double v[24][3];
    int n = 0;
};

/** conformal._clip_poly_f (Sutherland-Hodgman, half-open convention). */
void clip_poly(const Poly& in, int axis, double value, bool keep_below, Poly& out) {
    out.n = 0;
    for (int i = 0; i < in.n; ++i) {
        const double* a = in.v[i];
        const double* b = in.v[(i + 1) % in.n];
        double da = a[axis] - value, db = b[axis] - value;
        bool ina = keep_below ? (da <= 0) : (da >= 0);
        bool inb = keep_below ? (db <= 0) : (db >= 0);
        if (ina) { std::memcpy(out.v[out.n], a, sizeof(double) * 3); ++out.n; }
        if (ina != inb) {
            double t = da / (da - db);
            for (int k = 0; k < 3; ++k) out.v[out.n][k] = a[k] + t * (b[k] - a[k]);
            ++out.n;
        }
    }
}

/** conformal._poly_area_f. */
double poly_area(const Poly& p) {
    if (p.n < 3) return 0.0;
    const double* p0 = p.v[0];
    double s[3] = {0.0, 0.0, 0.0};
    for (int i = 1; i < p.n - 1; ++i) {
        double u0 = p.v[i][0] - p0[0], u1 = p.v[i][1] - p0[1], u2 = p.v[i][2] - p0[2];
        double v0 = p.v[i + 1][0] - p0[0], v1 = p.v[i + 1][1] - p0[1], v2 = p.v[i + 1][2] - p0[2];
        s[0] += u1 * v2 - u2 * v1;
        s[1] += u2 * v0 - u0 * v2;
        s[2] += u0 * v1 - u1 * v0;
    }
    return 0.5 * std::sqrt(dot3(s, s));
}

struct Piece { int64_t cell; int32_t ax, side; double val; };

/** conformal._nearest_air_face: true and (cell, face) of the nearest air cell, or false.
 *  The BFS stays within max_depth <= 4 cells of the start: seen = a local 9^3 bitmap, and
 *  the queues hold at most its 729 cells. */
bool nearest_air_face(const uint8_t* air, const int64_t* n, int64_t i, int64_t j, int64_t k,
                      int ax, int side, int max_depth, int64_t* cell_out, int* f_out) {
    constexpr int R = 4, S = 2 * R + 1, CAP = S * S * S;
    if (max_depth > R) max_depth = R;
    uint8_t seen[CAP];
    std::memset(seen, 0, sizeof(seen));
    int64_t qa[CAP][3], qb[CAP][3];
    int64_t (*queue)[3] = qa;
    int64_t (*nxt)[3] = qb;
    int nq = 1, nn = 0;
    auto local = [&](const int64_t* p) {
        return ((p[0] - i + R) * S + (p[1] - j + R)) * S + (p[2] - k + R);
    };
    queue[0][0] = i; queue[0][1] = j; queue[0][2] = k;
    seen[local(queue[0])] = 1;
    auto is_air = [&](int64_t a, int64_t b, int64_t c) { return air[(a * n[1] + b) * n[2] + c] != 0; };
    for (int depth = 0; depth < max_depth; ++depth) {
        nn = 0;
        for (int e = 0; e < nq; ++e) {
            const int64_t* cell = queue[e];
            for (const auto& o : OFFS6) {
                int64_t p[3] = {cell[0] + o[0], cell[1] + o[1], cell[2] + o[2]};
                if (!(0 <= p[0] && p[0] < n[0] && 0 <= p[1] && p[1] < n[1] && 0 <= p[2] && p[2] < n[2]))
                    continue;
                const int64_t lp = local(p);
                if (seen[lp]) continue;
                seen[lp] = 1;
                if (!is_air(p[0], p[1], p[2])) {
                    std::memcpy(nxt[nn++], p, sizeof(p));
                    continue;
                }
                int prefs[6];
                prefs[0] = 2 * ax + (side < 0 ? 1 : 0);
                int m = 1;
                for (int f = 0; f < 6; ++f) if (f != prefs[0]) prefs[m++] = f;
                for (int f : prefs) {
                    int a2 = f / 2;
                    int64_t sgn = (f % 2) ? 1 : -1;
                    int64_t q[3] = {p[0], p[1], p[2]};
                    q[a2] += sgn;
                    bool inb = 0 <= q[a2] && q[a2] < n[a2];
                    if (!inb || !is_air(q[0], q[1], q[2])) {
                        *cell_out = (p[0] * n[1] + p[1]) * n[2] + p[2];
                        *f_out = f;
                        return true;
                    }
                }
            }
        }
        std::swap(queue, nxt);
        nq = nn;
        if (nq == 0) break;
    }
    return false;
}

/** A share of one triangle's work: the x planes [i0, i1) of its cell box. */
struct WallUnit { int32_t t; int64_t i0, i1; };

/** The keys (cell, axis, side) of conformal.wall_face_areas, gathered without a sequential
 *  pass.
 *
 *  Pieces (face_projections) are computed per work unit: a triangle, or for a large one a
 *  range of its x planes, so that a few huge triangles do not serialize. The pieces of a
 *  triangle are in its cell loop order (x planes ascending), and their global position
 *  (triangle, then that order) is the insertion order of the Python dict. Keys are merged
 *  per bucket of x planes, each summed in triangle order; the global key order is the
 *  order of their first pieces. */
struct WallKeys {
    int64_t n_keys = 0;
    std::vector<int64_t> key;     // (cell * 3 + ax) * 2 + (side > 0), in global order
    std::vector<double> val;
    // per bucket: its key cells and the sum of each cell's keys in global order
    std::vector<std::vector<int64_t>> cell;
    std::vector<std::vector<double>> cell_sum;
};

WallKeys wall_keys(const double* tv_in, int32_t n_tri, const double* origin_center, double dx,
                   const int64_t* n, const uint8_t* air, int nt) {
    const double eps = dx * 1e-9;
    const double shift[3] = {eps * 1.0, eps * 1.6180339887, eps * 2.6180339887};
    const double origin[3] = {origin_center[0] - 0.5 * dx, origin_center[1] - 0.5 * dx,
                              origin_center[2] - 0.5 * dx};
    const double rad = (0.5 * std::sqrt(3.0)) * dx;
    const int64_t plane = n[1] * n[2];
    struct Tri { double v[3][3]; double nrm[3]; int64_t lo[3], hi[3]; bool ok; };
    std::vector<Tri> tris(static_cast<size_t>(n_tri));
    std::vector<WallUnit> units;
    int64_t box_total = 0;
    for (int32_t t = 0; t < n_tri; ++t) {
        Tri& T = tris[static_cast<size_t>(t)];
        for (int q = 0; q < 3; ++q)
            for (int k = 0; k < 3; ++k)
                T.v[q][k] = tv_in[9 * static_cast<int64_t>(t) + 3 * q + k] + shift[k];
        double e1[3], e2[3];
        for (int k = 0; k < 3; ++k) { e1[k] = T.v[1][k] - T.v[0][k]; e2[k] = T.v[2][k] - T.v[0][k]; }
        cross3(e1, e2, T.nrm);
        double a2 = std::sqrt(dot3(T.nrm, T.nrm));
        T.ok = !(a2 < 1e-14);
        if (!T.ok) continue;
        for (int k = 0; k < 3; ++k) T.nrm[k] = T.nrm[k] / a2;
        for (int k = 0; k < 3; ++k) {
            double mn = std::min(std::min(T.v[0][k], T.v[1][k]), T.v[2][k]);
            double mx = std::max(std::max(T.v[0][k], T.v[1][k]), T.v[2][k]);
            T.lo[k] = std::max<int64_t>(static_cast<int64_t>(std::floor((mn - origin[k]) / dx)) - 1, 0);
            T.hi[k] = std::min<int64_t>(static_cast<int64_t>(std::floor((mx - origin[k]) / dx)) + 1, n[k] - 1);
            if (T.lo[k] > T.hi[k]) T.ok = false;
        }
        if (!T.ok) continue;
        box_total += (T.hi[0] - T.lo[0] + 1) * (T.hi[1] - T.lo[1] + 1) * (T.hi[2] - T.lo[2] + 1);
    }
    // about 16 units per thread for the whole work: a triangle with a larger box is split
    // by planes (the order of its pieces does not depend on the split)
    const int64_t unit_cells = std::max<int64_t>(1 << 12, box_total / (16 * nt) + 1);
    for (int32_t t = 0; t < n_tri; ++t) {
        const Tri& T = tris[static_cast<size_t>(t)];
        if (!T.ok) continue;
        const int64_t per_plane = (T.hi[1] - T.lo[1] + 1) * (T.hi[2] - T.lo[2] + 1);
        const int64_t step = std::max<int64_t>(1, unit_cells / per_plane);
        for (int64_t i = T.lo[0]; i <= T.hi[0]; i += step)
            units.push_back({t, i, std::min(T.hi[0] + 1, i + step)});
    }
    const int64_t n_units = static_cast<int64_t>(units.size());
    std::vector<std::vector<Piece>> pieces(static_cast<size_t>(n_units));
    parallel_chunks(n_units, nt, [&](int64_t u) {
        const WallUnit& U = units[static_cast<size_t>(u)];
        const Tri& T = tris[static_cast<size_t>(U.t)];
        double w_ax[3];
        int sides[3];
        for (int k = 0; k < 3; ++k) { w_ax[k] = T.nrm[k] * T.nrm[k]; sides[k] = T.nrm[k] > 0 ? 1 : -1; }
        std::vector<Piece>& out = pieces[static_cast<size_t>(u)];
        Poly p0, p1, p2;
        for (int64_t i = U.i0; i < U.i1; ++i)
            for (int64_t j = T.lo[1]; j <= T.hi[1]; ++j)
                for (int64_t k = T.lo[2]; k <= T.hi[2]; ++k) {
                    const int64_t id = (i * n[1] + j) * n[2] + k;
                    if (air[id]) continue;
                    double ctr[3] = {origin[0] + (static_cast<double>(i) + 0.5) * dx,
                                     origin[1] + (static_cast<double>(j) + 0.5) * dx,
                                     origin[2] + (static_cast<double>(k) + 0.5) * dx};
                    double r[3] = {ctr[0] - T.v[0][0], ctr[1] - T.v[0][1], ctr[2] - T.v[0][2]};
                    if (!(std::fabs(dot3(r, T.nrm)) <= rad)) continue;
                    const double c0[3] = {origin[0] + static_cast<double>(i) * dx,
                                          origin[1] + static_cast<double>(j) * dx,
                                          origin[2] + static_cast<double>(k) * dx};
                    p0.n = 3;
                    for (int q = 0; q < 3; ++q) std::memcpy(p0.v[q], T.v[q], sizeof(double) * 3);
                    bool keep = true;
                    for (int a = 0; a < 3 && keep; ++a) {
                        clip_poly(p0, a, c0[a], false, p1);
                        if (p1.n < 3) { keep = false; break; }
                        clip_poly(p1, a, c0[a] + dx, true, p2);
                        if (p2.n < 3) { keep = false; break; }
                        p0 = p2;
                    }
                    if (!keep) continue;
                    double A = poly_area(p0);
                    if (A <= 0) continue;
                    for (int a = 0; a < 3; ++a) {
                        if (w_ax[a] < 1e-6) continue;
                        out.push_back({id, a, sides[a], A * w_ax[a]});
                    }
                }
    });
    // global position of every piece: units in order (triangle, then x planes)
    std::vector<int64_t> uoff(static_cast<size_t>(n_units) + 1, 0);
    for (int64_t u = 0; u < n_units; ++u)
        uoff[static_cast<size_t>(u) + 1] = uoff[static_cast<size_t>(u)]
                                           + static_cast<int64_t>(pieces[static_cast<size_t>(u)].size());
    const int64_t n_pieces = uoff[static_cast<size_t>(n_units)];
    // buckets of x planes: each merges the pieces of its cells, units in order
    const int64_t n_b = std::max<int64_t>(1, std::min<int64_t>(n[0], 8 * nt));
    const int64_t cs = (n[0] + n_b - 1) / n_b;
    std::vector<std::vector<int64_t>> bunits(static_cast<size_t>(n_b));
    for (int64_t u = 0; u < n_units; ++u) {
        if (pieces[static_cast<size_t>(u)].empty()) continue;
        const int64_t b0 = units[static_cast<size_t>(u)].i0 / cs;
        const int64_t b1 = (units[static_cast<size_t>(u)].i1 - 1) / cs;
        for (int64_t b = b0; b <= b1; ++b) bunits[static_cast<size_t>(b)].push_back(u);
    }
    struct Ent { int64_t key, rank; double val; };
    std::vector<std::vector<Ent>> bkeys(static_cast<size_t>(n_b));
    WallKeys out;
    out.cell.resize(static_cast<size_t>(n_b));
    out.cell_sum.resize(static_cast<size_t>(n_b));
    parallel_chunks(n_b, nt, [&](int64_t b) {
        const int64_t x0 = b * cs, x1 = std::min(n[0], x0 + cs);
        std::vector<Ent> e;
        for (int64_t u : bunits[static_cast<size_t>(b)]) {
            const std::vector<Piece>& pc = pieces[static_cast<size_t>(u)];
            auto lo = std::lower_bound(pc.begin(), pc.end(), x0,
                                       [&](const Piece& a, int64_t x) { return a.cell / plane < x; });
            for (auto it = lo; it != pc.end() && it->cell / plane < x1; ++it)
                e.push_back({(it->cell * 3 + it->ax) * 2 + (it->side > 0 ? 1 : 0),
                             uoff[static_cast<size_t>(u)] + (it - pc.begin()), it->val});
        }
        // the pieces of a key in triangle order: a stable sort keeps the order of e
        std::stable_sort(e.begin(), e.end(), [](const Ent& a, const Ent& c) { return a.key < c.key; });
        std::vector<Ent>& keys = bkeys[static_cast<size_t>(b)];
        for (size_t q = 0; q < e.size();) {
            size_t r = q;
            double v = 0.0;
            for (; r < e.size() && e[r].key == e[q].key; ++r) v = v + e[r].val;
            keys.push_back({e[q].key, e[q].rank, v});
            q = r;
        }
        std::vector<Ent>().swap(e);
        // cell sums in global key order: the keys of a cell are adjacent here (key order)
        std::vector<int64_t>& cl = out.cell[static_cast<size_t>(b)];
        std::vector<double>& cv = out.cell_sum[static_cast<size_t>(b)];
        for (size_t q = 0; q < keys.size();) {
            const int64_t c = keys[q].key / 6;
            size_t r = q;
            while (r < keys.size() && keys[r].key / 6 == c) ++r;
            std::array<std::pair<int64_t, double>, 6> m;
            int mm = 0;
            for (size_t z = q; z < r; ++z) m[mm++] = {keys[z].rank, keys[z].val};
            std::sort(m.begin(), m.begin() + mm);
            double ca = 0.0;
            for (int z = 0; z < mm; ++z) ca = ca + m[z].second;
            cl.push_back(c);
            cv.push_back(ca);
            q = r;
        }
    });
    std::vector<std::vector<Piece>>().swap(pieces);
    // global order: every key at the position of its first piece
    std::vector<int64_t> boff(static_cast<size_t>(n_b) + 1, 0);
    for (int64_t b = 0; b < n_b; ++b)
        boff[static_cast<size_t>(b) + 1] = boff[static_cast<size_t>(b)]
                                           + static_cast<int64_t>(bkeys[static_cast<size_t>(b)].size());
    const int64_t K = boff[static_cast<size_t>(n_b)];
    std::unique_ptr<int64_t[]> at(new int64_t[static_cast<size_t>(std::max<int64_t>(n_pieces, 1))]);
    parallel_fill<int64_t>(at.get(), n_pieces, -1, nt);
    std::vector<int64_t> ckey(static_cast<size_t>(K));
    std::vector<double> cval(static_cast<size_t>(K));
    parallel_chunks(n_b, nt, [&](int64_t b) {
        const std::vector<Ent>& keys = bkeys[static_cast<size_t>(b)];
        const int64_t o = boff[static_cast<size_t>(b)];
        for (size_t q = 0; q < keys.size(); ++q) {
            at[keys[q].rank] = o + static_cast<int64_t>(q);
            ckey[static_cast<size_t>(o) + q] = keys[q].key;
            cval[static_cast<size_t>(o) + q] = keys[q].val;
        }
    });
    std::vector<std::vector<Ent>>().swap(bkeys);
    const int64_t pchunk = std::max<int64_t>(1 << 16, n_pieces / (8 * nt) + 1);
    const int64_t n_pc = (n_pieces + pchunk - 1) / pchunk;
    std::vector<int64_t> pcnt(static_cast<size_t>(n_pc) + 1, 0);
    parallel_chunks(n_pc, nt, [&](int64_t c) {
        int64_t m = 0;
        for (int64_t r = c * pchunk; r < std::min(n_pieces, (c + 1) * pchunk); ++r) m += at[r] >= 0;
        pcnt[static_cast<size_t>(c) + 1] = m;
    });
    for (int64_t c = 0; c < n_pc; ++c) pcnt[static_cast<size_t>(c) + 1] += pcnt[static_cast<size_t>(c)];
    out.n_keys = K;
    out.key.resize(static_cast<size_t>(K));
    out.val.resize(static_cast<size_t>(K));
    parallel_chunks(n_pc, nt, [&](int64_t c) {
        int64_t g = pcnt[static_cast<size_t>(c)];
        for (int64_t r = c * pchunk; r < std::min(n_pieces, (c + 1) * pchunk); ++r) {
            const int64_t q = at[r];
            if (q < 0) continue;
            out.key[static_cast<size_t>(g)] = ckey[static_cast<size_t>(q)];
            out.val[static_cast<size_t>(g)] = cval[static_cast<size_t>(q)];
            ++g;
        }
    });
    return out;
}

/** The deposits of conformal.wall_face_areas: every key's area on the air faces facing it
 *  (two axial walks, else the nearest air face), added to W in the global key order, and
 *  the area statistics (true, mapped, dropped, membrane, edge). air_index(pid) gives the
 *  air index of an air cell. */
template <class Index>
void wall_deposit(const WallKeys& wk, const int64_t* n, const uint8_t* air, Index air_index,
                  int32_t max_walk, double* W, double* stats, int nt) {
    const int64_t K = wk.n_keys;
    const int64_t plane = n[1] * n[2];
    // the targets of every key (W flat index, -1 = none) and the x plane of their cell
    std::vector<int64_t> tgt(static_cast<size_t>(2 * K));
    std::vector<int32_t> tpl(static_cast<size_t>(2 * K));
    std::vector<uint8_t> how(static_cast<size_t>(K));      // walks that found air, + 4: edge
    const int64_t kchunk = std::max<int64_t>(1 << 14, K / (8 * nt) + 1);
    const int64_t n_kc = (K + kchunk - 1) / kchunk;
    parallel_chunks(n_kc, nt, [&](int64_t c) {
        for (int64_t g = c * kchunk; g < std::min(K, (c + 1) * kchunk); ++g) {
            const int64_t key = wk.key[static_cast<size_t>(g)];
            const int side = (key % 2) ? 1 : -1;
            const int ax = static_cast<int>((key / 2) % 3);
            const int64_t cell = key / 6;
            const int64_t ci[3] = {cell / plane, (cell / n[2]) % n[1], cell % n[2]};
            int found = 0;
            tgt[static_cast<size_t>(2 * g)] = tgt[static_cast<size_t>(2 * g + 1)] = -1;
            for (int sgn : {side, -side}) {
                int64_t p[3] = {ci[0], ci[1], ci[2]};
                for (int step = 0; step < max_walk; ++step) {
                    p[ax] += sgn;
                    if (!(0 <= p[ax] && p[ax] < n[ax])) break;
                    const int64_t pid = (p[0] * n[1] + p[1]) * n[2] + p[2];
                    if (air[pid]) {
                        const int f_air = 2 * ax + (sgn < 0 ? 1 : 0);
                        tgt[static_cast<size_t>(2 * g + found)] = 6 * air_index(pid) + f_air;
                        tpl[static_cast<size_t>(2 * g + found)] = static_cast<int32_t>(p[0]);
                        ++found;
                        break;
                    }
                }
            }
            uint8_t h = static_cast<uint8_t>(found);
            if (found == 0) {
                int64_t hc;
                int hf;
                if (nearest_air_face(air, n, ci[0], ci[1], ci[2], ax, side, 4, &hc, &hf)) {
                    tgt[static_cast<size_t>(2 * g)] = 6 * air_index(hc) + hf;
                    tpl[static_cast<size_t>(2 * g)] = static_cast<int32_t>(hc / plane);
                    h = 4 + 1;
                }
            }
            how[static_cast<size_t>(g)] = h;
        }
    });
    double a_tot = 0.0, a_mapped = 0.0, a_dropped = 0.0, a_membrane = 0.0, a_edge = 0.0;
    for (int64_t g = 0; g < K; ++g) {
        const double A = wk.val[static_cast<size_t>(g)];
        const uint8_t h = how[static_cast<size_t>(g)];
        a_tot += A;
        if (h & 4) a_edge += A;
        const int found = h & 3;
        if (found == 0) {
            a_dropped += A;
        } else {
            a_mapped += A;
            if (found == 2) a_membrane += A;
        }
    }
    stats[0] = a_tot; stats[1] = a_mapped; stats[2] = a_dropped;
    stats[3] = a_membrane; stats[4] = a_edge;
    // W in the global key order per entry: the deposits sorted stably by bucket of x planes
    // of their air cell, then each bucket added in order by one thread
    const int64_t n_b = std::max<int64_t>(1, std::min<int64_t>(n[0], 8 * nt));
    const int64_t cs = (n[0] + n_b - 1) / n_b;
    std::vector<int64_t> cnt(static_cast<size_t>(n_kc * n_b), 0);
    parallel_chunks(n_kc, nt, [&](int64_t c) {
        int64_t* row = &cnt[static_cast<size_t>(c * n_b)];
        for (int64_t e = 2 * c * kchunk; e < 2 * std::min(K, (c + 1) * kchunk); ++e)
            if (tgt[static_cast<size_t>(e)] >= 0) ++row[tpl[static_cast<size_t>(e)] / cs];
    });
    std::vector<int64_t> bstart(static_cast<size_t>(n_b) + 1, 0);
    int64_t run = 0;
    for (int64_t b = 0; b < n_b; ++b) {
        bstart[static_cast<size_t>(b)] = run;
        for (int64_t c = 0; c < n_kc; ++c) {
            const int64_t v = cnt[static_cast<size_t>(c * n_b + b)];
            cnt[static_cast<size_t>(c * n_b + b)] = run;
            run += v;
        }
    }
    bstart[static_cast<size_t>(n_b)] = run;
    struct Dep { int64_t w; double a; };
    std::vector<Dep> dep(static_cast<size_t>(run));
    parallel_chunks(n_kc, nt, [&](int64_t c) {
        int64_t* row = &cnt[static_cast<size_t>(c * n_b)];
        for (int64_t e = 2 * c * kchunk; e < 2 * std::min(K, (c + 1) * kchunk); ++e) {
            const int64_t w = tgt[static_cast<size_t>(e)];
            if (w < 0) continue;
            dep[static_cast<size_t>(row[tpl[static_cast<size_t>(e)] / cs]++)] =
                {w, wk.val[static_cast<size_t>(e / 2)]};
        }
    });
    parallel_chunks(n_b, nt, [&](int64_t b) {
        for (int64_t q = bstart[static_cast<size_t>(b)]; q < bstart[static_cast<size_t>(b) + 1]; ++q)
            W[dep[static_cast<size_t>(q)].w] += dep[static_cast<size_t>(q)].a;
    });
}

/** Air index of every cell, int32 (-1 elsewhere), and n_air: plane counts, then a fill. */
std::unique_ptr<int32_t[]> air_index32(const uint8_t* air, const int64_t* n, int nt, int64_t* n_air) {
    const int64_t plane = n[1] * n[2];
    std::vector<int64_t> base(static_cast<size_t>(n[0]) + 1, 0);
    parallel_chunks(n[0], nt, [&](int64_t i) {
        int64_t c = 0;
        for (int64_t q = i * plane; q < (i + 1) * plane; ++q) c += air[q] ? 1 : 0;
        base[static_cast<size_t>(i) + 1] = c;
    });
    for (int64_t i = 0; i < n[0]; ++i) base[static_cast<size_t>(i) + 1] += base[static_cast<size_t>(i)];
    *n_air = base[static_cast<size_t>(n[0])];
    std::unique_ptr<int32_t[]> idx(new int32_t[static_cast<size_t>(n[0] * plane)]);
    int32_t* ix = idx.get();
    parallel_chunks(n[0], nt, [&](int64_t i) {
        int32_t a = static_cast<int32_t>(base[static_cast<size_t>(i)]);
        for (int64_t q = i * plane; q < (i + 1) * plane; ++q) ix[q] = air[q] ? a++ : -1;
    });
    return idx;
}

}  // namespace

extern "C" {

/** conformal.wall_face_areas: exact triangle pieces per solid cell (face_projections) deposited
 *  on the air faces facing them. W (n_air x 6) and cell_area (cells) must be zeroed; stats =
 *  (area_true, mapped, dropped, membrane, edge). Returns the number of (cell, axis, side) pieces. */
AUR_API int64_t aur_grid_wall_faces(const double* tv_in, int32_t n_tri, const double* origin_center,
                                    double dx, const int32_t* n32, const uint8_t* air,
                                    const int64_t* idx, int32_t max_walk, double* W,
                                    double* cell_area, double* stats, int32_t n_threads) {
    const int64_t n[3] = {n32[0], n32[1], n32[2]};
    const int nt = resolve_threads(n_threads);
    WallKeys wk = wall_keys(tv_in, n_tri, origin_center, dx, n, air, nt);
    wall_deposit(wk, n, air, [idx](int64_t pid) { return idx[pid]; }, max_walk, W, stats, nt);
    parallel_chunks(static_cast<int64_t>(wk.cell.size()), nt, [&](int64_t b) {
        const auto& cl = wk.cell[static_cast<size_t>(b)];
        const auto& cv = wk.cell_sum[static_cast<size_t>(b)];
        for (size_t q = 0; q < cl.size(); ++q) cell_area[cl[q]] = cv[q];
    });
    return wk.n_keys;
}

/** conformal_corrections' wall part in one call, without the cell-area and index grids:
 *  the face weights of aur_grid_wall_faces turned in place into face_w (n_air x 6, any
 *  content on entry): -1 where no area, else clip(W / dx2, w_floor, w_cap); and the
 *  conservative slab added to the fine air fraction of every cell with pieces,
 *  frac + (cell_area rad_f) / dx3. counts = (faces with an area, faces above w_cap); stats
 *  as aur_grid_wall_faces. Returns the number of (cell, axis, side) pieces. */
AUR_API int64_t aur_grid_wall_faces_fw(const double* tv_in, int32_t n_tri,
                                       const double* origin_center, double dx, const int32_t* n32,
                                       const uint8_t* air, int32_t max_walk, double rad_f,
                                       double dx3, double dx2, double w_floor, double w_cap,
                                       double* frac, double* face_w, double* stats,
                                       int64_t* counts, int32_t n_threads) {
    const int64_t n[3] = {n32[0], n32[1], n32[2]};
    const int nt = resolve_threads(n_threads);
    int64_t n_air = 0;
    std::unique_ptr<int32_t[]> idx = air_index32(air, n, nt, &n_air);
    parallel_fill<double>(face_w, 6 * n_air, 0.0, nt);
    WallKeys wk = wall_keys(tv_in, n_tri, origin_center, dx, n, air, nt);
    const int32_t* ix = idx.get();
    wall_deposit(wk, n, air, [ix](int64_t pid) { return static_cast<int64_t>(ix[pid]); },
                 max_walk, face_w, stats, nt);
    idx.reset();
    parallel_chunks(static_cast<int64_t>(wk.cell.size()), nt, [&](int64_t b) {
        const auto& cl = wk.cell[static_cast<size_t>(b)];
        const auto& cv = wk.cell_sum[static_cast<size_t>(b)];
        for (size_t q = 0; q < cl.size(); ++q) frac[cl[q]] = frac[cl[q]] + (cv[q] * rad_f) / dx3;
    });
    const int64_t m = 6 * n_air;
    const int64_t chunk = std::max<int64_t>(1 << 16, m / (8 * nt) + 1);
    const int64_t n_c = (m + chunk - 1) / chunk;
    std::vector<int64_t> c_have(static_cast<size_t>(n_c), 0), c_cap(static_cast<size_t>(n_c), 0);
    parallel_chunks(n_c, nt, [&](int64_t c) {
        int64_t h = 0, k = 0;
        for (int64_t e = c * chunk; e < std::min(m, (c + 1) * chunk); ++e) {
            const double w = face_w[e];
            if (w > 0.0) {
                const double q = w / dx2;
                ++h;
                k += q > w_cap ? 1 : 0;
                const double r = q < w_floor ? w_floor : q;
                face_w[e] = r > w_cap ? w_cap : r;
            } else {
                face_w[e] = -1.0;
            }
        }
        c_have[static_cast<size_t>(c)] = h;
        c_cap[static_cast<size_t>(c)] = k;
    });
    counts[0] = counts[1] = 0;
    for (int64_t c = 0; c < n_c; ++c) {
        counts[0] += c_have[static_cast<size_t>(c)];
        counts[1] += c_cap[static_cast<size_t>(c)];
    }
    return wk.n_keys;
}

}  // extern "C"

extern "C" {

/** conformal_corrections, default path: volume donation of the solid cells to their air
 *  6-neighbours (deep donors relayed by the direct ones), then smooth_sweeps conservative
 *  diffusion sweeps. frac includes the slab; phi (n_air) = 1 + excess, before the cap;
 *  orphan = deep donors with no direct neighbour (their volume is lost). Shifts in the order
 *  of the Python reference: neighbours i-1, i+1, j-1, j+1, k-1, k+1. Returns 1 if donors. */
AUR_API int32_t aur_grid_donate(const int32_t* n32, const uint8_t* air, const double* frac,
                                int32_t smooth_sweeps, double t_diff, double* phi,
                                uint8_t* orphan, int32_t n_threads) {
    const int64_t n[3] = {n32[0], n32[1], n32[2]};
    const int64_t N = n[0] * n[1] * n[2];
    const int64_t sx = n[1] * n[2], sy = n[2];
    const int nt = resolve_threads(n_threads);
    auto nbs = [&](int64_t id, int64_t* nb) {
        const int64_t i = id / sx, r = id - i * sx, j = r / sy, k = r - j * sy;
        nb[0] = i > 0 ? id - sx : -1; nb[1] = i + 1 < n[0] ? id + sx : -1;
        nb[2] = j > 0 ? id - sy : -1; nb[3] = j + 1 < n[1] ? id + sy : -1;
        nb[4] = k > 0 ? id - 1 : -1;  nb[5] = k + 1 < n[2] ? id + 1 : -1;
    };
    auto slabs = [&](auto fn) {
        parallel_chunks(n[0], nt, [&](int64_t i) {
            for (int64_t id = i * sx; id < (i + 1) * sx; ++id) fn(id);
        });
    };
    // every array below is written in full by the pass that fills it, on all threads
    std::unique_ptr<int8_t[]> cnt(new int8_t[static_cast<size_t>(N)]);
    std::unique_ptr<uint8_t[]> flag(new uint8_t[static_cast<size_t>(N)]);   // 1 = direct, 2 = deep
    std::atomic<int> any_donor(0), any_deep(0);
    slabs([&](int64_t id) {
        int64_t nb[6];
        nbs(id, nb);
        int c = 0;
        for (int64_t q : nb) c += (q >= 0 && air[q]) ? 1 : 0;
        cnt[id] = static_cast<int8_t>(c);
        uint8_t f = 0;
        if (!air[id] && frac[id] > 1e-9) {
            f = c > 0 ? 1 : 2;
            any_donor.store(1, std::memory_order_relaxed);
            if (f == 2) any_deep.store(1, std::memory_order_relaxed);
        }
        flag[id] = f;
        orphan[id] = 0;
    });
    std::unique_ptr<double[]> ex;
    if (any_donor.load()) {
        std::unique_ptr<double[]> give, share(new double[static_cast<size_t>(N)]);
        const bool deep = any_deep.load() != 0;
        if (deep) {
            give.reset(new double[static_cast<size_t>(N)]);
            slabs([&](int64_t id) {
                double g = 0.0;
                if (flag[id] == 2) {
                    int64_t nb[6];
                    nbs(id, nb);
                    int c = 0;
                    for (int64_t q : nb) c += (q >= 0 && flag[q] == 1) ? 1 : 0;
                    if (c > 0) g = frac[id] / static_cast<double>(c);
                    else orphan[id] = 1;
                }
                give[id] = g;
            });
        }
        slabs([&](int64_t id) {
            if (flag[id] != 1) { share[id] = 0.0; return; }
            int64_t nb[6];
            nbs(id, nb);
            double pool = frac[id];
            if (deep)
                for (int64_t q : nb) pool = pool + (q >= 0 ? give[q] : 0.0);
            share[id] = pool / static_cast<double>(std::max<int>(cnt[id], 1));
        });
        give.reset();
        ex.reset(new double[static_cast<size_t>(N)]);
        slabs([&](int64_t id) {
            if (!air[id]) { ex[id] = 0.0; return; }
            int64_t nb[6];
            nbs(id, nb);
            double e = 0.0;
            for (int64_t q : nb) e = e + (q >= 0 ? share[q] : 0.0);
            ex[id] = e;
        });
        share.reset();
        if (smooth_sweeps > 0) {
            std::unique_ptr<double[]> ex2(new double[static_cast<size_t>(N)]);
            for (int32_t it = 0; it < smooth_sweeps; ++it) {
                slabs([&](int64_t id) {
                    double delta = 0.0;
                    if (air[id]) {
                        int64_t nb[6];
                        nbs(id, nb);
                        for (int64_t q : nb)
                            delta = delta + ((q >= 0 && air[q]) ? (ex[q] - ex[id]) : 0.0);
                    }
                    ex2[id] = ex[id] + t_diff * delta;
                });
                std::swap(ex, ex2);
            }
        }
    }
    // phi in air order: plane counts, then every plane on its own thread
    std::vector<int64_t> base(static_cast<size_t>(n[0]) + 1, 0);
    parallel_chunks(n[0], nt, [&](int64_t i) {
        int64_t c = 0;
        for (int64_t id = i * sx; id < (i + 1) * sx; ++id) c += air[id] ? 1 : 0;
        base[static_cast<size_t>(i) + 1] = c;
    });
    for (int64_t i = 0; i < n[0]; ++i) base[static_cast<size_t>(i) + 1] += base[static_cast<size_t>(i)];
    const double* e = ex.get();
    parallel_chunks(n[0], nt, [&](int64_t i) {
        int64_t a = base[static_cast<size_t>(i)];
        for (int64_t id = i * sx; id < (i + 1) * sx; ++id)
            if (air[id]) phi[a++] = 1.0 + (e ? e[id] : 0.0);
    });
    return any_donor.load() ? 1 : 0;
}

/** conformal_corrections without diffusion (smooth_sweeps = 0, the anisotropic correction),
 *  sparse and on the fly: no grid-sized array besides the inputs. phi (n_air) = 1 + excess,
 *  capped at phi_cap, with *n_over the cells above the cap; the receiving cells (air cells
 *  next to a direct donor, air indices ascending) with their excess split by the axis it was
 *  donated along, ex_vals (3 x m, as conformal._excess_by_axis) and their phi before the
 *  cap; and the orphan donors (flat indices ascending). sizes = (m, number of orphans).
 *  With phi = NULL only sizes is filled. */
AUR_API int32_t aur_grid_donate_axis(const int32_t* n32, const uint8_t* air, const double* frac,
                                     double phi_cap, double* phi, int64_t* n_over,
                                     int64_t* ex_cells, double* ex_vals, double* ex_phi,
                                     int64_t* orph, int64_t* sizes, int32_t n_threads) {
    const int64_t n[3] = {n32[0], n32[1], n32[2]};
    const int64_t sx = n[1] * n[2], sy = n[2];
    const int nt = resolve_threads(n_threads);
    // the 6 neighbours of (i, j, k) in the reference order i-1, i+1, j-1, j+1, k-1, k+1
    auto nbs = [&](int64_t i, int64_t j, int64_t k, int64_t id, int64_t* nb) {
        nb[0] = i > 0 ? id - sx : -1; nb[1] = i + 1 < n[0] ? id + sx : -1;
        nb[2] = j > 0 ? id - sy : -1; nb[3] = j + 1 < n[1] ? id + sy : -1;
        nb[4] = k > 0 ? id - 1 : -1;  nb[5] = k + 1 < n[2] ? id + 1 : -1;
    };
    auto coords = [&](int64_t id, int64_t* c) {
        c[0] = id / sx;
        const int64_t r = id - c[0] * sx;
        c[1] = r / sy;
        c[2] = r - c[1] * sy;
    };
    auto donor = [&](int64_t q) { return !air[q] && frac[q] > 1e-9; };
    auto cnt_air = [&](int64_t q) {
        int64_t c[3], nb[6];
        coords(q, c);
        nbs(c[0], c[1], c[2], q, nb);
        int m = 0;
        for (int64_t p : nb) m += (p >= 0 && air[p]) ? 1 : 0;
        return m;
    };
    auto direct = [&](int64_t q) { return donor(q) && cnt_air(q) > 0; };
    auto cnt_dir = [&](int64_t q) {
        int64_t c[3], nb[6];
        coords(q, c);
        nbs(c[0], c[1], c[2], q, nb);
        int m = 0;
        for (int64_t p : nb) m += (p >= 0 && direct(p)) ? 1 : 0;
        return m;
    };
    // relay gift of a deep donor to each of its direct neighbours, 0 elsewhere
    auto give = [&](int64_t q) {
        if (q < 0 || !donor(q) || cnt_air(q) > 0) return 0.0;
        const int c = cnt_dir(q);
        return c > 0 ? frac[q] / static_cast<double>(c) : 0.0;
    };
    // per plane: air cells, receiving cells, orphans
    const int64_t P = n[0];
    std::vector<int64_t> c_air(static_cast<size_t>(P) + 1, 0), c_rec(static_cast<size_t>(P) + 1, 0),
        c_orph(static_cast<size_t>(P) + 1, 0);
    parallel_chunks(P, nt, [&](int64_t i) {
        int64_t na = 0, nr = 0, no = 0;
        for (int64_t j = 0; j < n[1]; ++j)
            for (int64_t k = 0; k < n[2]; ++k) {
                const int64_t id = i * sx + j * sy + k;
                int64_t nb[6];
                nbs(i, j, k, id, nb);
                if (air[id]) {
                    ++na;
                    for (int64_t q : nb)
                        if (q >= 0 && donor(q)) { ++nr; break; }
                } else if (donor(id) && cnt_air(id) == 0 && cnt_dir(id) == 0) {
                    ++no;
                }
            }
        c_air[static_cast<size_t>(i) + 1] = na;
        c_rec[static_cast<size_t>(i) + 1] = nr;
        c_orph[static_cast<size_t>(i) + 1] = no;
    });
    for (int64_t i = 0; i < P; ++i) {
        c_air[static_cast<size_t>(i) + 1] += c_air[static_cast<size_t>(i)];
        c_rec[static_cast<size_t>(i) + 1] += c_rec[static_cast<size_t>(i)];
        c_orph[static_cast<size_t>(i) + 1] += c_orph[static_cast<size_t>(i)];
    }
    const int64_t m = c_rec[static_cast<size_t>(P)];
    sizes[0] = m;
    sizes[1] = c_orph[static_cast<size_t>(P)];
    if (!phi) return 0;
    std::vector<int64_t> over(static_cast<size_t>(P), 0);
    parallel_chunks(P, nt, [&](int64_t i) {
        int64_t a = c_air[static_cast<size_t>(i)], r = c_rec[static_cast<size_t>(i)];
        int64_t o = c_orph[static_cast<size_t>(i)], no = 0;
        for (int64_t j = 0; j < n[1]; ++j)
            for (int64_t k = 0; k < n[2]; ++k) {
                const int64_t id = i * sx + j * sy + k;
                int64_t nb[6];
                nbs(i, j, k, id, nb);
                if (!air[id]) {
                    if (donor(id) && cnt_air(id) == 0 && cnt_dir(id) == 0) orph[o++] = id;
                    continue;
                }
                // phi: the shares of the direct donors around, in the reference order
                double e = 0.0;
                bool rec = false;
                double v[3] = {0.0, 0.0, 0.0};
                for (int s = 0; s < 6; ++s) {
                    const int64_t d = nb[s];
                    if (d < 0 || !donor(d)) continue;
                    rec = true;
                    const int cd = cnt_air(d);           // >= 1: this cell is air
                    int64_t dc[3], dn[6];
                    coords(d, dc);
                    nbs(dc[0], dc[1], dc[2], d, dn);
                    double gv[6];
                    for (int q = 0; q < 6; ++q) gv[q] = give(dn[q]);
                    double pool = frac[d];
                    for (int q = 0; q < 6; ++q) pool = pool + gv[q];
                    e = e + pool / static_cast<double>(cd);
                    // the same donor by axis: its own part on the axis it gives along, and
                    // the gifts it relays from either side of each axis
                    const double own = frac[d] / static_cast<double>(cd);
                    double rl[3];
                    for (int a2 = 0; a2 < 3; ++a2) {
                        double g = 0.0;
                        g = g + gv[2 * a2];
                        g = g + gv[2 * a2 + 1];
                        rl[a2] = g / static_cast<double>(cd);
                    }
                    v[s / 2] = v[s / 2] + own;
                    v[0] = v[0] + rl[0];
                    v[1] = v[1] + rl[1];
                    v[2] = v[2] + rl[2];
                }
                const double p = 1.0 + e;
                phi[a] = p > phi_cap ? phi_cap : p;
                no += p > phi_cap ? 1 : 0;
                if (rec) {
                    ex_cells[r] = a;
                    ex_vals[r] = v[0];
                    ex_vals[m + r] = v[1];
                    ex_vals[2 * m + r] = v[2];
                    ex_phi[r] = p;
                    ++r;
                }
                ++a;
            }
        over[static_cast<size_t>(i)] = no;
    });
    int64_t tot = 0;
    for (int64_t i = 0; i < P; ++i) tot += over[static_cast<size_t>(i)];
    *n_over = tot;
    return 1;
}

}  // extern "C"

extern "C" {

/** FdtdGrid index and neighbours: idx (grid cells, -1 = not air), cells (n_air x 3, C order),
 *  nb (n_air x 6, faces -x +x -y +y -z +z, ghost = n_air), K = number of air neighbours; if
 *  nb2 is given, the second neighbours along each direction and full = 1 where all 12 are
 *  air. Returns n_air. */
AUR_API int64_t aur_grid_structure(const uint8_t* air, const int32_t* n32, int32_t* idx,
                                   int32_t* cells, int32_t* nb, double* K, int32_t* nb2,
                                   uint8_t* full, int32_t n_threads) {
    const int64_t n[3] = {n32[0], n32[1], n32[2]};
    const int64_t plane = n[1] * n[2];
    const int nt = resolve_threads(n_threads);
    std::vector<int64_t> base(static_cast<size_t>(n[0] + 1), 0);
    parallel_chunks(n[0], nt, [&](int64_t i) {
        int64_t c = 0;
        for (int64_t q = i * plane; q < (i + 1) * plane; ++q) c += air[q] ? 1 : 0;
        base[static_cast<size_t>(i + 1)] = c;
    });
    for (int64_t i = 0; i < n[0]; ++i) base[i + 1] += base[i];
    const int64_t n_air = base[n[0]];
    const int32_t ghost = static_cast<int32_t>(n_air);
    parallel_chunks(n[0], nt, [&](int64_t i) {
        int64_t a = base[i];
        for (int64_t j = 0; j < n[1]; ++j)
            for (int64_t k = 0; k < n[2]; ++k) {
                const int64_t q = i * plane + j * n[2] + k;
                if (air[q]) {
                    idx[q] = static_cast<int32_t>(a);
                    cells[3 * a] = static_cast<int32_t>(i);
                    cells[3 * a + 1] = static_cast<int32_t>(j);
                    cells[3 * a + 2] = static_cast<int32_t>(k);
                    ++a;
                } else {
                    idx[q] = -1;
                }
            }
    });
    parallel_chunks(n[0], nt, [&](int64_t i) {
        for (int64_t a = base[i]; a < base[i + 1]; ++a) {
            const int64_t c[3] = {cells[3 * a], cells[3 * a + 1], cells[3 * a + 2]};
            int cnt = 0;
            for (int f = 0; f < 6; ++f) {
                const int ax = f / 2;
                const int64_t s = (f % 2) ? 1 : -1;
                int64_t p[3] = {c[0], c[1], c[2]};
                p[ax] += s;
                int32_t v = ghost;
                if (p[ax] >= 0 && p[ax] < n[ax]) {
                    const int32_t w = idx[p[0] * plane + p[1] * n[2] + p[2]];
                    if (w >= 0) { v = w; ++cnt; }
                }
                nb[6 * a + f] = v;
            }
            K[a] = static_cast<double>(cnt);
        }
    });
    if (nb2) {
        parallel_chunks(n[0], nt, [&](int64_t i) {
            for (int64_t a = base[i]; a < base[i + 1]; ++a) {
                bool all = true;
                for (int f = 0; f < 6; ++f) {
                    const int32_t v = nb[6 * a + f];
                    const int32_t w = (v == ghost) ? ghost : nb[6 * static_cast<int64_t>(v) + f];
                    nb2[6 * a + f] = w;
                    all = all && v != ghost && w != ghost;
                }
                if (full) full[a] = all ? 1 : 0;
            }
        });
    }
    return n_air;
}

/** CPML cells of one axis: air cells less than npml - 1 cells from either face of that axis
 *  (u > 0), with their 6 neighbours all air, ascending; locm = position in that list of the
 *  minus neighbour along the axis, or -1. sel and locm hold n_air entries; returns the count. */
AUR_API int64_t aur_grid_pml_axis(const int32_t* cells, const int32_t* nb, int64_t n_air,
                                  const int32_t* n32, int32_t npml, int32_t axis, int64_t* sel,
                                  int32_t* locm, int32_t n_threads) {
    const int64_t shp = n32[axis];
    const int nt = resolve_threads(n_threads);
    const int64_t chunk = std::max<int64_t>(1 << 16, n_air / (8 * nt) + 1);
    const int64_t n_chunks = (n_air + chunk - 1) / chunk;
    auto picked = [&](int64_t a) {
        const int64_t ia = cells[3 * a + axis];
        if (!(ia < npml - 1 || ia > shp - npml)) return false;
        for (int f = 0; f < 6; ++f)
            if (nb[6 * a + f] >= n_air) return false;
        return true;
    };
    std::vector<int64_t> cnt(static_cast<size_t>(n_chunks + 1), 0);
    parallel_chunks(n_chunks, nt, [&](int64_t c) {
        int64_t m = 0;
        for (int64_t a = c * chunk; a < std::min(n_air, (c + 1) * chunk); ++a) m += picked(a);
        cnt[static_cast<size_t>(c + 1)] = m;
    });
    for (int64_t c = 0; c < n_chunks; ++c) cnt[c + 1] += cnt[c];
    parallel_chunks(n_chunks, nt, [&](int64_t c) {
        int64_t m = cnt[c];
        for (int64_t a = c * chunk; a < std::min(n_air, (c + 1) * chunk); ++a)
            if (picked(a)) sel[m++] = a;
    });
    const int64_t n_sel = cnt[n_chunks];
    parallel_chunks((n_sel + chunk - 1) / chunk, nt, [&](int64_t c) {
        for (int64_t k = c * chunk; k < std::min(n_sel, (c + 1) * chunk); ++k) {
            const int64_t nm = nb[6 * sel[k] + 2 * axis];
            const int64_t* hit = std::lower_bound(sel, sel + n_sel, nm);
            locm[k] = (hit != sel + n_sel && *hit == nm) ? static_cast<int32_t>(hit - sel) : -1;
        }
    });
    return n_sel;
}

/** FdtdGrid's wall faces (neighbour = ghost n_air) in one threaded pass, the faces of a cell in
 *  the order -x +x -y +y -z +z. A face's material m is that of the solid cell behind it (-1 at
 *  the grid border); g = gm[clip(m)] (0 if m < 0, gamma_border at the border); its weight w is
 *  max(nrmq / 255, 0.05) of that cell when nrmq is given (1 if m < 0, or at the border),
 *  replaced by face_area_w where that is >= 0. Fills gam = sum of g w and touch (a face meets
 *  a solid inside the grid) for every air cell, and returns the number of filter faces (m >= 0
 *  and a nonzero branch in fA). With f_cell, fills those instead, direction by direction and
 *  cells ascending: the cell, fA[m] w and fL[m] (2 each); gam and touch are then not used. */
AUR_API int64_t aur_grid_wall_coeffs(const int32_t* cells, const int32_t* nb, int64_t n_air,
                                     const int32_t* n32, const int32_t* mat, const uint8_t* nrmq,
                                     const double* face_area_w, const double* gm, int32_t n_mat,
                                     const double* fA, const double* fL, double gamma_border,
                                     double* gam, uint8_t* touch, int32_t* f_cell, double* f_A,
                                     double* f_l, int32_t n_threads) {
    const int64_t n[3] = {n32[0], n32[1], n32[2]};
    const int nt = resolve_threads(n_threads);
    std::vector<uint8_t> dyn(static_cast<size_t>(n_mat), 0);
    for (int32_t q = 0; q < n_mat; ++q)
        dyn[q] = (fA && (std::fabs(fA[2 * q]) + std::fabs(fA[2 * q + 1])) > 0.0) ? 1 : 0;
    // one face: its material (-1 at the border), and whether the solid is inside the grid
    auto face = [&](int64_t a, int f, int32_t* m_out, double* w_out) {
        const int ax = f / 2;
        int64_t c[3] = {cells[3 * a], cells[3 * a + 1], cells[3 * a + 2]};
        c[ax] += (f % 2) ? 1 : -1;
        const bool inb = c[ax] >= 0 && c[ax] < n[ax];
        int32_t m = -1;
        double w = 1.0;
        if (inb) {
            const int64_t flat = (c[0] * n[1] + c[1]) * n[2] + c[2];
            m = mat[flat];
            if (nrmq && m >= 0) {
                const double r = static_cast<double>(nrmq[3 * flat + ax]) / 255.0;
                w = r < 0.05 ? 0.05 : r;
            }
            if (face_area_w) {
                const double fa = face_area_w[6 * a + f];
                if (fa >= 0.0) w = fa;
            }
        }
        *m_out = m;
        *w_out = w;
        return inb;
    };
    auto clip = [&](int32_t m) { return m < 0 ? 0 : (m > n_mat - 1 ? n_mat - 1 : m); };
    const int64_t chunk = std::max<int64_t>(1 << 15, n_air / (8 * nt) + 1);
    const int64_t n_c = (n_air + chunk - 1) / chunk;
    std::vector<int64_t> cnt(static_cast<size_t>(n_c * 6), 0);
    parallel_chunks(n_c, nt, [&](int64_t c) {
        for (int64_t a = c * chunk; a < std::min(n_air, (c + 1) * chunk); ++a) {
            double acc = 0.0;
            bool t = false;
            for (int f = 0; f < 6; ++f) {
                if (nb[6 * a + f] < n_air) continue;
                int32_t m;
                double w;
                const bool inb = face(a, f, &m, &w);
                const double g = inb ? (m >= 0 ? gm[clip(m)] : 0.0) : gamma_border;
                if (!f_cell) acc = acc + g * w;
                t = t || inb;
                if (m >= 0 && dyn[clip(m)]) ++cnt[static_cast<size_t>(c * 6 + f)];
            }
            if (!f_cell) {
                gam[a] = acc;
                touch[a] = t ? 1 : 0;
            }
        }
    });
    int64_t total = 0;
    for (int f = 0; f < 6; ++f)
        for (int64_t c = 0; c < n_c; ++c) {
            const int64_t v = cnt[static_cast<size_t>(c * 6 + f)];
            cnt[static_cast<size_t>(c * 6 + f)] = total;
            total += v;
        }
    if (!f_cell) return total;
    parallel_chunks(n_c, nt, [&](int64_t c) {
        int64_t pos[6];
        for (int f = 0; f < 6; ++f) pos[f] = cnt[static_cast<size_t>(c * 6 + f)];
        for (int64_t a = c * chunk; a < std::min(n_air, (c + 1) * chunk); ++a)
            for (int f = 0; f < 6; ++f) {
                if (nb[6 * a + f] < n_air) continue;
                int32_t m;
                double w;
                face(a, f, &m, &w);
                if (m < 0 || !dyn[clip(m)]) continue;
                const int32_t q = clip(m);
                const int64_t p = pos[f]++;
                f_cell[p] = static_cast<int32_t>(a);
                f_A[2 * p] = fA[2 * q] * w;
                f_A[2 * p + 1] = fA[2 * q + 1] * w;
                f_l[2 * p] = fL[2 * q];
                f_l[2 * p + 1] = fL[2 * q + 1];
            }
    });
    return total;
}

/** FdtdGrid's tangential apertures from a sparse excess (ecell: air indices, strictly
 *  ascending; ex: 3 x n_e, the excess by axis). perp_b = the sum of the two other axes. For an
 *  air cell a and face f of axis b towards the air cell j: w = 0.5 (perp_b(a) + perp_b(j)) if a
 *  has an excess (perp_b(j) = 0 without), else 0.5 (0 + perp_b(j)) if j has one; a link where
 *  w > 1e-9, k = lam2 w / ((phi + Gamma) + s_half) of a. Links sorted by cell, then face; rows
 *  are the cells with links and ptr their starts (n_rows + 1 entries). Returns the number of
 *  links and sets *n_rows; l_cell = NULL counts only. has_link (n_air) is filled with it. */
AUR_API int64_t aur_grid_links(const int32_t* nb, int64_t n_air, const int64_t* ecell,
                               const double* ex, int64_t n_e, const double* ph,
                               const double* Gamma, const double* s_half, double lam2,
                               int32_t* l_cell, int32_t* l_nb, double* l_k, int32_t* l_rows,
                               int64_t* l_ptr, uint8_t* has_link, int64_t* n_rows,
                               int32_t n_threads) {
    const int nt = resolve_threads(n_threads);
    std::unique_ptr<int32_t[]> rank(new int32_t[static_cast<size_t>(n_air)]);
    parallel_fill<int32_t>(rank.get(), n_air, -1, nt);
    for (int64_t q = 0; q < n_e; ++q) rank[ecell[q]] = static_cast<int32_t>(q);
    auto perp = [&](int64_t q, int b) {
        const double* x0 = ex;
        const double* x1 = ex + n_e;
        const double* x2 = ex + 2 * n_e;
        return b == 0 ? x1[q] + x2[q] : (b == 1 ? x0[q] + x2[q] : x0[q] + x1[q]);
    };
    // w of the face f of a (0 = no link)
    auto weight = [&](int64_t a, int f, int64_t* j_out) {
        const int64_t j = nb[6 * a + f];
        *j_out = j;
        if (j >= n_air) return 0.0;
        const int b = f / 2;
        const int64_t ra = rank[a], rj = rank[j];
        double w;
        if (ra >= 0) w = 0.5 * (perp(ra, b) + (rj >= 0 ? perp(rj, b) : 0.0));
        else if (rj >= 0) w = 0.5 * (0.0 + perp(rj, b));
        else return 0.0;
        return w > 1e-9 ? w : 0.0;
    };
    const int64_t chunk = std::max<int64_t>(1 << 15, n_air / (8 * nt) + 1);
    const int64_t n_c = (n_air + chunk - 1) / chunk;
    std::vector<int64_t> cl(static_cast<size_t>(n_c) + 1, 0), cr(static_cast<size_t>(n_c) + 1, 0);
    parallel_chunks(n_c, nt, [&](int64_t c) {
        int64_t nl = 0, nr = 0;
        for (int64_t a = c * chunk; a < std::min(n_air, (c + 1) * chunk); ++a) {
            int m = 0;
            for (int f = 0; f < 6; ++f) {
                int64_t j;
                m += weight(a, f, &j) > 0.0 ? 1 : 0;
            }
            nl += m;
            nr += m > 0 ? 1 : 0;
            if (l_cell) has_link[a] = m > 0 ? 1 : 0;
        }
        cl[static_cast<size_t>(c) + 1] = nl;
        cr[static_cast<size_t>(c) + 1] = nr;
    });
    for (int64_t c = 0; c < n_c; ++c) {
        cl[static_cast<size_t>(c) + 1] += cl[static_cast<size_t>(c)];
        cr[static_cast<size_t>(c) + 1] += cr[static_cast<size_t>(c)];
    }
    *n_rows = cr[static_cast<size_t>(n_c)];
    const int64_t total = cl[static_cast<size_t>(n_c)];
    if (!l_cell) return total;
    parallel_chunks(n_c, nt, [&](int64_t c) {
        int64_t p = cl[static_cast<size_t>(c)], r = cr[static_cast<size_t>(c)];
        for (int64_t a = c * chunk; a < std::min(n_air, (c + 1) * chunk); ++a) {
            const int64_t p0 = p;
            for (int f = 0; f < 6; ++f) {
                int64_t j;
                const double w = weight(a, f, &j);
                if (!(w > 0.0)) continue;
                const double den = (ph[a] + Gamma[a]) + s_half[a];
                l_cell[p] = static_cast<int32_t>(a);
                l_nb[p] = static_cast<int32_t>(j);
                l_k[p] = (lam2 * w) / den;
                ++p;
            }
            if (p > p0) {
                l_rows[r] = static_cast<int32_t>(a);
                l_ptr[r] = p0;
                ++r;
            }
        }
    });
    l_ptr[*n_rows] = total;
    return total;
}

/** aur_grid_pml_axis with the rest of the integer and exact part of FdtdGrid's CPML table:
 *  the coordinates are cells + offset (a slab's sub grid in its whole box), and for every
 *  selected cell its minus and plus neighbours (nbm, nbp), the position of each in the list
 *  (locm, locp, -1 if absent) and the profile position
 *  us = clip(max((npml - 1 - ia) / eff, (ia - (shape - npml)) / eff), 0, 1).
 *  Every output holds n_air entries; returns the count. */
AUR_API int64_t aur_grid_pml_axis2(const int32_t* cells, const int32_t* nb, int64_t n_air,
                                   const int32_t* n32, int32_t npml, int32_t axis,
                                   int32_t offset, int32_t eff, int64_t* sel, int32_t* locm,
                                   int32_t* locp, int32_t* nbm, int32_t* nbp, double* us,
                                   int32_t n_threads) {
    const int64_t shp = n32[axis];
    const int nt = resolve_threads(n_threads);
    const int64_t chunk = std::max<int64_t>(1 << 16, n_air / (8 * nt) + 1);
    const int64_t n_chunks = (n_air + chunk - 1) / chunk;
    auto picked = [&](int64_t a) {
        const int64_t ia = static_cast<int64_t>(cells[3 * a + axis]) + offset;
        if (!(ia < npml - 1 || ia > shp - npml)) return false;
        for (int f = 0; f < 6; ++f)
            if (nb[6 * a + f] >= n_air) return false;
        return true;
    };
    std::vector<int64_t> cnt(static_cast<size_t>(n_chunks + 1), 0);
    parallel_chunks(n_chunks, nt, [&](int64_t c) {
        int64_t m = 0;
        for (int64_t a = c * chunk; a < std::min(n_air, (c + 1) * chunk); ++a) m += picked(a);
        cnt[static_cast<size_t>(c + 1)] = m;
    });
    for (int64_t c = 0; c < n_chunks; ++c) cnt[c + 1] += cnt[c];
    parallel_chunks(n_chunks, nt, [&](int64_t c) {
        int64_t m = cnt[c];
        for (int64_t a = c * chunk; a < std::min(n_air, (c + 1) * chunk); ++a)
            if (picked(a)) sel[m++] = a;
    });
    const int64_t n_sel = cnt[n_chunks];
    const double e = static_cast<double>(eff);
    parallel_chunks((n_sel + chunk - 1) / chunk, nt, [&](int64_t c) {
        const int64_t k_lo = c * chunk, k_hi = std::min(n_sel, (c + 1) * chunk);
        if (k_lo >= k_hi) return;
        // the selected cells have all their neighbours in air, so their minus and plus
        // neighbours along the axis grow with them: one forward search per chunk
        const int64_t a0 = sel[k_lo];
        int64_t pm = std::lower_bound(sel, sel + n_sel, int64_t(nb[6 * a0 + 2 * axis])) - sel;
        int64_t pp = std::lower_bound(sel, sel + n_sel, int64_t(nb[6 * a0 + 2 * axis + 1])) - sel;
        for (int64_t k = k_lo; k < k_hi; ++k) {
            const int64_t a = sel[k];
            const int32_t m = nb[6 * a + 2 * axis], p = nb[6 * a + 2 * axis + 1];
            nbm[k] = m;
            nbp[k] = p;
            // a query below the last one would need a fresh search: the forward one needs order
            if (pm > 0 && sel[pm - 1] >= m)
                pm = std::lower_bound(sel, sel + n_sel, int64_t(m)) - sel;
            if (pp > 0 && sel[pp - 1] >= p)
                pp = std::lower_bound(sel, sel + n_sel, int64_t(p)) - sel;
            while (pm < n_sel && sel[pm] < m) ++pm;
            while (pp < n_sel && sel[pp] < p) ++pp;
            locm[k] = (pm < n_sel && sel[pm] == m) ? static_cast<int32_t>(pm) : -1;
            locp[k] = (pp < n_sel && sel[pp] == p) ? static_cast<int32_t>(pp) : -1;
            const int64_t ia = static_cast<int64_t>(cells[3 * a + axis]) + offset;
            const double lo = static_cast<double>(npml - 1 - ia) / e;
            const double hi = static_cast<double>(ia - (shp - npml)) / e;
            const double u = lo > hi ? lo : hi;
            us[k] = u < 0.0 ? 0.0 : (u > 1.0 ? 1.0 : u);
        }
    });
    return n_sel;
}

/** 1 where an air cell is a CPML cell or reaches one through nb or nb2 (pmlm: n_air + 1
 *  entries, the ghost one 0): the cells kept at order 2 around the absorbing layer. */
AUR_API void aur_grid_collar(const int32_t* nb, const int32_t* nb2, int64_t n_air,
                             const uint8_t* pmlm, uint8_t* out, int32_t n_threads) {
    const int nt = resolve_threads(n_threads);
    const int64_t chunk = std::max<int64_t>(1 << 16, n_air / (8 * nt) + 1);
    parallel_chunks((n_air + chunk - 1) / chunk, nt, [&](int64_t c) {
        for (int64_t a = c * chunk; a < std::min(n_air, (c + 1) * chunk); ++a) {
            bool b = pmlm[a] != 0;
            for (int f = 0; f < 6 && !b; ++f)
                b = pmlm[nb[6 * a + f]] != 0 || pmlm[nb2[6 * a + f]] != 0;
            out[a] = b ? 1 : 0;
        }
    });
}

}  // extern "C"

extern "C" {

/** Wall faces of direction f (-x +x -y +y -z +z): air cells whose neighbour there is the
 *  ghost, ascending (wi, n_air entries reserved); inb = 1 if that neighbour is a solid cell
 *  inside the grid, 0 at the grid border. Returns their number. */
AUR_API int64_t aur_grid_wall_list(const int32_t* cells, const int32_t* nb, int64_t n_air,
                                   const int32_t* n32, int32_t f, int64_t* wi, uint8_t* inb,
                                   int32_t n_threads) {
    const int ax = f / 2;
    const int32_t sgn = (f % 2) ? 1 : -1;
    const int nt = resolve_threads(n_threads);
    const int64_t chunk = std::max<int64_t>(1 << 16, n_air / (8 * nt) + 1);
    const int64_t n_chunks = (n_air + chunk - 1) / chunk;
    std::vector<int64_t> cnt(static_cast<size_t>(n_chunks + 1), 0);
    parallel_chunks(n_chunks, nt, [&](int64_t c) {
        int64_t m = 0;
        for (int64_t a = c * chunk; a < std::min(n_air, (c + 1) * chunk); ++a)
            m += nb[6 * a + f] >= n_air;
        cnt[static_cast<size_t>(c + 1)] = m;
    });
    for (int64_t c = 0; c < n_chunks; ++c) cnt[c + 1] += cnt[c];
    parallel_chunks(n_chunks, nt, [&](int64_t c) {
        int64_t m = cnt[c];
        for (int64_t a = c * chunk; a < std::min(n_air, (c + 1) * chunk); ++a) {
            if (nb[6 * a + f] < n_air) continue;
            const int32_t q = cells[3 * a + ax] + sgn;
            wi[m] = a;
            inb[m] = (q >= 0 && q < n32[ax]) ? 1 : 0;
            ++m;
        }
    });
    return cnt[n_chunks];
}

}  // extern "C"

extern "C" {

/** FdtdGrid coefficients, numpy's elementwise operations in its order: Gamma = half_lam gam,
 *  den = (ph + Gamma) + s_half, c_center = 2 ph - K lam2, c_old = ((Gamma + s_half) - ph) / den,
 *  c_now = c_center / den, c_nb = lam2 / den, and c_drv = lam_dt / den when c_drv is given. */
AUR_API void aur_grid_coefficients(int64_t n_air, double half_lam, double lam2, double lam_dt,
                                   const double* gam, const double* K, const double* s_half,
                                   const double* ph, double* Gamma, double* c_center,
                                   double* c_old, double* c_now, double* c_nb, double* c_drv,
                                   int32_t n_threads) {
    const int nt = resolve_threads(n_threads);
    const int64_t chunk = std::max<int64_t>(1 << 16, n_air / (8 * nt) + 1);
    parallel_chunks((n_air + chunk - 1) / chunk, nt, [&](int64_t c) {
        for (int64_t i = c * chunk; i < std::min(n_air, (c + 1) * chunk); ++i) {
            const double g = half_lam * gam[i];
            const double den = (ph[i] + g) + s_half[i];
            const double cc = 2.0 * ph[i] - K[i] * lam2;
            Gamma[i] = g;
            c_center[i] = cc;
            c_old[i] = ((g + s_half[i]) - ph[i]) / den;
            c_now[i] = cc / den;
            c_nb[i] = lam2 / den;
            if (c_drv) c_drv[i] = lam_dt / den;
        }
    });
}

}  // extern "C"

extern "C" {

/** dst = (float) src, numpy's float64 -> float32 cast (round to nearest), on all threads. */
AUR_API void aur_grid_to_f32(const double* src, int64_t n, float* dst, int32_t n_threads) {
    const int nt = resolve_threads(n_threads);
    const int64_t chunk = std::max<int64_t>(1 << 16, n / (8 * nt) + 1);
    parallel_chunks((n + chunk - 1) / chunk, nt, [&](int64_t c) {
        for (int64_t i = c * chunk; i < std::min(n, (c + 1) * chunk); ++i)
            dst[i] = static_cast<float>(src[i]);
    });
}

/** dst = np.maximum(src, lo): NaN kept, else the larger. */
AUR_API void aur_grid_max_scalar(const double* src, int64_t n, double lo, double* dst,
                                 int32_t n_threads) {
    const int nt = resolve_threads(n_threads);
    const int64_t chunk = std::max<int64_t>(1 << 16, n / (8 * nt) + 1);
    parallel_chunks((n + chunk - 1) / chunk, nt, [&](int64_t c) {
        for (int64_t i = c * chunk; i < std::min(n, (c + 1) * chunk); ++i) {
            const double v = src[i];
            dst[i] = (v != v || v >= lo) ? v : lo;
        }
    });
}

/** Number of x[i] (i < n) with x != ghost and x outside [lo, hi): references leaving a copy. */
AUR_API int64_t aur_grid_count_outside(const int32_t* x, int64_t n, int64_t ghost, int64_t lo,
                                       int64_t hi, int32_t n_threads) {
    const int nt = resolve_threads(n_threads);
    const int64_t chunk = std::max<int64_t>(1 << 16, n / (8 * nt) + 1);
    const int64_t n_c = (n + chunk - 1) / chunk;
    std::vector<int64_t> cnt(static_cast<size_t>(n_c), 0);
    parallel_chunks(n_c, nt, [&](int64_t c) {
        int64_t m = 0;
        for (int64_t i = c * chunk; i < std::min(n, (c + 1) * chunk); ++i) {
            const int64_t v = x[i];
            m += (v != ghost && (v < lo || v >= hi)) ? 1 : 0;
        }
        cnt[static_cast<size_t>(c)] = m;
    });
    int64_t tot = 0;
    for (int64_t v : cnt) tot += v;
    return tot;
}

/** The order-4 cells of FdtdGrid: all 12 neighbours in air (full), no volume damping
 *  (s_half <= 0), uncut volume (phi == 1), no link, and outside the CPML collar (collar may
 *  be NULL). out and every input hold n_air entries. */
AUR_API void aur_grid_order4(const uint8_t* full, const double* s_half, const double* phi,
                             const uint8_t* has_link, const uint8_t* collar, int64_t n_air,
                             uint8_t* out, int32_t n_threads) {
    const int nt = resolve_threads(n_threads);
    const int64_t chunk = std::max<int64_t>(1 << 16, n_air / (8 * nt) + 1);
    parallel_chunks((n_air + chunk - 1) / chunk, nt, [&](int64_t c) {
        for (int64_t i = c * chunk; i < std::min(n_air, (c + 1) * chunk); ++i)
            out[i] = (full[i] && s_half[i] <= 0.0 && phi[i] == 1.0 && !has_link[i]
                      && !(collar && collar[i])) ? 1 : 0;
    });
}

}  // extern "C"
