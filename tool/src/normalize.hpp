#pragma once

#include "blosum.hpp"
#include "search.hpp"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace kladon {

struct ProtHit {
    uint32_t target = 0;
    uint32_t target_sp = 0;
    float bitscore = 0.0f;
    float score_ratio = 0.0f;
    float norm_len = 0.0f;
    float norm_sp = 0.0f;
};

struct NormResult {
    std::vector<std::vector<ProtHit>> prot_hits;
    std::vector<float> sp_slope;
    std::vector<float> sp_intercept;
    std::vector<std::vector<uint32_t>> rbnh_adj;
    SparseGraph graph;
};

namespace detail {

struct RegParams {
    float slope = 0.48f;
    float intercept = -0.35f;
    bool valid = false;
};

inline RegParams fit_species_pair_regression(
    std::vector<std::pair<float, float>>& pts
) {
    RegParams res;
    if (pts.empty()) return res;

    std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });

    const size_t n = pts.size();
    std::vector<std::pair<float, float>> top_pts;

    if (n < 40) {
        std::vector<std::pair<float, size_t>> scored;
        scored.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            scored.emplace_back(pts[i].second - 0.48f * pts[i].first, i);
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        size_t keep = std::max<size_t>(1, n / 2);
        top_pts.reserve(keep);
        for (size_t i = 0; i < keep; ++i) top_pts.push_back(pts[scored[i].second]);
    } else {
        size_t bin_sz = std::clamp<size_t>(n / 16, 20, 1000);
        double top_frac = (n < 400) ? 0.20 : 0.05;
        for (size_t beg = 0; beg < n; beg += bin_sz) {
            size_t end = std::min(n, beg + bin_sz);
            if (end - beg < bin_sz / 2 && beg > 0) break;
            if (n - end < bin_sz / 2) end = n;

            std::vector<std::pair<float, float>> bin(pts.begin() + beg, pts.begin() + end);
            std::sort(bin.begin(), bin.end(), [](const auto& a, const auto& b) {
                return a.second > b.second;
            });
            size_t keep = std::max<size_t>(2, static_cast<size_t>(std::ceil(bin.size() * top_frac)));
            keep = std::min(keep, bin.size());
            for (size_t k = 0; k < keep; ++k) top_pts.push_back(bin[k]);
        }
    }

    if (top_pts.empty()) return res;

    double sx = 0.0, sy = 0.0;
    for (const auto& [x, y] : top_pts) {
        sx += x;
        sy += y;
    }
    double m = static_cast<double>(top_pts.size());
    double mx = sx / m;
    double my = sy / m;

    double sxx = 0.0, sxy = 0.0;
    for (const auto& [x, y] : top_pts) {
        double dx = x - mx;
        double dy = y - my;
        sxx += dx * dx;
        sxy += dx * dy;
    }

    double raw_slope = (sxx > 1e-6) ? (sxy / sxx) : 0.48;
    raw_slope = std::clamp(raw_slope, 0.20, 0.65);
    constexpr double PRIOR_WEIGHT = 25.0;
    double shrunk_slope = (m * raw_slope + PRIOR_WEIGHT * 0.48) / (m + PRIOR_WEIGHT);
    double intercept = my - shrunk_slope * mx;

    res.slope = static_cast<float>(shrunk_slope);
    res.intercept = static_cast<float>(intercept);
    res.valid = true;
    return res;
}

inline float length_ratio(uint32_t l1, uint32_t l2) {
    uint32_t lo = std::min(l1, l2);
    uint32_t hi = std::max(l1, l2);
    return hi > 0 ? static_cast<float>(lo) / static_cast<float>(hi) : 1.0f;
}

} // namespace detail

inline NormResult normalize_and_build_graph(
    const Dataset& ds,
    const std::vector<uint32_t>& local_prot_to_global,
    const std::vector<uint32_t>& local_prot_sp,
    uint32_t n_sp,
    const std::vector<uint32_t>& unique_uids,
    const UniqueHitList& unique_hits
) {
    const uint32_t n_prot = static_cast<uint32_t>(local_prot_to_global.size());
    NormResult out;
    out.prot_hits.resize(n_prot);
    out.sp_slope.assign(static_cast<size_t>(n_sp) * n_sp, 0.48f);
    out.sp_intercept.assign(static_cast<size_t>(n_sp) * n_sp, -0.35f);
    out.rbnh_adj.resize(n_prot);

    if (n_prot == 0) {
        out.graph.n = 0;
        out.graph.row_ptr.assign(1, 0);
        return out;
    }

    std::vector<int32_t> global_uid_to_search_idx(ds.num_unique(), -1);
    for (uint32_t ui = 0; ui < unique_uids.size(); ++ui) {
        global_uid_to_search_idx[unique_uids[ui]] = static_cast<int32_t>(ui);
    }

    std::vector<std::vector<uint32_t>> search_uid_to_local_prots(unique_uids.size());
    std::vector<uint32_t> local_prot_search_uid(n_prot, 0);
    std::vector<uint32_t> local_prot_len(n_prot, 0);
    for (uint32_t lp = 0; lp < n_prot; ++lp) {
        uint32_t gp = local_prot_to_global[lp];
        local_prot_len[lp] = ds.proteins[gp].length;
        uint32_t uid = ds.proteins[gp].unique_id;
        int32_t sui = global_uid_to_search_idx[uid];
        if (sui >= 0) {
            search_uid_to_local_prots[sui].push_back(lp);
            local_prot_search_uid[lp] = static_cast<uint32_t>(sui);
        }
    }

    std::vector<float> log10_self(n_prot);
    std::vector<float> self_pow(n_prot);
    for (uint32_t lp = 0; lp < n_prot; ++lp) {
        float ss = static_cast<float>(ds.proteins[local_prot_to_global[lp]].self_score);
        log10_self[lp] = std::log10(std::max(1.0f, ss));
        self_pow[lp] = std::pow(std::max(1.0f, ss), 0.48f);
    }

    // 1. Expand unique-sequence hits to local protein hits (cap at top K_PER_SP per target species)
    constexpr uint32_t K_PER_SP = 24;
    std::vector<uint32_t> sp_counts(n_sp, 0);

    for (uint32_t lp = 0; lp < n_prot; ++lp) {
        uint32_t sui = local_prot_search_uid[lp];
        auto& dst = out.prot_hits[lp];
        std::fill(sp_counts.begin(), sp_counts.end(), 0);

        const auto& same_u = search_uid_to_local_prots[sui];
        if (same_u.size() > 1) {
            const auto& pr = ds.proteins[local_prot_to_global[lp]];
            float self_bits = raw_to_bitscore(pr.self_score);
            for (uint32_t tp : same_u) {
                if (tp == lp) continue;
                uint32_t tsp = local_prot_sp[tp];
                if (sp_counts[tsp] < K_PER_SP) {
                    sp_counts[tsp]++;
                    float nlen = self_bits / std::max(1e-6f, self_pow[lp] * self_pow[tp]);
                    dst.push_back(ProtHit{tp, tsp, self_bits, 1.0f, nlen, 0.0f});
                }
            }
        }

        const auto& uhits = unique_hits.hits[sui];
        for (const auto& h : uhits) {
            const auto& tprots = search_uid_to_local_prots[h.target];
            for (uint32_t tp : tprots) {
                if (tp == lp) continue;
                uint32_t tsp = local_prot_sp[tp];
                if (sp_counts[tsp] < K_PER_SP) {
                    sp_counts[tsp]++;
                    float nlen = h.bitscore / std::max(1e-6f, self_pow[lp] * self_pow[tp]);
                    dst.push_back(ProtHit{tp, tsp, h.bitscore, h.score_ratio, nlen, 0.0f});
                }
            }
        }
    }

    // 2. Fit symmetric length & phylogenetic-distance regressions for each unordered species pair (X < Y)
    std::vector<std::vector<std::pair<float, float>>> pair_pts(static_cast<size_t>(n_sp) * n_sp);
    for (uint32_t lp = 0; lp < n_prot; ++lp) {
        uint32_t qsp = local_prot_sp[lp];
        std::fill(sp_counts.begin(), sp_counts.end(), 0);
        for (const auto& h : out.prot_hits[lp]) {
            if (h.target_sp == qsp) continue;
            if (sp_counts[h.target_sp] < 2) {
                sp_counts[h.target_sp]++;
                float logP = log10_self[lp] + log10_self[h.target];
                float logB = std::log10(std::max(1.0f, h.bitscore));
                pair_pts[static_cast<size_t>(qsp) * n_sp + h.target_sp].emplace_back(logP, logB);
            }
        }
    }

    std::vector<float> sp_avg_slope(n_sp, 0.48f);
    std::vector<float> sp_avg_intercept(n_sp, -0.35f);
    std::vector<uint32_t> sp_valid_cnt(n_sp, 0);

    for (uint32_t x = 0; x < n_sp; ++x) {
        for (uint32_t y = x + 1; y < n_sp; ++y) {
            auto& pxy = pair_pts[static_cast<size_t>(x) * n_sp + y];
            auto& pyx = pair_pts[static_cast<size_t>(y) * n_sp + x];
            std::vector<std::pair<float, float>> pooled;
            pooled.reserve(pxy.size() + pyx.size());
            pooled.insert(pooled.end(), pxy.begin(), pxy.end());
            pooled.insert(pooled.end(), pyx.begin(), pyx.end());

            auto reg = detail::fit_species_pair_regression(pooled);
            if (reg.valid) {
                out.sp_slope[static_cast<size_t>(x) * n_sp + y] = reg.slope;
                out.sp_intercept[static_cast<size_t>(x) * n_sp + y] = reg.intercept;
                out.sp_slope[static_cast<size_t>(y) * n_sp + x] = reg.slope;
                out.sp_intercept[static_cast<size_t>(y) * n_sp + x] = reg.intercept;

                auto accum = [&](uint32_t s) {
                    if (sp_valid_cnt[s] == 0) {
                        sp_avg_slope[s] = reg.slope;
                        sp_avg_intercept[s] = reg.intercept;
                    } else {
                        sp_avg_slope[s] += reg.slope;
                        sp_avg_intercept[s] += reg.intercept;
                    }
                    sp_valid_cnt[s]++;
                };
                accum(x);
                accum(y);
            }
            std::vector<std::pair<float, float>>().swap(pxy);
            std::vector<std::pair<float, float>>().swap(pyx);
        }
    }

    for (uint32_t x = 0; x < n_sp; ++x) {
        if (sp_valid_cnt[x] > 0) {
            sp_avg_slope[x] /= static_cast<float>(sp_valid_cnt[x]);
            sp_avg_intercept[x] /= static_cast<float>(sp_valid_cnt[x]);
        }
        out.sp_slope[static_cast<size_t>(x) * n_sp + x] = sp_avg_slope[x];
        out.sp_intercept[static_cast<size_t>(x) * n_sp + x] = sp_avg_intercept[x];
    }

    for (uint32_t lp = 0; lp < n_prot; ++lp) {
        uint32_t qsp = local_prot_sp[lp];
        for (auto& h : out.prot_hits[lp]) {
            size_t idx = static_cast<size_t>(qsp) * n_sp + h.target_sp;
            float a = out.sp_slope[idx];
            float b = out.sp_intercept[idx];
            float logP = log10_self[lp] + log10_self[h.target];
            float expected = std::pow(10.0f, b + a * logP);
            h.norm_sp = h.bitscore / std::max(1e-6f, expected);
        }
    }

    // 3. Identify Best Normalized Hit per (protein, target_species) and Reciprocal Best Normalized Hits (RBNH)
    constexpr uint32_t NO_HIT = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> best_target(static_cast<size_t>(n_prot) * n_sp, NO_HIT);
    std::vector<float> best_norm_sp(static_cast<size_t>(n_prot) * n_sp, -1.0f);
    std::vector<float> best_norm_len(static_cast<size_t>(n_prot) * n_sp, -1.0f);

    for (uint32_t lp = 0; lp < n_prot; ++lp) {
        uint32_t qsp = local_prot_sp[lp];
        size_t base = static_cast<size_t>(lp) * n_sp;
        for (const auto& h : out.prot_hits[lp]) {
            if (h.target_sp == qsp) continue;
            size_t slot = base + h.target_sp;
            if (h.norm_sp > best_norm_sp[slot] ||
                (h.norm_sp == best_norm_sp[slot] && h.target < best_target[slot])) {
                best_norm_sp[slot] = h.norm_sp;
                best_norm_len[slot] = h.norm_len;
                best_target[slot] = h.target;
            }
        }
    }

    // Gather raw RBNHs per protein along with their scores and length ratios
    struct RbnhEntry {
        uint32_t target;
        uint32_t target_sp;
        float norm_sp;
        float norm_len;
        float len_ratio;
    };
    std::vector<std::vector<RbnhEntry>> raw_rbnhs(n_prot);
    for (uint32_t lp = 0; lp < n_prot; ++lp) {
        uint32_t qsp = local_prot_sp[lp];
        size_t base = static_cast<size_t>(lp) * n_sp;
        for (uint32_t tsp = 0; tsp < n_sp; ++tsp) {
            if (tsp == qsp) continue;
            uint32_t tp = best_target[base + tsp];
            if (tp == NO_HIT) continue;
            uint32_t rev = best_target[static_cast<size_t>(tp) * n_sp + qsp];
            bool is_rbnh = (rev == lp);
            if (!is_rbnh && rev != NO_HIT) {
                float rev_best = best_norm_sp[static_cast<size_t>(tp) * n_sp + qsp];
                float my_score = best_norm_sp[base + tsp];
                if (my_score >= 0.995f * rev_best) is_rbnh = true;
            }
            if (is_rbnh) {
                float lr = detail::length_ratio(local_prot_len[lp], local_prot_len[tp]);
                raw_rbnhs[lp].push_back(RbnhEntry{tp, tsp, best_norm_sp[base + tsp], best_norm_len[base + tsp], lr});
            }
        }
    }

    // Compute per-protein median RBNH score, median length ratio, and outlier-protected lower bounds
    std::vector<float> median_rbnh_sp(n_prot, 0.0f);
    std::vector<float> median_rbnh_lr(n_prot, 1.0f);
    std::vector<float> thresh_rbnh_sp(n_prot, std::numeric_limits<float>::infinity());
    std::vector<float> thresh_rbnh_len(n_prot, std::numeric_limits<float>::infinity());
    std::vector<uint32_t> rbnh_count(n_prot, 0);

    // Mark purified RBNHs (excluding obvious chimeric/domain-only loss artifacts)
    // Also record fast lookup: rbnh_partner[lp * n_sp + tsp] = tp if (lp, tp) is a purified RBNH
    std::vector<uint32_t> rbnh_partner(static_cast<size_t>(n_prot) * n_sp, NO_HIT);

    // First pass: compute raw per-protein median RBNH score and length ratio for BOTH endpoints
    std::vector<float> raw_med_sp(n_prot, 0.0f);
    std::vector<float> raw_med_lr(n_prot, 1.0f);
    for (uint32_t lp = 0; lp < n_prot; ++lp) {
        const auto& rlist = raw_rbnhs[lp];
        if (rlist.empty()) continue;
        std::vector<float> sp_vals, lr_vals;
        sp_vals.reserve(rlist.size());
        lr_vals.reserve(rlist.size());
        for (const auto& r : rlist) {
            sp_vals.push_back(r.norm_sp);
            lr_vals.push_back(r.len_ratio);
        }
        std::sort(sp_vals.begin(), sp_vals.end());
        std::sort(lr_vals.begin(), lr_vals.end());
        raw_med_sp[lp] = sp_vals[sp_vals.size() / 2];
        raw_med_lr[lp] = lr_vals[lr_vals.size() / 2];
    }

    // Two-sided chimeric check: true chimeric domain bridge iff BOTH proteins independently
    // belong to full-length RBNH families of incompatible lengths! (Preserves truncated gene fragments!)
    auto is_chimeric_pair = [&](uint32_t u, uint32_t v, float norm_sp_uv) {
        float lr = detail::length_ratio(local_prot_len[u], local_prot_len[v]);
        if (lr >= 0.45f) return false;
        bool u_full = (raw_rbnhs[u].size() >= 2 && raw_med_lr[u] > 0.70f);
        bool v_full = (raw_rbnhs[v].size() >= 2 && raw_med_lr[v] > 0.70f);
        if (!u_full || !v_full) return false;
        return (norm_sp_uv < 0.78f * raw_med_sp[u] || norm_sp_uv < 0.78f * raw_med_sp[v]);
    };

    for (uint32_t lp = 0; lp < n_prot; ++lp) {
        const auto& rlist = raw_rbnhs[lp];
        if (rlist.empty()) continue;
        median_rbnh_lr[lp] = raw_med_lr[lp];

        std::vector<float> clean_sp, clean_len;
        clean_sp.reserve(rlist.size());
        clean_len.reserve(rlist.size());
        for (const auto& r : rlist) {
            if (is_chimeric_pair(lp, r.target, r.norm_sp)) continue;

            out.rbnh_adj[lp].push_back(r.target);
            rbnh_partner[static_cast<size_t>(lp) * n_sp + r.target_sp] = r.target;
            clean_sp.push_back(r.norm_sp);
            clean_len.push_back(r.norm_len);
        }

        if (clean_sp.empty()) continue;
        rbnh_count[lp] = static_cast<uint32_t>(clean_sp.size());
        std::sort(clean_sp.begin(), clean_sp.end());
        std::sort(clean_len.begin(), clean_len.end());

        float clean_med_sp = clean_sp[clean_sp.size() / 2];
        median_rbnh_sp[lp] = clean_med_sp;

        // Outlier-protected lower bound: prevents ONE spurious out-paralog RBNH (from gene loss)
        // from collapsing thresh_sp and flooding the graph with cross-paralog edges!
        float lo_sp = clean_sp[0];
        if (clean_sp.size() >= 4) {
            lo_sp = std::max(lo_sp, 0.72f * clean_med_sp);
        }
        thresh_rbnh_sp[lp] = lo_sp;

        float lo_len = clean_len[0];
        if (clean_len.size() >= 4 && clean_len[0] < 0.65f * clean_len[1]) {
            lo_len = 0.85f * clean_len[1];
        }
        thresh_rbnh_len[lp] = lo_len;
    }

    // 4. Build Orthogroup Graph Edges
    struct RawEdge {
        uint32_t u;
        uint32_t v;
        float w;
    };
    std::vector<RawEdge> dir_edges;
    dir_edges.reserve(static_cast<size_t>(n_prot) * std::min<uint32_t>(n_sp, 32));

    for (uint32_t lp = 0; lp < n_prot; ++lp) {
        uint32_t qsp = local_prot_sp[lp];
        size_t base = static_cast<size_t>(lp) * n_sp;
        bool has_rbnh = (rbnh_count[lp] > 0);

        if (has_rbnh) {
            float t_sp = thresh_rbnh_sp[lp];
            float t_len = thresh_rbnh_len[lp];

            for (const auto& h : out.prot_hits[lp]) {
                if (h.target_sp != qsp) {
                    uint32_t tp = h.target;
                    uint32_t tsp = h.target_sp;
                    bool is_purified_rbnh = (rbnh_partner[base + tsp] == tp) &&
                                            (rbnh_partner[static_cast<size_t>(tp) * n_sp + qsp] == lp);
                    if (is_purified_rbnh) {
                        // Guard against extreme spurious single-loss out-paralog RBNH
                        if (rbnh_count[lp] >= 4 && rbnh_count[tp] >= 4 &&
                            h.norm_sp < 0.42f * median_rbnh_sp[lp] &&
                            h.norm_sp < 0.42f * median_rbnh_sp[tp]) {
                            continue;
                        }
                        dir_edges.push_back(RawEdge{lp, tp, h.norm_sp});
                        continue;
                    }

                    if (h.norm_sp >= t_sp * 0.999f) {
                        // Two-sided chimeric guard on non-RBNH cross-species edges
                        if (is_chimeric_pair(lp, tp, h.norm_sp)) continue;
                        // Reciprocal out-paralog exclusion:
                        // If lp already has a clearly stronger RBNH w in tsp AND tp already has
                        // a clearly stronger RBNH u2 in qsp, then (lp, w) and (u2, tp) are distinct
                        // 1-to-1 ortholog pairs (out-paralogs), NOT co-orthologs!
                        uint32_t lp_rbnh_in_tsp = rbnh_partner[base + tsp];
                        uint32_t tp_rbnh_in_qsp = rbnh_partner[static_cast<size_t>(tp) * n_sp + qsp];
                        if (lp_rbnh_in_tsp != NO_HIT && lp_rbnh_in_tsp != tp &&
                            tp_rbnh_in_qsp != NO_HIT && tp_rbnh_in_qsp != lp) {
                            float s_lp_w = best_norm_sp[base + tsp];
                            float s_tp_u2 = best_norm_sp[static_cast<size_t>(tp) * n_sp + qsp];
                            if (h.norm_sp < 0.86f * s_lp_w && h.norm_sp < 0.86f * s_tp_u2) {
                                continue;
                            }
                        }
                        dir_edges.push_back(RawEdge{lp, tp, h.norm_sp});
                    }
                } else {
                    // Within-species putative in-paralog
                    if (h.norm_len >= t_len * 0.999f) {
                        if (is_chimeric_pair(lp, h.target, h.norm_sp)) continue;
                        dir_edges.push_back(RawEdge{lp, h.target, h.norm_sp});
                    }
                }
            }
        }

        // Asymmetric In-Paralog / WGD Rescue (Rule B)
        for (const auto& h_self : out.prot_hits[lp]) {
            if (h_self.target_sp != qsp) continue;
            uint32_t qprime = h_self.target;
            if (rbnh_count[qprime] == 0) continue;
            if (is_chimeric_pair(lp, qprime, h_self.norm_sp)) continue;

            uint32_t rescued_links = 0;
            for (uint32_t z = 0; z < n_sp; ++z) {
                if (z == qsp) continue;
                uint32_t w = best_target[base + z];
                if (w == NO_HIT) continue;
                if (rbnh_partner[base + z] == w) continue; // lp already has RBNH in z
                if (rbnh_partner[static_cast<size_t>(qprime) * n_sp + z] == w &&
                    rbnh_partner[static_cast<size_t>(w) * n_sp + qsp] == qprime) {
                    float len_lp_w = best_norm_len[base + z];
                    if (h_self.norm_len >= 0.85f * len_lp_w) {
                        float sp_lp_w = best_norm_sp[base + z];
                        dir_edges.push_back(RawEdge{lp, w, sp_lp_w});
                        rescued_links++;
                    }
                }
            }
            if (rescued_links > 0) {
                dir_edges.push_back(RawEdge{lp, qprime, h_self.norm_sp});
            }
        }
    }

    // Symmetrize edges deterministically into CSR
    struct PairEdge {
        uint32_t a;
        uint32_t b;
        float w;
        bool dir_ab;
    };
    std::vector<PairEdge> pairs;
    pairs.reserve(dir_edges.size());
    for (const auto& e : dir_edges) {
        if (e.u == e.v) continue;
        if (e.u < e.v) pairs.push_back(PairEdge{e.u, e.v, e.w, true});
        else pairs.push_back(PairEdge{e.v, e.u, e.w, false});
    }
    std::sort(pairs.begin(), pairs.end(), [](const PairEdge& x, const PairEdge& y) {
        if (x.a != y.a) return x.a < y.a;
        return x.b < y.b;
    });

    std::vector<uint32_t> deg(n_prot, 0);
    struct SymEdge {
        uint32_t a;
        uint32_t b;
        float w;
    };
    std::vector<SymEdge> sym_edges;
    sym_edges.reserve(pairs.size());

    size_t i = 0;
    while (i < pairs.size()) {
        uint32_t a = pairs[i].a;
        uint32_t b = pairs[i].b;
        float w_ab = 0.0f, w_ba = 0.0f;
        bool has_ab = false, has_ba = false;
        while (i < pairs.size() && pairs[i].a == a && pairs[i].b == b) {
            if (pairs[i].dir_ab) {
                if (!has_ab || pairs[i].w > w_ab) w_ab = pairs[i].w;
                has_ab = true;
            } else {
                if (!has_ba || pairs[i].w > w_ba) w_ba = pairs[i].w;
                has_ba = true;
            }
            ++i;
        }
        float w = (has_ab && has_ba) ? (0.5f * (w_ab + w_ba)) : (has_ab ? w_ab : w_ba);
        if (w > 1e-6f) {
            sym_edges.push_back(SymEdge{a, b, w});
            deg[a]++;
            deg[b]++;
        }
    }

    out.graph.n = n_prot;
    out.graph.row_ptr.resize(static_cast<size_t>(n_prot) + 1, 0);
    for (uint32_t u = 0; u < n_prot; ++u) {
        out.graph.row_ptr[u + 1] = out.graph.row_ptr[u] + deg[u];
    }
    out.graph.edges.resize(out.graph.row_ptr[n_prot]);
    std::vector<uint64_t> cursor = out.graph.row_ptr;
    for (const auto& e : sym_edges) {
        out.graph.edges[cursor[e.a]++] = WeightedEdge{e.b, e.w};
        out.graph.edges[cursor[e.b]++] = WeightedEdge{e.a, e.w};
    }
    for (uint32_t u = 0; u < n_prot; ++u) {
        auto beg = out.graph.edges.begin() + out.graph.row_ptr[u];
        auto end = out.graph.edges.begin() + out.graph.row_ptr[u + 1];
        std::sort(beg, end, [](const WeightedEdge& x, const WeightedEdge& y) {
            return x.to < y.to;
        });
    }

    return out;
}

} // namespace kladon
