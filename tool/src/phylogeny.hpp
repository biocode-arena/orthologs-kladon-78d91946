#pragma once

#include "aligner.hpp"
#include "flow_cluster.hpp"
#include "normalize.hpp"
#include "types.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace kladon {

struct TreeEdge {
    uint32_t u;
    uint32_t v;
    float len;
};

struct UnrootedTree {
    uint32_t n_leaves = 0;
    uint32_t n_nodes = 0;
    std::vector<std::vector<std::pair<uint32_t, float>>> adj;
    std::vector<TreeEdge> edges;
};

struct RootedTree {
    uint32_t n_leaves = 0;
    uint32_t n_nodes = 0;
    uint32_t root = 0;
    std::vector<int32_t> parent;
    std::vector<int32_t> left;
    std::vector<int32_t> right;
    std::vector<float> branch_len;
    std::vector<uint32_t> postorder;
};

namespace phylo_detail {

inline UnrootedTree build_nj(uint32_t n, std::vector<double> D) {
    UnrootedTree T;
    T.n_leaves = n;
    if (n < 3) return T;
    const uint32_t total_nodes = 2 * n - 2;
    T.n_nodes = total_nodes;
    T.adj.resize(total_nodes);

    std::vector<uint32_t> active_node(n);
    std::iota(active_node.begin(), active_node.end(), 0);
    uint32_t r = n;
    uint32_t next_internal = n;

    auto add_edge = [&](uint32_t u, uint32_t v, double len) {
        float fl = static_cast<float>(std::max(1e-5, len));
        T.adj[u].emplace_back(v, fl);
        T.adj[v].emplace_back(u, fl);
        T.edges.push_back(TreeEdge{u, v, fl});
    };

    std::vector<double> row_sum(n, 0.0);
    while (r > 3) {
        for (uint32_t i = 0; i < r; ++i) {
            double s = 0.0;
            const double* row = D.data() + static_cast<size_t>(i) * n;
            for (uint32_t j = 0; j < r; ++j) s += row[j];
            row_sum[i] = s;
        }
        double best_q = std::numeric_limits<double>::infinity();
        uint32_t bi = 0, bj = 1;
        double rf = static_cast<double>(r - 2);
        for (uint32_t i = 0; i < r; ++i) {
            const double* row = D.data() + static_cast<size_t>(i) * n;
            double ri = row_sum[i];
            for (uint32_t j = i + 1; j < r; ++j) {
                double q = rf * row[j] - ri - row_sum[j];
                if (q < best_q - 1e-12) {
                    best_q = q;
                    bi = i;
                    bj = j;
                }
            }
        }

        double dij = D[static_cast<size_t>(bi) * n + bj];
        double diw = 0.5 * dij + (row_sum[bi] - row_sum[bj]) / (2.0 * rf);
        double djw = dij - diw;

        uint32_t w = next_internal++;
        add_edge(w, active_node[bi], diw);
        add_edge(w, active_node[bj], djw);

        for (uint32_t k = 0; k < r; ++k) {
            if (k == bi || k == bj) continue;
            double dwk = 0.5 * (D[static_cast<size_t>(bi) * n + k] +
                                D[static_cast<size_t>(bj) * n + k] - dij);
            if (dwk < 0.0) dwk = 0.0;
            D[static_cast<size_t>(bi) * n + k] = dwk;
            D[static_cast<size_t>(k) * n + bi] = dwk;
        }
        D[static_cast<size_t>(bi) * n + bi] = 0.0;
        active_node[bi] = w;

        uint32_t last = r - 1;
        if (bj != last) {
            active_node[bj] = active_node[last];
            for (uint32_t k = 0; k < r; ++k) {
                if (k == bj || k == last) continue;
                D[static_cast<size_t>(bj) * n + k] = D[static_cast<size_t>(last) * n + k];
                D[static_cast<size_t>(k) * n + bj] = D[static_cast<size_t>(k) * n + last];
            }
            D[static_cast<size_t>(bj) * n + bj] = 0.0;
        }
        --r;
    }

    uint32_t w = next_internal++;
    double d01 = D[static_cast<size_t>(0) * n + 1];
    double d02 = D[static_cast<size_t>(0) * n + 2];
    double d12 = D[static_cast<size_t>(1) * n + 2];
    add_edge(w, active_node[0], 0.5 * (d01 + d02 - d12));
    add_edge(w, active_node[1], 0.5 * (d01 + d12 - d02));
    add_edge(w, active_node[2], 0.5 * (d02 + d12 - d01));
    return T;
}

inline RootedTree root_at_edge(const UnrootedTree& UT, uint32_t edge_idx, float pos_from_u = -1.0f) {
    RootedTree RT;
    RT.n_leaves = UT.n_leaves;
    RT.n_nodes = UT.n_nodes + 1;
    RT.root = UT.n_nodes;
    RT.parent.assign(RT.n_nodes, -1);
    RT.left.assign(RT.n_nodes, -1);
    RT.right.assign(RT.n_nodes, -1);
    RT.branch_len.assign(RT.n_nodes, 0.0f);

    const TreeEdge& e = UT.edges[edge_idx];
    float len_u = (pos_from_u >= 0.0f) ? pos_from_u : (0.5f * e.len);
    float len_v = std::max(0.0f, e.len - len_u);

    RT.left[RT.root] = static_cast<int32_t>(e.u);
    RT.right[RT.root] = static_cast<int32_t>(e.v);
    RT.parent[e.u] = static_cast<int32_t>(RT.root);
    RT.parent[e.v] = static_cast<int32_t>(RT.root);
    RT.branch_len[e.u] = len_u;
    RT.branch_len[e.v] = len_v;

    struct Frame {
        uint32_t node;
        uint32_t par_in_ut;
        bool visited;
    };
    std::vector<Frame> st;
    st.reserve(RT.n_nodes * 2);
    st.push_back(Frame{e.v, e.u, false});
    st.push_back(Frame{e.u, e.v, false});

    RT.postorder.reserve(RT.n_nodes);
    while (!st.empty()) {
        Frame f = st.back();
        st.pop_back();
        if (f.visited) {
            RT.postorder.push_back(f.node);
            continue;
        }
        st.push_back(Frame{f.node, f.par_in_ut, true});
        int child_cnt = 0;
        for (const auto& [nb, w] : UT.adj[f.node]) {
            if (nb == f.par_in_ut) continue;
            RT.parent[nb] = static_cast<int32_t>(f.node);
            RT.branch_len[nb] = w;
            if (child_cnt == 0) RT.left[f.node] = static_cast<int32_t>(nb);
            else RT.right[f.node] = static_cast<int32_t>(nb);
            ++child_cnt;
            st.push_back(Frame{nb, f.node, false});
        }
    }
    RT.postorder.push_back(RT.root);
    return RT;
}

inline std::pair<double, float> minvar_on_edge(const UnrootedTree& UT, uint32_t edge_idx) {
    const TreeEdge& e = UT.edges[edge_idx];
    auto collect_side = [&](uint32_t start, uint32_t blocked, uint32_t& cnt, double& sum_d, double& sum_d2) {
        cnt = 0;
        sum_d = 0.0;
        sum_d2 = 0.0;
        std::vector<std::tuple<uint32_t, uint32_t, double>> st;
        st.emplace_back(start, blocked, 0.0);
        while (!st.empty()) {
            auto [u, par, dist] = st.back();
            st.pop_back();
            if (u < UT.n_leaves) {
                cnt++;
                sum_d += dist;
                sum_d2 += dist * dist;
            } else {
                for (const auto& [nb, w] : UT.adj[u]) {
                    if (nb != par) st.emplace_back(nb, u, dist + static_cast<double>(w));
                }
            }
        }
    };

    uint32_t nA = 0, nB = 0;
    double SA = 0.0, QA = 0.0, SB = 0.0, QB = 0.0;
    collect_side(e.u, e.v, nA, SA, QA);
    collect_side(e.v, e.u, nB, SB, QB);

    double n = static_cast<double>(nA + nB);
    double w = static_cast<double>(e.len);
    double c0 = SA + SB + nB * w;
    double c1 = static_cast<double>(static_cast<int64_t>(nA) - static_cast<int64_t>(nB));
    double A = 4.0 * static_cast<double>(nA) * static_cast<double>(nB) / n;
    double B = 2.0 * (SA - SB - nB * w) - (2.0 / n) * c0 * c1;

    double x = (A > 1e-12) ? (-B / (2.0 * A)) : (0.5 * w);
    x = std::clamp(x, 0.0, w);

    double sum_all = c0 + c1 * x;
    double sum_sq = (QA + 2.0 * SA * x + nA * x * x) +
                    (QB + 2.0 * SB * (w - x) + nB * (w - x) * (w - x));
    double var = (sum_sq / n) - (sum_all / n) * (sum_all / n);
    if (var < 0.0) var = 0.0;
    return {var, static_cast<float>(x)};
}

struct SpeciesTreeReconciler {
    RootedTree tree;
    uint32_t n_sp = 0;
    uint32_t n_nodes = 0;
    std::vector<uint32_t> depth;
    std::vector<uint32_t> lca_table;
    std::vector<uint8_t> basal_clade;

    void init(const RootedTree& rt) {
        tree = rt;
        n_sp = rt.n_leaves;
        n_nodes = rt.n_nodes;
        depth.assign(n_nodes, 0);
        for (int i = static_cast<int>(rt.postorder.size()) - 1; i >= 0; --i) {
            uint32_t u = rt.postorder[i];
            if (rt.parent[u] >= 0) depth[u] = depth[rt.parent[u]] + 1;
        }
        lca_table.assign(static_cast<size_t>(n_nodes) * n_nodes, rt.root);
        for (uint32_t a = 0; a < n_nodes; ++a) {
            for (uint32_t b = a; b < n_nodes; ++b) {
                uint32_t x = a, y = b;
                while (depth[x] > depth[y]) x = static_cast<uint32_t>(rt.parent[x]);
                while (depth[y] > depth[x]) y = static_cast<uint32_t>(rt.parent[y]);
                while (x != y) {
                    x = static_cast<uint32_t>(rt.parent[x]);
                    y = static_cast<uint32_t>(rt.parent[y]);
                }
                lca_table[static_cast<size_t>(a) * n_nodes + b] = x;
                lca_table[static_cast<size_t>(b) * n_nodes + a] = x;
            }
        }
        basal_clade.assign(n_sp, 0);
        auto mark_sub = [&](int32_t start, uint8_t side) {
            if (start < 0) return;
            std::vector<uint32_t> st = {static_cast<uint32_t>(start)};
            while (!st.empty()) {
                uint32_t u = st.back();
                st.pop_back();
                if (u < n_sp) basal_clade[u] = side;
                else {
                    if (rt.left[u] >= 0) st.push_back(static_cast<uint32_t>(rt.left[u]));
                    if (rt.right[u] >= 0) st.push_back(static_cast<uint32_t>(rt.right[u]));
                }
            }
        };
        mark_sub(rt.left[rt.root], 0);
        mark_sub(rt.right[rt.root], 1);
    }

    inline uint32_t lca(uint32_t a, uint32_t b) const {
        return lca_table[static_cast<size_t>(a) * n_nodes + b];
    }

    struct ReconResult {
        uint32_t dups = 0;
        uint32_t losses = 0;
        uint32_t root_dups = 0;
        std::vector<uint32_t> node_map;
        std::vector<uint8_t> is_dup;
    };

    ReconResult reconcile(const RootedTree& G, const std::vector<uint32_t>& leaf_sp) const {
        ReconResult r;
        r.node_map.resize(G.n_nodes, 0);
        r.is_dup.assign(G.n_nodes, 0);

        for (uint32_t u : G.postorder) {
            if (u < G.n_leaves) {
                r.node_map[u] = leaf_sp[u];
            } else {
                uint32_t c1 = static_cast<uint32_t>(G.left[u]);
                uint32_t c2 = static_cast<uint32_t>(G.right[u]);
                uint32_t m1 = r.node_map[c1];
                uint32_t m2 = r.node_map[c2];
                uint32_t m = lca(m1, m2);
                r.node_map[u] = m;
                bool dup = (m == m1 || m == m2);
                if (dup) {
                    r.is_dup[u] = 1;
                    r.dups++;
                    if (m == tree.root) r.root_dups++;
                    r.losses += (depth[m1] - depth[m]) + (depth[m2] - depth[m]);
                } else {
                    r.losses += (depth[m1] - depth[m] - 1) + (depth[m2] - depth[m] - 1);
                }
            }
        }
        return r;
    }

    // Fast optimal DL rooting: only evaluates MinVar on edges that achieve minimum DL cost!
    std::pair<uint32_t, ReconResult> best_dl_root(
        const UnrootedTree& UG,
        const std::vector<uint32_t>& leaf_sp
    ) const {
        uint32_t best_edge = 0;
        uint64_t best_cost = std::numeric_limits<uint64_t>::max();
        double best_var = std::numeric_limits<double>::infinity();
        ReconResult best_rec;

        for (uint32_t ei = 0; ei < UG.edges.size(); ++ei) {
            RootedTree RT = root_at_edge(UG, ei);
            ReconResult rec = reconcile(RT, leaf_sp);
            uint64_t cost = 3ULL * rec.dups + rec.losses;
            if (cost < best_cost) {
                best_cost = cost;
                best_edge = ei;
                best_rec = std::move(rec);
                best_var = std::numeric_limits<double>::infinity();
            } else if (cost == best_cost) {
                if (std::isinf(best_var)) {
                    best_var = minvar_on_edge(UG, best_edge).first;
                }
                double var = minvar_on_edge(UG, ei).first;
                if (var < best_var - 1e-9) {
                    best_var = var;
                    best_edge = ei;
                    best_rec = std::move(rec);
                }
            }
        }
        return {best_edge, std::move(best_rec)};
    }
};

// Build cluster distance matrix using precomputed hits + AVX2 16-way SW for missing pairs
inline std::vector<double> build_cluster_distance_matrix(
    const Dataset& ds,
    const std::vector<uint32_t>& local_prot_to_global,
    const std::vector<std::vector<ProtHit>>& prot_hits,
    const std::vector<uint32_t>& members,
    SwScratch& scratch
) {
    const uint32_t m = static_cast<uint32_t>(members.size());
    std::vector<double> D(static_cast<size_t>(m) * m, -1.0);
    for (uint32_t i = 0; i < m; ++i) D[static_cast<size_t>(i) * m + i] = 0.0;

    std::unordered_map<uint32_t, uint32_t> pos_map;
    pos_map.reserve(m * 2);
    for (uint32_t i = 0; i < m; ++i) pos_map[members[i]] = i;

    for (uint32_t i = 0; i < m; ++i) {
        uint32_t u = members[i];
        for (const auto& h : prot_hits[u]) {
            auto it = pos_map.find(h.target);
            if (it == pos_map.end()) continue;
            uint32_t j = it->second;
            if (i == j) continue;
            double r = std::clamp(static_cast<double>(h.score_ratio), 0.02, 1.0);
            double dist = -std::log(r);
            if (D[static_cast<size_t>(i) * m + j] < 0.0 || dist < D[static_cast<size_t>(i) * m + j]) {
                D[static_cast<size_t>(i) * m + j] = dist;
                D[static_cast<size_t>(j) * m + i] = dist;
            }
        }
    }

    const double max_dist = -std::log(0.02);
    std::vector<uint32_t> missing_j;
    missing_j.reserve(m);

    for (uint32_t i = 0; i < m; ++i) {
        missing_j.clear();
        for (uint32_t j = i + 1; j < m; ++j) {
            if (D[static_cast<size_t>(i) * m + j] < 0.0) {
                missing_j.push_back(j);
            }
        }
        if (missing_j.empty()) continue;

        uint32_t gi = local_prot_to_global[members[i]];
        const auto& pi = ds.proteins[gi];
        const uint8_t* si = ds.seq_data.data() + pi.seq_offset;

        if (m <= 160 && pi.length <= 1024) {
            // Collect short targets for 16-way AVX2 batch SW
            std::vector<uint32_t> batch_j;
            batch_j.reserve(missing_j.size());
            for (uint32_t j : missing_j) {
                const auto& pj = ds.proteins[local_prot_to_global[members[j]]];
                if (pj.length <= 1024) {
                    batch_j.push_back(j);
                } else {
                    D[static_cast<size_t>(i) * m + j] = max_dist;
                    D[static_cast<size_t>(j) * m + i] = max_dist;
                }
            }
            const uint8_t* t_ptrs[16];
            int32_t t_lens[16];
            int32_t scores[16];
            for (size_t b = 0; b < batch_j.size(); b += 16) {
                int32_t cnt = static_cast<int32_t>(std::min<size_t>(16, batch_j.size() - b));
                for (int32_t k = 0; k < cnt; ++k) {
                    const auto& pj = ds.proteins[local_prot_to_global[members[batch_j[b + k]]]];
                    t_ptrs[k] = ds.seq_data.data() + pj.seq_offset;
                    t_lens[k] = static_cast<int32_t>(pj.length);
                }
                sw_batch_16(si, static_cast<int32_t>(pi.length), t_ptrs, t_lens, cnt, scores, scratch);
                for (int32_t k = 0; k < cnt; ++k) {
                    uint32_t j = batch_j[b + k];
                    const auto& pj = ds.proteins[local_prot_to_global[members[j]]];
                    double dist = max_dist;
                    if (scores[k] > 0) {
                        double denom = std::sqrt(static_cast<double>(pi.self_score) *
                                                 static_cast<double>(pj.self_score));
                        double r = std::clamp(static_cast<double>(scores[k]) / std::max(1.0, denom), 0.02, 1.0);
                        dist = -std::log(r);
                    }
                    D[static_cast<size_t>(i) * m + j] = dist;
                    D[static_cast<size_t>(j) * m + i] = dist;
                }
            }
        } else {
            for (uint32_t j : missing_j) {
                D[static_cast<size_t>(i) * m + j] = max_dist;
                D[static_cast<size_t>(j) * m + i] = max_dist;
            }
        }
    }
    return D;
}

} // namespace phylo_detail

inline std::vector<uint32_t> refine_orthogroups_phylogenetically(
    const Dataset& ds,
    const std::vector<uint32_t>& local_prot_to_global,
    const std::vector<uint32_t>& local_prot_sp,
    uint32_t n_sp,
    const NormResult& norm,
    std::vector<uint32_t> cluster_ids,
    uint32_t threads = 1
) {
    const uint32_t n_prot = static_cast<uint32_t>(local_prot_to_global.size());
    if (n_sp < 4 || n_prot == 0) {
        return cluster_ids;
    }

    // 1. Estimate S x S species distance matrix from median RBNH evolutionary distance -ln(score_ratio)
    std::vector<std::vector<float>> sp_dists(static_cast<size_t>(n_sp) * n_sp);
    for (uint32_t u = 0; u < n_prot; ++u) {
        uint32_t su = local_prot_sp[u];
        for (uint32_t v : norm.rbnh_adj[u]) {
            if (v <= u) continue;
            uint32_t sv = local_prot_sp[v];
            if (su == sv) continue;
            float ratio = 0.0f;
            for (const auto& h : norm.prot_hits[u]) {
                if (h.target == v) {
                    ratio = h.score_ratio;
                    break;
                }
            }
            if (ratio > 0.0f) {
                float d = -std::log(std::clamp(ratio, 0.05f, 1.0f));
                uint32_t a = std::min(su, sv);
                uint32_t b = std::max(su, sv);
                sp_dists[static_cast<size_t>(a) * n_sp + b].push_back(d);
            }
        }
    }

    std::vector<double> D_sp(static_cast<size_t>(n_sp) * n_sp, 0.0);
    double max_obs = 0.5;
    for (uint32_t a = 0; a < n_sp; ++a) {
        for (uint32_t b = a + 1; b < n_sp; ++b) {
            auto& vec = sp_dists[static_cast<size_t>(a) * n_sp + b];
            if (!vec.empty()) {
                std::nth_element(vec.begin(), vec.begin() + vec.size() / 2, vec.end());
                double med = static_cast<double>(vec[vec.size() / 2]);
                D_sp[static_cast<size_t>(a) * n_sp + b] = med;
                D_sp[static_cast<size_t>(b) * n_sp + a] = med;
                if (med > max_obs) max_obs = med;
            } else {
                D_sp[static_cast<size_t>(a) * n_sp + b] = -1.0;
                D_sp[static_cast<size_t>(b) * n_sp + a] = -1.0;
            }
        }
    }
    for (uint32_t a = 0; a < n_sp; ++a) {
        for (uint32_t b = a + 1; b < n_sp; ++b) {
            if (D_sp[static_cast<size_t>(a) * n_sp + b] < 0.0) {
                D_sp[static_cast<size_t>(a) * n_sp + b] = max_obs * 1.5;
                D_sp[static_cast<size_t>(b) * n_sp + a] = max_obs * 1.5;
            }
        }
    }

    UnrootedTree sp_unrooted = phylo_detail::build_nj(n_sp, D_sp);
    if (sp_unrooted.edges.empty()) return cluster_ids;

    uint32_t max_cid = 0;
    for (uint32_t c : cluster_ids) max_cid = std::max(max_cid, c);
    std::vector<std::vector<uint32_t>> clusters(max_cid + 1);
    for (uint32_t u = 0; u < n_prot; ++u) clusters[cluster_ids[u]].push_back(u);

    // 2. Root species tree using Duplication-Loss Parsimony + MinVar
    SwScratch main_scratch;
    struct SampleGeneTree {
        UnrootedTree tree;
        std::vector<uint32_t> leaf_sp;
    };
    std::vector<SampleGeneTree> dup_trees;
    std::vector<uint32_t> sp_cnt(n_sp, 0);

    for (const auto& cl : clusters) {
        if (dup_trees.size() >= 80) break;
        if (cl.size() < 4 || cl.size() > 64) continue;
        std::fill(sp_cnt.begin(), sp_cnt.end(), 0);
        uint32_t n_present = 0, n_multi = 0, n_single = 0;
        for (uint32_t u : cl) sp_cnt[local_prot_sp[u]]++;
        for (uint32_t s = 0; s < n_sp; ++s) {
            if (sp_cnt[s] > 0) n_present++;
            if (sp_cnt[s] >= 2) n_multi++;
            else if (sp_cnt[s] == 1) n_single++;
        }
        if (n_present >= 4 && n_multi >= 2 && n_single >= 1) {
            auto D = phylo_detail::build_cluster_distance_matrix(ds, local_prot_to_global, norm.prot_hits, cl, main_scratch);
            UnrootedTree gt = phylo_detail::build_nj(static_cast<uint32_t>(cl.size()), std::move(D));
            std::vector<uint32_t> lsp(cl.size());
            for (size_t i = 0; i < cl.size(); ++i) lsp[i] = local_prot_sp[cl[i]];
            dup_trees.push_back(SampleGeneTree{std::move(gt), std::move(lsp)});
        }
    }

    const uint32_t n_sp_edges = static_cast<uint32_t>(sp_unrooted.edges.size());
    std::vector<uint64_t> edge_dl_cost(n_sp_edges, 0);
    std::vector<double> edge_var(n_sp_edges, 0.0);
    std::vector<float> edge_pos(n_sp_edges, 0.0f);

    // Parallelize species-tree root evaluation across edges
    {
        std::atomic<uint32_t> next_e{0};
        auto root_worker = [&]() {
            while (true) {
                uint32_t ei = next_e.fetch_add(1, std::memory_order_relaxed);
                if (ei >= n_sp_edges) break;
                auto [var, x] = phylo_detail::minvar_on_edge(sp_unrooted, ei);
                edge_var[ei] = var;
                edge_pos[ei] = x;
                if (!dup_trees.empty()) {
                    RootedTree cand_sp = phylo_detail::root_at_edge(sp_unrooted, ei, x);
                    phylo_detail::SpeciesTreeReconciler rec;
                    rec.init(cand_sp);
                    uint64_t total_dl = 0;
                    for (const auto& sgt : dup_trees) {
                        auto [ge, rres] = rec.best_dl_root(sgt.tree, sgt.leaf_sp);
                        total_dl += 3ULL * rres.dups + rres.losses;
                    }
                    edge_dl_cost[ei] = total_dl;
                }
            }
        };
        uint32_t nt = std::min<uint32_t>(std::max<uint32_t>(1, threads), n_sp_edges);
        if (nt <= 1) root_worker();
        else {
            std::vector<std::thread> pool;
            for (uint32_t t = 0; t < nt; ++t) pool.emplace_back(root_worker);
            for (auto& w : pool) w.join();
        }
    }

    uint64_t best_total_dl = std::numeric_limits<uint64_t>::max();
    for (uint32_t ei = 0; ei < n_sp_edges; ++ei) {
        if (edge_dl_cost[ei] < best_total_dl) best_total_dl = edge_dl_cost[ei];
    }
    uint64_t dl_allow = dup_trees.empty() ? 0ULL : (best_total_dl + std::max<uint64_t>(2, dup_trees.size() / 10));
    uint32_t best_sp_root_edge = 0;
    float best_sp_root_pos = 0.0f;
    double best_sp_var = std::numeric_limits<double>::infinity();
    for (uint32_t ei = 0; ei < n_sp_edges; ++ei) {
        if (!dup_trees.empty() && edge_dl_cost[ei] > dl_allow) continue;
        if (edge_var[ei] < best_sp_var) {
            best_sp_var = edge_var[ei];
            best_sp_root_edge = ei;
            best_sp_root_pos = edge_pos[ei];
        }
    }

    RootedTree sp_rooted = phylo_detail::root_at_edge(sp_unrooted, best_sp_root_edge, best_sp_root_pos);
    phylo_detail::SpeciesTreeReconciler reconciler;
    reconciler.init(sp_rooted);

    // 3. Parallel out-paralog splitting via NJ + DL reconciliation + 4-point quartet validation
    const uint32_t orig_nc = static_cast<uint32_t>(clusters.size());
    std::vector<std::vector<std::vector<uint32_t>>> split_outputs(orig_nc);

    auto collect_leaves = [](const RootedTree& G, uint32_t start_node, std::vector<uint32_t>& out_leaves) {
        out_leaves.clear();
        std::vector<uint32_t> st = {start_node};
        while (!st.empty()) {
            uint32_t u = st.back();
            st.pop_back();
            if (u < G.n_leaves) out_leaves.push_back(u);
            else {
                if (G.left[u] >= 0) st.push_back(static_cast<uint32_t>(G.left[u]));
                if (G.right[u] >= 0) st.push_back(static_cast<uint32_t>(G.right[u]));
            }
        }
    };

    {
        std::atomic<uint32_t> next_c{0};
        auto split_worker = [&]() {
            SwScratch scratch;
            std::vector<uint32_t> loc_sp_cnt(n_sp, 0);

            auto split_rec = [&](auto&& self, const std::vector<uint32_t>& members,
                                 std::vector<std::vector<uint32_t>>& out_vec) -> void {
                const uint32_t m = static_cast<uint32_t>(members.size());
                if (m < 4) {
                    out_vec.push_back(members);
                    return;
                }

                // Handle giant superfamilies (m > 200) via two-stage resolution:
                //   (a) Compress tight within-species paralog cliques (score_ratio >= 0.72) into super-leaves
                //       and run NJ + DL splitting on super-leaves if compressed size <= 200.
                //   (b) Otherwise, test higher-inflation local Markov flow clustering (I = 2.4) to partition out-paralog
                //       subfamilies (accepting only when subclusters have multi-species overlap!).
                if (m > 200) {
                    std::unordered_map<uint32_t, uint32_t> mpos;
                    mpos.reserve(m * 2);
                    for (uint32_t i = 0; i < m; ++i) mpos[members[i]] = i;

                    // Stage (a): Greedy within-species tight super-leaf compression
                    std::vector<uint32_t> rep_of(m, UINT32_MAX);
                    std::vector<uint32_t> rep_members;
                    std::vector<std::vector<uint32_t>> super_groups;
                    for (uint32_t i = 0; i < m; ++i) {
                        if (rep_of[i] != UINT32_MAX) continue;
                        uint32_t gid = static_cast<uint32_t>(rep_members.size());
                        rep_of[i] = gid;
                        rep_members.push_back(members[i]);
                        super_groups.push_back({members[i]});
                        uint32_t u = members[i];
                        uint32_t su = local_prot_sp[u];
                        for (const auto& h : norm.prot_hits[u]) {
                            if (h.target_sp != su || h.score_ratio < 0.72f) continue;
                            auto it = mpos.find(h.target);
                            if (it != mpos.end() && rep_of[it->second] == UINT32_MAX) {
                                rep_of[it->second] = gid;
                                super_groups[gid].push_back(h.target);
                            }
                        }
                    }

                    if (rep_members.size() >= 4 && rep_members.size() <= 200) {
                        std::vector<std::vector<uint32_t>> rep_splits;
                        self(self, rep_members, rep_splits);
                        if (rep_splits.size() > 1) {
                            std::unordered_map<uint32_t, uint32_t> r2g;
                            for (uint32_t g = 0; g < rep_members.size(); ++g) r2g[rep_members[g]] = g;
                            for (const auto& rs : rep_splits) {
                                std::vector<uint32_t> expanded;
                                for (uint32_t rprot : rs) {
                                    const auto& sg = super_groups[r2g[rprot]];
                                    expanded.insert(expanded.end(), sg.begin(), sg.end());
                                }
                                std::sort(expanded.begin(), expanded.end());
                                out_vec.push_back(std::move(expanded));
                            }
                            return;
                        }
                        out_vec.push_back(members);
                        return;
                    }

                    // Stage (b): Subgraph higher-inflation Markov flow clustering for huge >200-super-leaf superfamilies
                    std::vector<std::vector<WeightedEdge>> sub_adj(m);
                    for (uint32_t i = 0; i < m; ++i) {
                        uint32_t u = members[i];
                        for (uint64_t ei = norm.graph.row_ptr[u]; ei < norm.graph.row_ptr[u + 1]; ++ei) {
                            auto it = mpos.find(norm.graph.edges[ei].to);
                            if (it != mpos.end()) {
                                sub_adj[i].push_back(WeightedEdge{it->second, norm.graph.edges[ei].weight});
                            }
                        }
                    }
                    FlowClusterParams hi_fc;
                    hi_fc.inflation = 2.4f;
                    hi_fc.max_iter = 50;
                    hi_fc.top_k = 80;
                    auto sub_lab = detail::flow_cluster_component(m, sub_adj, hi_fc);
                    uint32_t n_sub = 0;
                    for (uint32_t l : sub_lab) n_sub = std::max(n_sub, l + 1);
                    if (n_sub > 1 && n_sub < m) {
                        std::vector<std::vector<uint32_t>> sub_cls(n_sub);
                        for (uint32_t i = 0; i < m; ++i) sub_cls[sub_lab[i]].push_back(members[i]);
                        // Accept higher-inflation split only if >= 2 subclusters share >= 2 species (true out-paralogs!)
                        uint32_t multi_sp_subs = 0;
                        std::vector<uint32_t> sp_occ(n_sp, 0);
                        for (const auto& sc : sub_cls) {
                            std::vector<uint8_t> seen(n_sp, 0);
                            uint32_t sc_sp = 0;
                            for (uint32_t u : sc) {
                                uint32_t s = local_prot_sp[u];
                                if (!seen[s]) { seen[s] = 1; sc_sp++; sp_occ[s]++; }
                            }
                            if (sc_sp >= 2) multi_sp_subs++;
                        }
                        uint32_t shared_across_subs = 0;
                        for (uint32_t s = 0; s < n_sp; ++s) if (sp_occ[s] >= 2) shared_across_subs++;
                        if (multi_sp_subs >= 2 && shared_across_subs >= 2) {
                            for (auto& sc : sub_cls) {
                                if (sc.empty()) continue;
                                std::sort(sc.begin(), sc.end());
                                if (sc.size() <= 200) self(self, sc, out_vec);
                                else out_vec.push_back(std::move(sc));
                            }
                            return;
                        }
                    }
                    out_vec.push_back(members);
                    return;
                }
                std::fill(loc_sp_cnt.begin(), loc_sp_cnt.end(), 0);
                bool has_b0 = false, has_b1 = false;
                uint32_t n_multi = 0;
                for (uint32_t u : members) {
                    uint32_t s = local_prot_sp[u];
                    if (++loc_sp_cnt[s] == 2) n_multi++;
                    if (reconciler.basal_clade[s] == 0) has_b0 = true;
                    else has_b1 = true;
                }
                if (n_multi < 2 || !has_b0 || !has_b1) {
                    out_vec.push_back(members);
                    return;
                }

                auto D = phylo_detail::build_cluster_distance_matrix(ds, local_prot_to_global, norm.prot_hits, members, scratch);
                UnrootedTree UG = phylo_detail::build_nj(m, D);
                std::vector<uint32_t> lsp(m);
                for (uint32_t i = 0; i < m; ++i) lsp[i] = local_prot_sp[members[i]];

                auto [best_edge, rec] = reconciler.best_dl_root(UG, lsp);
                // Also test if a 1-loss partial-loss root duplication is strongly supported by MinVar
                // branch lengths when best_dl_root picked a 0-loss single-basal-clade WGD rooting!
                bool force_check_root_dup = false;
                if (rec.root_dups == 0) {
                    // Find MinVar-optimal root edge of UG and check if it implies a root duplication
                    // with strong clock/distance evidence (d(c1_same, c2_same) >= d(c1_same, c1_other))
                    uint32_t mv_edge = 0;
                    double mv_best = std::numeric_limits<double>::infinity();
                    for (uint32_t ei = 0; ei < UG.edges.size(); ++ei) {
                        double v = phylo_detail::minvar_on_edge(UG, ei).first;
                        if (v < mv_best) { mv_best = v; mv_edge = ei; }
                    }
                    RootedTree mv_rg = phylo_detail::root_at_edge(UG, mv_edge);
                    auto mv_rec = reconciler.reconcile(mv_rg, lsp);
                    if (mv_rec.node_map[mv_rg.root] == sp_rooted.root && mv_rec.is_dup[mv_rg.root]) {
                        // Only accept MinVar root-dup if it costs at most 1 extra loss over DL-optimal
                        uint64_t dl_opt = 3ULL * rec.dups + rec.losses;
                        uint64_t dl_mv = 3ULL * mv_rec.dups + mv_rec.losses;
                        if (dl_mv <= dl_opt + 2) {
                            // Verify rate-invariant distance test:
                            // Let L = root-spanning side, R = partial-loss side (contained in one basal clade B).
                            uint32_t mc1 = mv_rec.node_map[mv_rg.left[mv_rg.root]];
                            uint32_t mc2 = mv_rec.node_map[mv_rg.right[mv_rg.root]];
                            if ((mc1 == sp_rooted.root) != (mc2 == sp_rooted.root)) {
                                uint32_t full_node = (mc1 == sp_rooted.root) ? mv_rg.left[mv_rg.root] : mv_rg.right[mv_rg.root];
                                uint32_t part_node = (mc1 == sp_rooted.root) ? mv_rg.right[mv_rg.root] : mv_rg.left[mv_rg.root];
                                std::vector<uint32_t> F_idx, P_idx;
                                collect_leaves(mv_rg, full_node, F_idx);
                                collect_leaves(mv_rg, part_node, P_idx);
                                // Determine which basal clade P lies in
                                uint8_t p_basal = reconciler.basal_clade[lsp[P_idx[0]]];
                                double sum_pf_same = 0.0, sum_pf_other = 0.0;
                                uint32_t cnt_same = 0, cnt_other = 0;
                                double sum_ff_cross = 0.0;
                                uint32_t cnt_ff_cross = 0;
                                for (uint32_t p : P_idx) {
                                    for (uint32_t f : F_idx) {
                                        double d = D[static_cast<size_t>(p) * m + f];
                                        if (reconciler.basal_clade[lsp[f]] == p_basal) {
                                            sum_pf_same += d; cnt_same++;
                                        } else {
                                            sum_pf_other += d; cnt_other++;
                                        }
                                    }
                                }
                                for (uint32_t f1 : F_idx) {
                                    if (reconciler.basal_clade[lsp[f1]] != p_basal) continue;
                                    for (uint32_t f2 : F_idx) {
                                        if (reconciler.basal_clade[lsp[f2]] == p_basal) continue;
                                        sum_ff_cross += D[static_cast<size_t>(f1) * m + f2];
                                        cnt_ff_cross++;
                                    }
                                }
                                if (cnt_same > 0 && cnt_other > 0 && cnt_ff_cross > 0) {
                                    double d_pf_same = sum_pf_same / cnt_same;
                                    double d_pf_other = sum_pf_other / cnt_other;
                                    double d_ff_cross = sum_ff_cross / cnt_ff_cross;
                                    // Rate-consistency check: ensure P is NOT simply an accelerated
                                    // post-LCA WGD duplicate fooling MinVar rooting!
                                    double sum_p_int = 0.0, sum_f_int = 0.0;
                                    uint32_t cnt_p_int = 0, cnt_f_int = 0;
                                    for (size_t a = 0; a < P_idx.size(); ++a) {
                                        for (size_t b = a + 1; b < P_idx.size(); ++b) {
                                            if (lsp[P_idx[a]] != lsp[P_idx[b]]) {
                                                sum_p_int += D[static_cast<size_t>(P_idx[a]) * m + P_idx[b]];
                                                cnt_p_int++;
                                            }
                                        }
                                    }
                                    for (size_t a = 0; a < F_idx.size(); ++a) {
                                        if (reconciler.basal_clade[lsp[F_idx[a]]] != p_basal) continue;
                                        for (size_t b = a + 1; b < F_idx.size(); ++b) {
                                            if (reconciler.basal_clade[lsp[F_idx[b]]] != p_basal) continue;
                                            if (lsp[F_idx[a]] != lsp[F_idx[b]]) {
                                                sum_f_int += D[static_cast<size_t>(F_idx[a]) * m + F_idx[b]];
                                                cnt_f_int++;
                                            }
                                        }
                                    }
                                    bool rate_ok = true;
                                    if (cnt_p_int > 0 && cnt_f_int > 0) {
                                        double d_p_int = sum_p_int / cnt_p_int;
                                        double d_f_int = sum_f_int / cnt_f_int;
                                        if (d_p_int > 1.25 * d_f_int) rate_ok = false;
                                    }
                                    if (rate_ok && d_pf_same >= 0.94 * d_pf_other && d_pf_same > 1.05 * d_ff_cross) {
                                        best_edge = mv_edge;
                                        rec = std::move(mv_rec);
                                        force_check_root_dup = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if (rec.root_dups == 0 && !force_check_root_dup) {
                    out_vec.push_back(members);
                    return;
                }

                RootedTree RG = phylo_detail::root_at_edge(UG, best_edge);

                // Helper to evaluate whether a root-mapped duplication node `v` cleanly splits
                // its two child subtrees via 4-point quartet support.
                auto try_split_node = [&](uint32_t v, bool is_root_node) -> bool {
                    if (v < RG.n_leaves) return false;
                    if (rec.node_map[v] != sp_rooted.root || !rec.is_dup[v]) return false;
                    uint32_t c1 = static_cast<uint32_t>(RG.left[v]);
                    uint32_t c2 = static_cast<uint32_t>(RG.right[v]);
                    bool both_span_root = (rec.node_map[c1] == sp_rooted.root) &&
                                          (rec.node_map[c2] == sp_rooted.root);
                    bool partial_loss_root_dup = is_root_node && !both_span_root;
                    if (!both_span_root && !partial_loss_root_dup) return false;

                    std::vector<uint32_t> L_idx, R_idx;
                    collect_leaves(RG, c1, L_idx);
                    collect_leaves(RG, c2, R_idx);

                    std::vector<std::vector<uint32_t>> L_by_sp(n_sp), R_by_sp(n_sp);
                    for (uint32_t idx : L_idx) L_by_sp[lsp[idx]].push_back(idx);
                    for (uint32_t idx : R_idx) R_by_sp[lsp[idx]].push_back(idx);

                    std::vector<uint32_t> shared_sp;
                    for (uint32_t s = 0; s < n_sp; ++s) {
                        if (!L_by_sp[s].empty() && !R_by_sp[s].empty()) shared_sp.push_back(s);
                    }

                    const size_t min_shared = both_span_root ? 2U : 3U;
                    if (shared_sp.size() < min_shared) return false;

                    uint32_t q_pass = 0, q_total = 0;
                    double sum_within = 0.0, sum_between = 0.0;
                    for (size_t a = 0; a < shared_sp.size(); ++a) {
                        for (size_t b = a + 1; b < shared_sp.size(); ++b) {
                            uint32_t sx = shared_sp[a], sy = shared_sp[b];
                            double d_LL = std::numeric_limits<double>::infinity();
                            uint32_t ux = L_by_sp[sx][0], uy = L_by_sp[sy][0];
                            for (uint32_t i : L_by_sp[sx]) {
                                for (uint32_t j : L_by_sp[sy]) {
                                    double d = D[static_cast<size_t>(i) * m + j];
                                    if (d < d_LL) { d_LL = d; ux = i; uy = j; }
                                }
                            }
                            double d_RR = std::numeric_limits<double>::infinity();
                            uint32_t wx = R_by_sp[sx][0], wy = R_by_sp[sy][0];
                            for (uint32_t i : R_by_sp[sx]) {
                                for (uint32_t j : R_by_sp[sy]) {
                                    double d = D[static_cast<size_t>(i) * m + j];
                                    if (d < d_RR) { d_RR = d; wx = i; wy = j; }
                                }
                            }
                            double d_LR1 = D[static_cast<size_t>(ux) * m + wy];
                            double d_LR2 = D[static_cast<size_t>(wx) * m + uy];
                            if (d_LL + d_RR < d_LR1 + d_LR2) q_pass++;
                            q_total++;
                            sum_within += d_LL + d_RR;
                            sum_between += d_LR1 + d_LR2;
                        }
                    }
                    double q_frac = (q_total > 0) ? (static_cast<double>(q_pass) / q_total) : 0.0;
                    double req_q = both_span_root ? 0.68 : 0.78;
                    double req_sep = both_span_root ? 0.96 : 0.90;
                    if (q_frac < req_q || sum_within >= sum_between * req_sep) return false;

                    std::vector<uint32_t> L_mem, R_mem;
                    L_mem.reserve(L_idx.size());
                    R_mem.reserve(R_idx.size());
                    std::vector<uint8_t> in_sub(m, 0);
                    for (uint32_t idx : L_idx) { L_mem.push_back(members[idx]); in_sub[idx] = 1; }
                    for (uint32_t idx : R_idx) { R_mem.push_back(members[idx]); in_sub[idx] = 1; }

                    // If splitting at an internal spine node below RG.root (bypassing 1..k rogue leaves),
                    // attach each outside leaf to whichever of L or R it is closer to!
                    if (!is_root_node) {
                        for (uint32_t idx = 0; idx < m; ++idx) {
                            if (in_sub[idx]) continue;
                            double dl = 0.0, dr = 0.0;
                            for (uint32_t li : L_idx) dl += D[static_cast<size_t>(idx) * m + li];
                            for (uint32_t ri : R_idx) dr += D[static_cast<size_t>(idx) * m + ri];
                            dl /= static_cast<double>(L_idx.size());
                            dr /= static_cast<double>(R_idx.size());
                            if (dl <= dr) L_mem.push_back(members[idx]);
                            else R_mem.push_back(members[idx]);
                        }
                    }

                    std::sort(L_mem.begin(), L_mem.end());
                    std::sort(R_mem.begin(), R_mem.end());
                    self(self, L_mem, out_vec);
                    self(self, R_mem, out_vec);
                    return true;
                };

                // Traverse downward along the root-mapped spine (starting at RG.root)
                // so a single rogue leaf near the top cannot mask a major root duplication underneath!
                uint32_t cur_node = RG.root;
                bool did_split = false;
                while (cur_node >= RG.n_leaves && rec.node_map[cur_node] == sp_rooted.root) {
                    if (try_split_node(cur_node, cur_node == RG.root)) {
                        did_split = true;
                        break;
                    }
                    // Walk into the unique child still mapped to sp_rooted.root (if any)
                    uint32_t c1 = static_cast<uint32_t>(RG.left[cur_node]);
                    uint32_t c2 = static_cast<uint32_t>(RG.right[cur_node]);
                    bool m1 = (rec.node_map[c1] == sp_rooted.root);
                    bool m2 = (rec.node_map[c2] == sp_rooted.root);
                    if (m1 && !m2) cur_node = c1;
                    else if (m2 && !m1) cur_node = c2;
                    else break;
                }
                if (!did_split) {
                    out_vec.push_back(members);
                }
            };

            while (true) {
                uint32_t cid = next_c.fetch_add(1, std::memory_order_relaxed);
                if (cid >= orig_nc) break;
                if (clusters[cid].empty()) continue;
                split_rec(split_rec, clusters[cid], split_outputs[cid]);
            }
        };

        uint32_t nt = std::min<uint32_t>(std::max<uint32_t>(1, threads), std::max<uint32_t>(1, orig_nc));
        if (nt <= 1) split_worker();
        else {
            std::vector<std::thread> pool;
            for (uint32_t t = 0; t < nt; ++t) pool.emplace_back(split_worker);
            for (auto& w : pool) w.join();
        }
    }

    std::vector<std::vector<uint32_t>> refined_clusters;
    refined_clusters.reserve(orig_nc);
    for (uint32_t cid = 0; cid < orig_nc; ++cid) {
        for (auto& v : split_outputs[cid]) {
            refined_clusters.push_back(std::move(v));
        }
    }

    // Helper union-find for deterministic cluster merges
    const uint32_t nc = static_cast<uint32_t>(refined_clusters.size());
    std::vector<uint32_t> prot_to_cl(n_prot, 0);
    for (uint32_t c = 0; c < nc; ++c) {
        for (uint32_t u : refined_clusters[c]) prot_to_cl[u] = c;
    }

    // Track species membership bitset/vector per cluster
    std::vector<std::vector<uint32_t>> cl_species(nc);
    std::vector<uint32_t> cl_lca(nc, 0);
    for (uint32_t c = 0; c < nc; ++c) {
        auto& sv = cl_species[c];
        for (uint32_t u : refined_clusters[c]) sv.push_back(local_prot_sp[u]);
        std::sort(sv.begin(), sv.end());
        sv.erase(std::unique(sv.begin(), sv.end()), sv.end());
        uint32_t cur = sv[0];
        for (size_t i = 1; i < sv.size(); ++i) cur = reconciler.lca(cur, sv[i]);
        cl_lca[c] = cur;
    }

    auto has_species_overlap = [](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        size_t i = 0, j = 0;
        while (i < a.size() && j < b.size()) {
            if (a[i] == b[j]) return true;
            if (a[i] < b[j]) ++i;
            else ++j;
        }
        return false;
    };

    std::vector<uint32_t> uf(nc);
    std::iota(uf.begin(), uf.end(), 0);
    auto find_cl = [&](uint32_t x) {
        while (uf[x] != x) {
            uf[x] = uf[uf[x]];
            x = uf[x];
        }
        return x;
    };

    // 4. Complementary-Clade Speciation Merge (fixes divergent single-copy and dual-WGD families
    //    split across deep speciation nodes during graph partitioning):
    //    Merge disjoint-species clusters that are mutual best RBNH partners with consistent lengths.
    {
        struct LinkAgg {
            uint32_t cnt = 0;
            float sum_w = 0.0f;
            float sum_lr = 0.0f;
        };
        std::vector<std::unordered_map<uint32_t, LinkAgg>> cl_links(nc);
        for (uint32_t u = 0; u < n_prot; ++u) {
            uint32_t cu = prot_to_cl[u];
            uint32_t lu = ds.proteins[local_prot_to_global[u]].length;
            for (uint32_t v : norm.rbnh_adj[u]) {
                uint32_t cv = prot_to_cl[v];
                if (cu == cv) continue;
                // Require the RBNH edge itself to have survived into the normalized orthogroup graph
                // (prevents single random noise RBNHs between unrelated kingdom-specific families from merging!)
                bool in_graph = false;
                for (uint64_t ei = norm.graph.row_ptr[u]; ei < norm.graph.row_ptr[u + 1]; ++ei) {
                    if (norm.graph.edges[ei].to == v) { in_graph = true; break; }
                }
                if (!in_graph) continue;
                float w = 0.0f;
                for (const auto& h : norm.prot_hits[u]) {
                    if (h.target == v) { w = h.norm_sp; break; }
                }
                if (w <= 0.0f) continue;
                uint32_t lv = ds.proteins[local_prot_to_global[v]].length;
                float lr = detail::length_ratio(lu, lv);
                auto& agg = cl_links[cu][cv];
                agg.cnt++;
                agg.sum_w += w;
                agg.sum_lr += lr;
            }
        }

        // Find best external RBNH partner per cluster
        std::vector<uint32_t> best_partner(nc, UINT32_MAX);
        std::vector<float> best_partner_w(nc, 0.0f);
        for (uint32_t c = 0; c < nc; ++c) {
            float total_w = 0.0f;
            for (const auto& [nb, agg] : cl_links[c]) {
                total_w += agg.sum_w;
                if (agg.sum_w > best_partner_w[c] ||
                    (agg.sum_w == best_partner_w[c] && nb < best_partner[c])) {
                    best_partner_w[c] = agg.sum_w;
                    best_partner[c] = nb;
                }
            }
            // Require clear majority of external RBNH weight going to best_partner
            if (best_partner[c] != UINT32_MAX && best_partner_w[c] < 0.65f * total_w) {
                best_partner[c] = UINT32_MAX;
            }
        }

        struct CandMerge {
            uint32_t a;
            uint32_t b;
            float score;
        };
        std::vector<CandMerge> cands;
        for (uint32_t a = 0; a < nc; ++a) {
            uint32_t b = best_partner[a];
            if (b == UINT32_MAX || b <= a) continue;
            if (best_partner[b] != a) continue; // Must be cluster-level Reciprocal Best Match!
            const auto& agg = cl_links[a][b];
            float mean_lr = agg.sum_lr / std::max<uint32_t>(1, agg.cnt);
            if (mean_lr < 0.45f) continue; // Block chimeric domain merges
            // For larger disjoint clusters, require >= 2 graph-validated RBNH edges (guards against 1-edge random noise)
            uint32_t min_sz = static_cast<uint32_t>(std::min(refined_clusters[a].size(), refined_clusters[b].size()));
            uint32_t req_cnt = (min_sz >= 8) ? 2U : 1U;
            if (agg.cnt < req_cnt) continue;
            if (has_species_overlap(cl_species[a], cl_species[b])) continue;
            cands.push_back(CandMerge{a, b, agg.sum_w});
        }
        std::sort(cands.begin(), cands.end(), [](const CandMerge& x, const CandMerge& y) {
            if (x.score != y.score) return x.score > y.score;
            if (x.a != y.a) return x.a < y.a;
            return x.b < y.b;
        });

        for (const auto& cm : cands) {
            uint32_t ra = find_cl(cm.a);
            uint32_t rb = find_cl(cm.b);
            if (ra == rb) continue;
            if (has_species_overlap(cl_species[ra], cl_species[rb])) continue;
            if (ra > rb) std::swap(ra, rb);
            uf[rb] = ra;
            refined_clusters[ra].insert(refined_clusters[ra].end(),
                                        refined_clusters[rb].begin(), refined_clusters[rb].end());
            refined_clusters[rb].clear();
            cl_species[ra].insert(cl_species[ra].end(), cl_species[rb].begin(), cl_species[rb].end());
            std::sort(cl_species[ra].begin(), cl_species[ra].end());
            cl_species[ra].erase(std::unique(cl_species[ra].begin(), cl_species[ra].end()), cl_species[ra].end());
            cl_species[rb].clear();
            cl_lca[ra] = reconciler.lca(cl_lca[ra], cl_lca[rb]);
        }
    }

    // 5. Subclade Post-LCA In-Paralog Rescue (using NJ + DL zero-root-duplication verification)
    for (uint32_t c1 = 0; c1 < nc; ++c1) {
        if (find_cl(c1) != c1) continue;
        const auto& m1 = refined_clusters[c1];
        if (m1.empty() || m1.size() > 16) continue;
        if (cl_lca[c1] == sp_rooted.root) continue;

        std::unordered_map<uint32_t, std::pair<float, float>> votes; // cid -> (sum_w, sum_lr_w)
        uint32_t n_ext_hits = 0;
        for (uint32_t u : m1) {
            uint32_t su = local_prot_sp[u];
            uint32_t lu = ds.proteins[local_prot_to_global[u]].length;
            std::unordered_map<uint32_t, std::tuple<uint32_t, float, float>> best_sp;
            for (const auto& h : norm.prot_hits[u]) {
                uint32_t tc = find_cl(prot_to_cl[h.target]);
                if (tc == c1) continue;
                if (h.norm_sp < 0.22f) continue;
                float lr = detail::length_ratio(lu, ds.proteins[local_prot_to_global[h.target]].length);
                auto it = best_sp.find(h.target_sp);
                if (it == best_sp.end() || h.norm_sp > std::get<1>(it->second)) {
                    best_sp[h.target_sp] = {tc, h.norm_sp, lr};
                }
            }
            for (const auto& [tsp, tup] : best_sp) {
                if (tsp != su) {
                    auto& v = votes[std::get<0>(tup)];
                    v.first += std::get<1>(tup);
                    v.second += std::get<1>(tup) * std::get<2>(tup);
                    n_ext_hits++;
                }
            }
        }
        if (votes.empty() || n_ext_hits == 0) continue;

        uint32_t best_c2 = UINT32_MAX;
        float best_v = 0.0f, total_v = 0.0f, best_lr_w = 0.0f;
        for (const auto& [cid, pr] : votes) {
            total_v += pr.first;
            if (pr.first > best_v || (pr.first == best_v && cid < best_c2)) {
                best_v = pr.first;
                best_lr_w = pr.second;
                best_c2 = cid;
            }
        }
        if (best_c2 == UINT32_MAX || best_v < 0.72f * total_v) continue;
        // Guard against pulling unrelated orphan singletons into families via weak hits,
        // while still rescuing genuine truncated gene fragments (which have high self-coverage!).
        if (m1.size() == 1) {
            uint32_t u = m1[0];
            float self_u = static_cast<float>(ds.proteins[local_prot_to_global[u]].self_score);
            float max_self_cov = 0.0f;
            for (const auto& h : norm.prot_hits[u]) {
                if (find_cl(prot_to_cl[h.target]) != best_c2) continue;
                float self_t = static_cast<float>(ds.proteins[local_prot_to_global[h.target]].self_score);
                // raw_sw / self_u = score_ratio * sqrt(self_t / self_u)
                float cov_u = h.score_ratio * std::sqrt(self_t / std::max(1.0f, self_u));
                if (cov_u > max_self_cov) max_self_cov = cov_u;
            }
            float avg_norm = best_v / std::max<uint32_t>(1, n_ext_hits);
            if (avg_norm < 0.45f && max_self_cov < 0.35f) continue;
        }
        // Two-sided chimeric guard: block only when BOTH clusters have normal lengths (not truncated fragment)
        float mean_lr = best_lr_w / std::max(1e-6f, best_v);
        if (m1.size() >= 2 && mean_lr < 0.45f) continue;
        best_c2 = find_cl(best_c2);
        if (best_c2 == c1) continue;
        if (cl_lca[best_c2] != sp_rooted.root) continue;

        const auto& m2 = refined_clusters[best_c2];
        if (m1.size() + m2.size() > 128) continue;

        std::vector<uint32_t> combined;
        combined.reserve(m1.size() + m2.size());
        combined.insert(combined.end(), m2.begin(), m2.end());
        combined.insert(combined.end(), m1.begin(), m1.end());
        std::sort(combined.begin(), combined.end());

        auto D = phylo_detail::build_cluster_distance_matrix(ds, local_prot_to_global, norm.prot_hits, combined, main_scratch);
        UnrootedTree UG = phylo_detail::build_nj(static_cast<uint32_t>(combined.size()), D);
        std::vector<uint32_t> lsp(combined.size());
        for (size_t i = 0; i < combined.size(); ++i) lsp[i] = local_prot_sp[combined[i]];

        auto [ge, rec] = reconciler.best_dl_root(UG, lsp);
        // Verify C1 is NOT a partial-loss pre-LCA out-paralog (only block when >=3 species and non-accelerated!)
        bool looks_like_outpar = false;
        if (rec.root_dups == 0 && cl_species[c1].size() >= 3) {
            std::unordered_map<uint32_t, uint32_t> cpos;
            for (size_t i = 0; i < combined.size(); ++i) cpos[combined[i]] = static_cast<uint32_t>(i);
            uint8_t c1_basal = reconciler.basal_clade[local_prot_sp[m1[0]]];
            double s_same = 0.0, s_other = 0.0;
            uint32_t n_same = 0, n_other = 0;
            uint32_t cm = static_cast<uint32_t>(combined.size());
            for (uint32_t u : m1) {
                uint32_t iu = cpos[u];
                for (uint32_t v : m2) {
                    uint32_t iv = cpos[v];
                    double d = D[static_cast<size_t>(iu) * cm + iv];
                    if (reconciler.basal_clade[local_prot_sp[v]] == c1_basal) { s_same += d; n_same++; }
                    else { s_other += d; n_other++; }
                }
            }
            if (n_same > 0 && n_other > 0 && (s_same / n_same) >= 0.94 * (s_other / n_other)) {
                looks_like_outpar = true;
            }
        }
        if (rec.root_dups == 0 && !looks_like_outpar) {
            uf[c1] = best_c2;
            refined_clusters[best_c2] = std::move(combined);
            refined_clusters[c1].clear();
        }
    }

    std::vector<uint32_t> out_labels(n_prot, 0);
    uint32_t next_id = 0;
    for (uint32_t c = 0; c < nc; ++c) {
        if (refined_clusters[c].empty()) continue;
        for (uint32_t u : refined_clusters[c]) {
            out_labels[u] = next_id;
        }
        next_id++;
    }
    return out_labels;
}

} // namespace kladon
