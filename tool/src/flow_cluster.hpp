#pragma once

#include "types.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <thread>
#include <vector>

namespace kladon {

struct FlowClusterParams {
    float inflation = 1.5f;
    uint32_t max_iter = 60;
    uint32_t top_k = 80;
    float prune_eps = 1e-4f;
    float converge_eps = 1e-5f;
    uint32_t threads = 1;
};

namespace detail {

// Run deterministic sparse Markov flow clustering on a single connected component
// represented by local nodes [0 .. m - 1].
// Returns local cluster IDs [0 .. num_clusters - 1] for each local node.
inline std::vector<uint32_t> flow_cluster_component(
    uint32_t m,
    const std::vector<std::vector<WeightedEdge>>& adj,
    const FlowClusterParams& params
) {
    if (m == 0) return {};
    if (m == 1) return {0};
    if (m == 2) return {0, 0};

    struct Entry {
        uint32_t row;
        float val;
    };
    std::vector<std::vector<Entry>> cols(m);
    for (uint32_t j = 0; j < m; ++j) {
        float max_w = 0.0f;
        for (const auto& e : adj[j]) {
            if (e.weight > max_w) max_w = e.weight;
        }
        if (max_w <= 0.0f) max_w = 1.0f;
        auto& col = cols[j];
        col.reserve(adj[j].size() + 1);
        float sum = max_w;
        col.push_back(Entry{j, max_w}); // self-loop equal to max incident edge weight
        for (const auto& e : adj[j]) {
            col.push_back(Entry{e.to, e.weight});
            sum += e.weight;
        }
        float inv_sum = 1.0f / sum;
        for (auto& en : col) en.val *= inv_sum;
        std::sort(col.begin(), col.end(), [](const Entry& a, const Entry& b) {
            return a.row < b.row;
        });
    }

    std::vector<std::vector<Entry>> next_cols(m);
    std::vector<float> acc(m, 0.0f);
    std::vector<uint32_t> touched;
    touched.reserve(m);

    const float infl = params.inflation;
    const uint32_t top_k = params.top_k;
    const float prune_eps = params.prune_eps;

    for (uint32_t iter = 0; iter < params.max_iter; ++iter) {
        float max_chaos = 0.0f;

        for (uint32_t j = 0; j < m; ++j) {
            touched.clear();
            for (const auto& ej : cols[j]) {
                float w_kj = ej.val;
                for (const auto& ek : cols[ej.row]) {
                    if (acc[ek.row] == 0.0f) {
                        touched.push_back(ek.row);
                    }
                    acc[ek.row] += w_kj * ek.val;
                }
            }

            auto& out = next_cols[j];
            out.clear();
            out.reserve(std::min<size_t>(touched.size(), top_k));

            float sum_inf = 0.0f;
            for (uint32_t r : touched) {
                float v = acc[r];
                acc[r] = 0.0f;
                if (v >= prune_eps) {
                    float vi = std::pow(v, infl);
                    if (vi > 0.0f) {
                        out.push_back(Entry{r, vi});
                        sum_inf += vi;
                    }
                }
            }

            if (out.empty()) {
                out.push_back(Entry{j, 1.0f});
                continue;
            }

            if (out.size() > top_k) {
                std::nth_element(out.begin(), out.begin() + top_k, out.end(),
                                 [](const Entry& a, const Entry& b) {
                                     if (a.val != b.val) return a.val > b.val;
                                     return a.row < b.row;
                                 });
                out.resize(top_k);
                sum_inf = 0.0f;
                for (const auto& en : out) sum_inf += en.val;
            }

            float inv_s = 1.0f / std::max(1e-30f, sum_inf);
            float col_max = 0.0f;
            float col_ssq = 0.0f;
            for (auto& en : out) {
                en.val *= inv_s;
                if (en.val > col_max) col_max = en.val;
                col_ssq += en.val * en.val;
            }
            float chaos = col_max - col_ssq;
            if (chaos > max_chaos) max_chaos = chaos;

            std::sort(out.begin(), out.end(), [](const Entry& a, const Entry& b) {
                return a.row < b.row;
            });
        }

        cols.swap(next_cols);
        if (max_chaos < params.converge_eps) break;
    }

    // Interpret converged stochastic matrix deterministically into a strict partition
    std::vector<uint32_t> parent(m);
    std::iota(parent.begin(), parent.end(), 0);
    auto find_p = [&](uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto unite = [&](uint32_t a, uint32_t b) {
        a = find_p(a);
        b = find_p(b);
        if (a != b) {
            if (a < b) parent[b] = a;
            else parent[a] = b;
        }
    };

    for (uint32_t j = 0; j < m; ++j) {
        float col_max = 0.0f;
        uint32_t best_r = j;
        for (const auto& en : cols[j]) {
            if (en.val > col_max || (en.val == col_max && en.row < best_r)) {
                col_max = en.val;
                best_r = en.row;
            }
        }
        unite(j, best_r);
        float tie_thresh = 0.75f * col_max;
        for (const auto& en : cols[j]) {
            if (en.val >= tie_thresh) {
                unite(j, en.row);
            }
        }
    }

    std::vector<uint32_t> root_to_cid(m, UINT32_MAX);
    std::vector<uint32_t> labels(m, 0);
    uint32_t next_cid = 0;
    for (uint32_t i = 0; i < m; ++i) {
        uint32_t r = find_p(i);
        if (root_to_cid[r] == UINT32_MAX) {
            root_to_cid[r] = next_cid++;
        }
        labels[i] = root_to_cid[r];
    }
    return labels;
}

} // namespace detail

// Partition SparseGraph by finding connected components and running deterministic sparse
// Markov flow clustering on each component in parallel. Returns cluster ID per node [0 .. n-1].
inline std::vector<uint32_t> run_sparse_flow_cluster(const SparseGraph& g, const FlowClusterParams& params) {
    const uint32_t n = g.n;
    std::vector<uint32_t> comp_id(n, UINT32_MAX);
    std::vector<std::vector<uint32_t>> comps;

    std::vector<uint32_t> queue;
    queue.reserve(1024);

    for (uint32_t i = 0; i < n; ++i) {
        if (comp_id[i] != UINT32_MAX) continue;
        uint32_t cid = static_cast<uint32_t>(comps.size());
        queue.clear();
        queue.push_back(i);
        comp_id[i] = cid;
        size_t head = 0;
        while (head < queue.size()) {
            uint32_t u = queue[head++];
            for (uint64_t ei = g.row_ptr[u]; ei < g.row_ptr[u + 1]; ++ei) {
                uint32_t v = g.edges[ei].to;
                if (comp_id[v] == UINT32_MAX) {
                    comp_id[v] = cid;
                    queue.push_back(v);
                }
            }
        }
        std::sort(queue.begin(), queue.end());
        comps.push_back(queue);
    }

    const uint32_t num_comps = static_cast<uint32_t>(comps.size());
    std::vector<std::vector<uint32_t>> comp_labels(num_comps);

    std::vector<uint32_t> order(num_comps);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (comps[a].size() != comps[b].size()) return comps[a].size() > comps[b].size();
        return a < b;
    });

    std::atomic<uint32_t> next_idx{0};
    uint32_t threads = std::max<uint32_t>(1, params.threads);

    auto worker = [&]() {
        while (true) {
            uint32_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= num_comps) break;
            uint32_t cid = order[idx];
            const auto& nodes = comps[cid];
            uint32_t m = static_cast<uint32_t>(nodes.size());
            if (m <= 2) {
                comp_labels[cid].assign(m, 0);
                continue;
            }
            std::vector<std::vector<WeightedEdge>> adj(m);
            for (uint32_t li = 0; li < m; ++li) {
                uint32_t u = nodes[li];
                adj[li].reserve(static_cast<size_t>(g.row_ptr[u + 1] - g.row_ptr[u]));
                for (uint64_t ei = g.row_ptr[u]; ei < g.row_ptr[u + 1]; ++ei) {
                    uint32_t v = g.edges[ei].to;
                    auto it = std::lower_bound(nodes.begin(), nodes.end(), v);
                    uint32_t lj = static_cast<uint32_t>(it - nodes.begin());
                    adj[li].push_back(WeightedEdge{lj, g.edges[ei].weight});
                }
            }
            comp_labels[cid] = detail::flow_cluster_component(m, adj, params);
        }
    };

    if (threads <= 1 || num_comps <= 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        uint32_t nt = std::min(threads, num_comps);
        pool.reserve(nt);
        for (uint32_t t = 0; t < nt; ++t) pool.emplace_back(worker);
        for (auto& w : pool) w.join();
    }

    std::vector<uint32_t> global_labels(n, 0);
    uint32_t next_gid = 0;
    for (uint32_t cid = 0; cid < num_comps; ++cid) {
        const auto& nodes = comps[cid];
        const auto& loc = comp_labels[cid];
        uint32_t max_l = 0;
        for (uint32_t i = 0; i < nodes.size(); ++i) {
            global_labels[nodes[i]] = next_gid + loc[i];
            if (loc[i] > max_l) max_l = loc[i];
        }
        next_gid += max_l + 1;
    }
    return global_labels;
}

} // namespace kladon
