#pragma once

#include "blosum.hpp"
#include "flow_cluster.hpp"
#include "normalize.hpp"
#include "phylogeny.hpp"
#include "search.hpp"
#include "types.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <thread>
#include <unordered_map>
#include <vector>

namespace kladon {

namespace scale_detail {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

constexpr uint32_t SKETCH_K = 1024;

// Compute deterministic Bottom-K MinHash sketch of 12-letter spaced 6-mers per species
inline std::vector<std::vector<uint64_t>> compute_genome_sketches(
    const Dataset& ds,
    uint32_t threads
) {
    const uint32_t n_sp = ds.num_species();
    std::vector<std::vector<uint64_t>> sketches(n_sp);
    std::atomic<uint32_t> next_sp{0};

    auto worker = [&]() {
        const auto& shape = SEED_SHAPES[0];
        const int span = shape.span;
        std::vector<uint64_t> hashes;
        hashes.reserve(16384);

        while (true) {
            uint32_t sp = next_sp.fetch_add(1, std::memory_order_relaxed);
            if (sp >= n_sp) break;

            hashes.clear();
            uint32_t pb = ds.species_prot_begin[sp];
            uint32_t pe = ds.species_prot_end[sp];

            // Use a max-heap threshold to keep only small hashes in O(R) time and O(K) memory
            std::priority_queue<uint64_t> heap;
            uint64_t thresh = std::numeric_limits<uint64_t>::max();
            // Track small set of unique hashes in heap via dedup pass after collecting candidates
            // Collect up to 4*K smallest raw hashes then sort+unique to get exact bottom-K distinct hashes
            constexpr uint32_t CAP = SKETCH_K * 4;
            for (uint32_t pid = pb; pid < pe; ++pid) {
                const auto& pr = ds.proteins[pid];
                if (pr.length < static_cast<uint32_t>(span)) continue;
                const uint8_t* seq = ds.seq_data.data() + pr.seq_offset;
                uint32_t limit = pr.length - span + 1;
                for (uint32_t p = 0; p < limit; ++p) {
                    uint32_t key;
                    if (!detail::extract_seed_key6(seq, p, shape, key)) continue;
                    uint64_t h = splitmix64(static_cast<uint64_t>(key));
                    if (h < thresh) {
                        heap.push(h);
                        if (heap.size() > CAP) {
                            heap.pop();
                            thresh = heap.top();
                        }
                    }
                }
            }
            std::vector<uint64_t> sk;
            sk.reserve(heap.size());
            while (!heap.empty()) {
                sk.push_back(heap.top());
                heap.pop();
            }
            std::sort(sk.begin(), sk.end());
            sk.erase(std::unique(sk.begin(), sk.end()), sk.end());
            if (sk.size() > SKETCH_K) sk.resize(SKETCH_K);
            sketches[sp] = std::move(sk);
        }
    };

    uint32_t nt = std::min<uint32_t>(std::max<uint32_t>(1, threads), n_sp);
    if (nt <= 1) worker();
    else {
        std::vector<std::thread> pool;
        for (uint32_t t = 0; t < nt; ++t) pool.emplace_back(worker);
        for (auto& w : pool) w.join();
    }
    return sketches;
}

// Bottom-K MinHash Jaccard similarity between two sorted sketches
inline float sketch_jaccard(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    if (a.empty() || b.empty()) return 0.0f;
    size_t i = 0, j = 0;
    uint32_t inter = 0, uni = 0;
    while (uni < SKETCH_K && (i < a.size() || j < b.size())) {
        if (i < a.size() && (j >= b.size() || a[i] < b[j])) {
            ++i; ++uni;
        } else if (j < b.size() && (i >= a.size() || b[j] < a[i])) {
            ++j; ++uni;
        } else {
            ++i; ++j; ++inter; ++uni;
        }
    }
    return uni > 0 ? static_cast<float>(inter) / static_cast<float>(uni) : 0.0f;
}

// Greedy farthest-point diversity selection of core species from a candidate list
inline std::vector<uint32_t> select_diverse_species(
    const std::vector<uint32_t>& cand_species,
    const std::vector<uint64_t>& sp_res_count,
    const std::vector<std::vector<uint64_t>>& sketches,
    uint32_t min_core,
    uint32_t max_core,
    uint64_t res_budget
) {
    const size_t nc = cand_species.size();
    if (nc <= min_core) return cand_species;

    // Sort candidate sizes to compute 50th and 75th percentile completeness
    std::vector<uint64_t> sizes;
    sizes.reserve(nc);
    for (uint32_t s : cand_species) sizes.push_back(sp_res_count[s]);
    std::sort(sizes.begin(), sizes.end());
    uint64_t med_res = sizes[nc / 2];
    uint64_t target_seed_res = sizes[(nc * 3) / 4];

    std::vector<uint8_t> chosen(nc, 0);
    std::vector<float> max_sim(nc, -1.0f);
    std::vector<uint32_t> selected;
    selected.reserve(std::min<size_t>(nc, max_core));

    // Seed with a complete genome near the 75th percentile (avoids tiny fragmented genomes as seed)
    size_t best_first = 0;
    uint64_t best_diff = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < nc; ++i) {
        uint64_t r = sp_res_count[cand_species[i]];
        uint64_t d = (r > target_seed_res) ? (r - target_seed_res) : (target_seed_res - r);
        if (d < best_diff) {
            best_diff = d;
            best_first = i;
        }
    }

    uint64_t cur_res = 0;
    auto add_idx = [&](size_t idx) {
        chosen[idx] = 1;
        uint32_t sp = cand_species[idx];
        selected.push_back(sp);
        cur_res += sp_res_count[sp];
        for (size_t j = 0; j < nc; ++j) {
            if (chosen[j]) continue;
            float sim = sketch_jaccard(sketches[sp], sketches[cand_species[j]]);
            if (sim > max_sim[j]) max_sim[j] = sim;
        }
    };
    add_idx(best_first);

    while (selected.size() < max_core && selected.size() < nc) {
        // Check if any deeply divergent unsampled kingdom/domain remains (max_sim < 0.05)
        bool has_divergent_unsampled = false;
        for (size_t j = 0; j < nc; ++j) {
            if (!chosen[j] && max_sim[j] < 0.05f) {
                has_divergent_unsampled = true;
                break;
            }
        }
        if (selected.size() >= min_core && cur_res >= res_budget && !has_divergent_unsampled) break;

        // Prefer complete genomes when sampling within an already-represented clade (max_sim >= 0.15),
        // but NEVER block a deeply divergent lineage (e.g. prokaryotes in a mixed eukaryote/prokaryote panel)!
        bool prefer_complete = (selected.size() * 2 < max_core);
        size_t best_j = nc;
        float best_sim = 2.0f;

        for (int pass = 0; pass < 2; ++pass) {
            bool require_comp = (pass == 0 && prefer_complete);
            for (size_t j = 0; j < nc; ++j) {
                if (chosen[j]) continue;
                uint64_t r = sp_res_count[cand_species[j]];
                if (require_comp && max_sim[j] >= 0.15f && r * 3 < med_res) continue;
                bool allow_over_budget = (max_sim[j] < 0.05f && r * 2 <= res_budget);
                if (selected.size() >= min_core && cur_res + r > res_budget * 11 / 10 && !allow_over_budget) continue;
                if (max_sim[j] < best_sim - 1e-6f) {
                    best_sim = max_sim[j];
                    best_j = j;
                }
            }
            if (best_j < nc) break;
        }
        if (best_j >= nc) break;
        add_idx(best_j);
    }

    std::sort(selected.begin(), selected.end());
    return selected;
}

// Sparse memory-safe orthogrouping for residual rare accessory proteins (avoids N * S arrays!)
inline std::vector<uint32_t> cluster_residual_sparse(
    const Dataset& ds,
    const std::vector<uint32_t>& prot_ids,
    double avg_sp_res,
    uint32_t threads
) {
    const uint32_t n = static_cast<uint32_t>(prot_ids.size());
    std::vector<uint32_t> labels(n);
    std::iota(labels.begin(), labels.end(), 0);
    if (n <= 1) return labels;

    // Collect unique sequences present in prot_ids
    std::vector<uint32_t> uids;
    uids.reserve(n);
    for (uint32_t gp : prot_ids) uids.push_back(ds.proteins[gp].unique_id);
    std::sort(uids.begin(), uids.end());
    uids.erase(std::unique(uids.begin(), uids.end()), uids.end());

    SearchParams sp;
    sp.threads = threads;
    sp.avg_species_residues = avg_sp_res;
    sp.symmetric = true;
    auto uhits = run_homology_search(ds, uids, uids, sp);

    // Map global unique_id -> search index, and search index -> local prot indices
    std::unordered_map<uint32_t, uint32_t> u2s;
    u2s.reserve(uids.size() * 2);
    for (uint32_t i = 0; i < uids.size(); ++i) u2s[uids[i]] = i;

    std::vector<std::vector<uint32_t>> s2l(uids.size());
    std::vector<uint32_t> l2s(n);
    std::vector<float> self_pow(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t gp = prot_ids[i];
        uint32_t si = u2s[ds.proteins[gp].unique_id];
        l2s[i] = si;
        s2l[si].push_back(i);
        self_pow[i] = std::pow(std::max(1.0f, static_cast<float>(ds.proteins[gp].self_score)), 0.48f);
    }

    // Build sparse per-node best-hit-per-species map and length-normalized graph
    struct LiteHit {
        uint32_t target;
        uint32_t target_sp;
        float norm_len;
        float score_ratio;
    };
    std::vector<std::vector<LiteHit>> lhits(n);
    std::vector<std::unordered_map<uint32_t, std::pair<uint32_t, float>>> best_per_sp(n);

    for (uint32_t i = 0; i < n; ++i) {
        uint32_t gp = prot_ids[i];
        uint32_t qsp = ds.proteins[gp].species_id;
        uint32_t si = l2s[i];
        auto& dst = lhits[i];
        auto& bsp = best_per_sp[i];

        // Identical sequence matches
        const auto& same = s2l[si];
        if (same.size() > 1) {
            float self_bits = raw_to_bitscore(ds.proteins[gp].self_score);
            for (uint32_t j : same) {
                if (j == i) continue;
                uint32_t tsp = ds.proteins[prot_ids[j]].species_id;
                float nlen = self_bits / std::max(1e-6f, self_pow[i] * self_pow[j]);
                dst.push_back(LiteHit{j, tsp, nlen, 1.0f});
                if (tsp != qsp) {
                    auto it = bsp.find(tsp);
                    if (it == bsp.end() || nlen > it->second.second) bsp[tsp] = {j, nlen};
                }
            }
        }
        // Aligned hits
        for (const auto& h : uhits.hits[si]) {
            for (uint32_t j : s2l[h.target]) {
                if (j == i) continue;
                uint32_t tsp = ds.proteins[prot_ids[j]].species_id;
                float nlen = h.bitscore / std::max(1e-6f, self_pow[i] * self_pow[j]);
                dst.push_back(LiteHit{j, tsp, nlen, h.score_ratio});
                if (tsp != qsp) {
                    auto it = bsp.find(tsp);
                    if (it == bsp.end() || nlen > it->second.second) bsp[tsp] = {j, nlen};
                }
            }
        }
    }

    // Identify sparse RBNHs and build symmetric graph
    std::vector<float> min_rbnh(n, std::numeric_limits<float>::infinity());
    std::vector<uint32_t> rbnh_cnt(n, 0);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t qsp = ds.proteins[prot_ids[i]].species_id;
        std::vector<float> rscores;
        for (const auto& [tsp, pr] : best_per_sp[i]) {
            uint32_t tp = pr.first;
            auto it = best_per_sp[tp].find(qsp);
            if (it != best_per_sp[tp].end() &&
                (it->second.first == i || pr.second >= 0.995f * it->second.second)) {
                rscores.push_back(pr.second);
            }
        }
        if (!rscores.empty()) {
            std::sort(rscores.begin(), rscores.end());
            rbnh_cnt[i] = static_cast<uint32_t>(rscores.size());
            float med = rscores[rscores.size() / 2];
            min_rbnh[i] = (rscores.size() >= 4) ? std::max(rscores[0], 0.72f * med) : rscores[0];
        }
    }

    struct PairE { uint32_t a, b; float w; };
    std::vector<PairE> pe;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t qsp = ds.proteins[prot_ids[i]].species_id;
        uint32_t li = ds.proteins[prot_ids[i]].length;
        for (const auto& h : lhits[i]) {
            uint32_t j = h.target;
            float lr = detail::length_ratio(li, ds.proteins[prot_ids[j]].length);
            if (lr < 0.35f && h.score_ratio < 0.25f) continue;

            bool keep = false;
            if (rbnh_cnt[i] > 0) {
                if (h.norm_len >= min_rbnh[i] * 0.999f) keep = true;
                else if (h.target_sp != qsp) {
                    auto it1 = best_per_sp[i].find(h.target_sp);
                    auto it2 = best_per_sp[j].find(qsp);
                    if (it1 != best_per_sp[i].end() && it1->second.first == j &&
                        it2 != best_per_sp[j].end() && it2->second.first == i) {
                        keep = true;
                    }
                }
            } else if (h.target_sp == qsp && h.score_ratio >= 0.35f) {
                // Within-species paralogs for species-specific orphan families
                keep = true;
            }
            if (keep) {
                uint32_t a = std::min(i, j), b = std::max(i, j);
                pe.push_back(PairE{a, b, h.score_ratio});
            }
        }
    }

    std::sort(pe.begin(), pe.end(), [](const PairE& x, const PairE& y) {
        if (x.a != y.a) return x.a < y.a;
        if (x.b != y.b) return x.b < y.b;
        return x.w > y.w;
    });

    std::vector<uint32_t> deg(n, 0);
    std::vector<PairE> sym;
    sym.reserve(pe.size());
    for (size_t k = 0; k < pe.size(); ++k) {
        if (k > 0 && pe[k].a == pe[k - 1].a && pe[k].b == pe[k - 1].b) continue;
        sym.push_back(pe[k]);
        deg[pe[k].a]++;
        deg[pe[k].b]++;
    }

    SparseGraph g;
    g.n = n;
    g.row_ptr.resize(static_cast<size_t>(n) + 1, 0);
    for (uint32_t i = 0; i < n; ++i) g.row_ptr[i + 1] = g.row_ptr[i] + deg[i];
    g.edges.resize(g.row_ptr[n]);
    std::vector<uint64_t> cur = g.row_ptr;
    for (const auto& e : sym) {
        g.edges[cur[e.a]++] = WeightedEdge{e.b, e.w};
        g.edges[cur[e.b]++] = WeightedEdge{e.a, e.w};
    }
    for (uint32_t i = 0; i < n; ++i) {
        std::sort(g.edges.begin() + g.row_ptr[i], g.edges.begin() + g.row_ptr[i + 1],
                  [](const WeightedEdge& x, const WeightedEdge& y) { return x.to < y.to; });
    }

    FlowClusterParams fcp;
    fcp.inflation = 1.6f;
    fcp.threads = threads;
    return run_sparse_flow_cluster(g, fcp);
}

} // namespace scale_detail

// Full-precision pipeline on a subset of proteins & species (local all-vs-all -> norm -> flow cluster -> phylo)
inline std::pair<std::vector<uint32_t>, NormResult> run_full_orthogroup_pipeline(
    const Dataset& ds,
    const std::vector<uint32_t>& prot_ids,
    const std::vector<uint32_t>& prot_local_sp,
    uint32_t n_local_sp,
    double avg_sp_res,
    uint32_t threads
) {
    // Collect deduplicated unique sequence IDs present in prot_ids
    std::vector<uint32_t> uids;
    uids.reserve(prot_ids.size());
    for (uint32_t gp : prot_ids) uids.push_back(ds.proteins[gp].unique_id);
    std::sort(uids.begin(), uids.end());
    uids.erase(std::unique(uids.begin(), uids.end()), uids.end());

    SearchParams sp;
    sp.threads = threads;
    sp.avg_species_residues = avg_sp_res;
    sp.symmetric = true;
    auto uhits = run_homology_search(ds, uids, uids, sp);

    auto norm = normalize_and_build_graph(ds, prot_ids, prot_local_sp, n_local_sp, uids, uhits);

    FlowClusterParams fcp;
    fcp.inflation = 1.5f;
    fcp.threads = threads;
    auto flow_labels = run_sparse_flow_cluster(norm.graph, fcp);

    auto final_labels = refine_orthogroups_phylogenetically(
        ds, prot_ids, prot_local_sp, n_local_sp, norm, std::move(flow_labels), threads
    );
    return {std::move(final_labels), std::move(norm)};
}

// Main scalable entry point:
//   - Runs direct full all-vs-all when dataset fits compute/memory budget.
//   - Automatically engages iterative diverse core-panel + compressed representative
//     linear assignment + residual accessory clustering for hundreds of genomes or
//     massive proteome sets.
inline std::vector<uint32_t> infer_orthogroups_scalable(
    const Dataset& ds,
    uint32_t threads,
    uint32_t force_core_limit = 0 // 0 = automatic; >0 used for testing core-panel mode directly
) {
    const uint32_t n_prot = ds.num_proteins();
    const uint32_t n_sp = ds.num_species();
    const uint32_t n_uniq = ds.num_unique();

    double total_res = static_cast<double>(ds.seq_data.size());
    double avg_sp_res = total_res / std::max<double>(1.0, static_cast<double>(n_sp));

    uint64_t total_uniq_res = 0;
    for (uint32_t u = 0; u < n_uniq; ++u) total_uniq_res += ds.unique_seqs[u].length;

    constexpr uint32_t DIRECT_MAX_SPECIES = 48;
    constexpr uint64_t DIRECT_MAX_UNIQ_RES = 35000000ULL;

    bool use_scalable = (force_core_limit > 0 && n_sp > force_core_limit) ||
                        (n_sp > DIRECT_MAX_SPECIES) ||
                        (n_sp >= 16 && total_uniq_res > DIRECT_MAX_UNIQ_RES);

    if (!use_scalable) {
        std::vector<uint32_t> all_prots(n_prot);
        std::iota(all_prots.begin(), all_prots.end(), 0);
        std::vector<uint32_t> prot_sp(n_prot);
        for (uint32_t i = 0; i < n_prot; ++i) prot_sp[i] = ds.proteins[i].species_id;
        auto [labels, _norm] = run_full_orthogroup_pipeline(ds, all_prots, prot_sp, n_sp, avg_sp_res, threads);
        return labels;
    }

    // Scalable iterative core-panel + representative assignment architecture
    auto sketches = scale_detail::compute_genome_sketches(ds, threads);

    constexpr uint32_t UNASSIGNED = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> global_group(n_prot, UNASSIGNED);
    uint32_t next_global_gid = 0;

    // Track remaining unassigned proteins
    std::vector<uint32_t> remaining(n_prot);
    std::iota(remaining.begin(), remaining.end(), 0);

    const uint32_t max_core_sp = (force_core_limit > 0) ? force_core_limit : 36U;
    const uint32_t min_core_sp = (force_core_limit > 0) ? force_core_limit : 12U;
    constexpr uint64_t CORE_RES_BUDGET = 22000000ULL;
    constexpr int MAX_ROUNDS = 3;

    for (int round = 0; round < MAX_ROUNDS && !remaining.empty(); ++round) {
        // Count remaining proteins & residues per species
        std::vector<uint64_t> sp_rem_res(n_sp, 0);
        std::vector<uint32_t> sp_rem_cnt(n_sp, 0);
        std::vector<uint32_t> act_species;
        for (uint32_t gp : remaining) {
            uint32_t s = ds.proteins[gp].species_id;
            if (sp_rem_cnt[s] == 0) act_species.push_back(s);
            sp_rem_cnt[s]++;
            sp_rem_res[s] += ds.proteins[gp].length;
        }
        std::sort(act_species.begin(), act_species.end());

        uint64_t rem_uniq_res = 0;
        {
            std::vector<uint32_t> rem_uids;
            rem_uids.reserve(remaining.size());
            for (uint32_t gp : remaining) rem_uids.push_back(ds.proteins[gp].unique_id);
            std::sort(rem_uids.begin(), rem_uids.end());
            rem_uids.erase(std::unique(rem_uids.begin(), rem_uids.end()), rem_uids.end());
            for (uint32_t u : rem_uids) rem_uniq_res += ds.unique_seqs[u].length;
        }

        // Base case: remaining pool fits directly into full all-vs-all!
        if (round > 0 && act_species.size() <= DIRECT_MAX_SPECIES && rem_uniq_res <= DIRECT_MAX_UNIQ_RES) {
            std::vector<int32_t> sp_remap(n_sp, -1);
            for (uint32_t i = 0; i < act_species.size(); ++i) sp_remap[act_species[i]] = static_cast<int32_t>(i);
            std::vector<uint32_t> rem_lsp(remaining.size());
            for (size_t i = 0; i < remaining.size(); ++i) {
                rem_lsp[i] = static_cast<uint32_t>(sp_remap[ds.proteins[remaining[i]].species_id]);
            }
            auto [lab, _n] = run_full_orthogroup_pipeline(
                ds, remaining, rem_lsp, static_cast<uint32_t>(act_species.size()), avg_sp_res, threads
            );
            uint32_t max_l = 0;
            for (size_t i = 0; i < remaining.size(); ++i) {
                global_group[remaining[i]] = next_global_gid + lab[i];
                if (lab[i] > max_l) max_l = lab[i];
            }
            next_global_gid += max_l + 1;
            remaining.clear();
            break;
        }

        // If average remaining proteins per active species is very small (< 80), switch to sparse residual clustering
        if (round > 0 && remaining.size() < act_species.size() * 80ULL) {
            break;
        }

        // 1. Select maximally diverse core species for this round
        uint32_t r_max_core = (round == 0) ? max_core_sp : std::min<uint32_t>(max_core_sp, 28U);
        uint32_t r_min_core = std::min<uint32_t>(min_core_sp, static_cast<uint32_t>(act_species.size()));
        uint64_t r_budget = (round == 0) ? CORE_RES_BUDGET : (CORE_RES_BUDGET * 3 / 4);

        auto core_sp = scale_detail::select_diverse_species(
            act_species, sp_rem_res, sketches, r_min_core, r_max_core, r_budget
        );
        if (core_sp.empty()) break;

        std::vector<int32_t> sp_to_core(n_sp, -1);
        for (uint32_t i = 0; i < core_sp.size(); ++i) sp_to_core[core_sp[i]] = static_cast<int32_t>(i);

        std::vector<uint32_t> core_prots, core_lsp, non_core_prots;
        for (uint32_t gp : remaining) {
            int32_t ci = sp_to_core[ds.proteins[gp].species_id];
            if (ci >= 0) {
                core_prots.push_back(gp);
                core_lsp.push_back(static_cast<uint32_t>(ci));
            } else {
                non_core_prots.push_back(gp);
            }
        }

        // 2. Run full-precision orthogroup inference on core proteins
        auto [core_lab, core_norm] = run_full_orthogroup_pipeline(
            ds, core_prots, core_lsp, static_cast<uint32_t>(core_sp.size()), avg_sp_res, threads
        );

        uint32_t n_core_og = 0;
        for (uint32_t c : core_lab) n_core_og = std::max(n_core_og, c + 1);
        const uint32_t og_base = next_global_gid;
        next_global_gid += n_core_og;

        std::vector<std::vector<uint32_t>> og_local_members(n_core_og);
        for (uint32_t li = 0; li < core_prots.size(); ++li) {
            global_group[core_prots[li]] = og_base + core_lab[li];
            og_local_members[core_lab[li]].push_back(li);
        }

        if (non_core_prots.empty()) {
            remaining.clear();
            break;
        }

        // 3. Compress each core orthogroup to <= 4 diverse representative unique sequences
        //    and compute orthogroup crown stats (median length, internal min score_ratio, core species count).
        struct CoreRepInfo {
            uint32_t uid;
            uint32_t core_og;
            uint32_t core_sp_local;
        };
        std::vector<CoreRepInfo> reps;
        reps.reserve(n_core_og * 3);

        std::vector<uint32_t> og_med_len(n_core_og, 1);
        std::vector<float> og_min_ratio(n_core_og, 0.25f);
        std::vector<uint32_t> og_sp_cnt(n_core_og, 1);

        // Also map unique_id -> unique core_og for O(1) exact-sequence assignment
        std::unordered_map<uint32_t, uint32_t> exact_uid_to_og;
        exact_uid_to_og.reserve(core_prots.size() * 2);
        constexpr uint32_t AMBIG_OG = std::numeric_limits<uint32_t>::max();

        for (uint32_t c = 0; c < n_core_og; ++c) {
            const auto& mems = og_local_members[c];
            if (mems.empty()) continue;

            std::vector<uint32_t> lens;
            lens.reserve(mems.size());
            std::vector<uint32_t> sps;
            sps.reserve(mems.size());
            for (uint32_t li : mems) {
                uint32_t gp = core_prots[li];
                lens.push_back(ds.proteins[gp].length);
                sps.push_back(core_lsp[li]);
                uint32_t uid = ds.proteins[gp].unique_id;
                auto it = exact_uid_to_og.find(uid);
                if (it == exact_uid_to_og.end()) exact_uid_to_og[uid] = c;
                else if (it->second != c) it->second = AMBIG_OG;
            }
            std::sort(lens.begin(), lens.end());
            uint32_t med_len = lens[lens.size() / 2];
            og_med_len[c] = med_len;
            std::sort(sps.begin(), sps.end());
            sps.erase(std::unique(sps.begin(), sps.end()), sps.end());
            og_sp_cnt[c] = static_cast<uint32_t>(sps.size());

            // Compute internal cross-species 15th-percentile score_ratio (crown radius)
            if (mems.size() >= 2) {
                std::unordered_map<uint32_t, uint8_t> in_og;
                in_og.reserve(mems.size() * 2);
                for (uint32_t li : mems) in_og[li] = 1;
                std::vector<float> ratios;
                ratios.reserve(mems.size() * 4);
                for (uint32_t li : mems) {
                    uint32_t sp_i = core_lsp[li];
                    for (const auto& h : core_norm.prot_hits[li]) {
                        if (h.target_sp != sp_i && in_og.count(h.target)) {
                            ratios.push_back(h.score_ratio);
                        }
                    }
                }
                if (!ratios.empty()) {
                    std::sort(ratios.begin(), ratios.end());
                    og_min_ratio[c] = ratios[ratios.size() / 10];
                }
            }

            // Pick up to MAX_REPS diverse representatives covering the breadth of the orthogroup
            constexpr size_t MAX_REPS = 4;
            // Deduplicate members by unique_id (keeping first occurrence)
            std::vector<uint32_t> uniq_mems;
            {
                std::unordered_map<uint32_t, uint8_t> seen_u;
                for (uint32_t li : mems) {
                    uint32_t uid = ds.proteins[core_prots[li]].unique_id;
                    if (seen_u.emplace(uid, 1).second) uniq_mems.push_back(li);
                }
            }
            if (uniq_mems.size() <= MAX_REPS) {
                for (uint32_t li : uniq_mems) {
                    reps.push_back(CoreRepInfo{ds.proteins[core_prots[li]].unique_id, c, core_lsp[li]});
                }
            } else {
                // First rep: closest to median length
                size_t first_idx = 0;
                uint32_t best_ldiff = UINT32_MAX;
                for (size_t i = 0; i < uniq_mems.size(); ++i) {
                    uint32_t l = ds.proteins[core_prots[uniq_mems[i]]].length;
                    uint32_t d = (l > med_len) ? (l - med_len) : (med_len - l);
                    if (d < best_ldiff) { best_ldiff = d; first_idx = i; }
                }
                std::vector<uint8_t> picked(uniq_mems.size(), 0);
                std::vector<float> max_sim_to_picked(uniq_mems.size(), 0.0f);
                auto pick = [&](size_t idx) {
                    picked[idx] = 1;
                    uint32_t li = uniq_mems[idx];
                    reps.push_back(CoreRepInfo{ds.proteins[core_prots[li]].unique_id, c, core_lsp[li]});
                    // Update similarities using precomputed core_norm.prot_hits[li]
                    std::unordered_map<uint32_t, float> sim_map;
                    for (const auto& h : core_norm.prot_hits[li]) sim_map[h.target] = h.score_ratio;
                    for (size_t j = 0; j < uniq_mems.size(); ++j) {
                        if (picked[j]) continue;
                        auto it = sim_map.find(uniq_mems[j]);
                        float s = (it != sim_map.end()) ? it->second : 0.0f;
                        if (s > max_sim_to_picked[j]) max_sim_to_picked[j] = s;
                    }
                };
                pick(first_idx);
                for (size_t r = 1; r < MAX_REPS; ++r) {
                    size_t best_j = uniq_mems.size();
                    float min_s = 2.0f;
                    for (size_t j = 0; j < uniq_mems.size(); ++j) {
                        if (picked[j]) continue;
                        // Prefer reasonable length (>= 60% of median) when selecting representatives
                        uint32_t l = ds.proteins[core_prots[uniq_mems[j]]].length;
                        if (l * 5 < med_len * 3) continue;
                        if (max_sim_to_picked[j] < min_s - 1e-6f) {
                            min_s = max_sim_to_picked[j];
                            best_j = j;
                        }
                    }
                    if (best_j >= uniq_mems.size()) {
                        for (size_t j = 0; j < uniq_mems.size(); ++j) {
                            if (!picked[j] && max_sim_to_picked[j] < min_s - 1e-6f) {
                                min_s = max_sim_to_picked[j];
                                best_j = j;
                            }
                        }
                    }
                    if (best_j >= uniq_mems.size()) break;
                    pick(best_j);
                }
            }
        }

        // Deduplicate rep_uids (one uid could appear if identical across core OGs, rare)
        std::vector<uint32_t> rep_uids;
        std::vector<std::vector<uint32_t>> rep_uid_to_infos;
        {
            std::unordered_map<uint32_t, uint32_t> uid_pos;
            uid_pos.reserve(reps.size() * 2);
            for (uint32_t ri = 0; ri < reps.size(); ++ri) {
                auto [it, inserted] = uid_pos.emplace(reps[ri].uid, static_cast<uint32_t>(rep_uids.size()));
                if (inserted) {
                    rep_uids.push_back(reps[ri].uid);
                    rep_uid_to_infos.push_back({ri});
                } else {
                    rep_uid_to_infos[it->second].push_back(ri);
                }
            }
        }

        // 4. Asymmetric linear-time search of non-core unique sequences against compressed core reps
        std::vector<uint32_t> nc_uids;
        nc_uids.reserve(non_core_prots.size());
        for (uint32_t gp : non_core_prots) {
            uint32_t uid = ds.proteins[gp].unique_id;
            // Skip exact-match uids already uniquely assigned to a core orthogroup
            auto it = exact_uid_to_og.find(uid);
            if (it != exact_uid_to_og.end() && it->second != AMBIG_OG) continue;
            nc_uids.push_back(uid);
        }
        std::sort(nc_uids.begin(), nc_uids.end());
        nc_uids.erase(std::unique(nc_uids.begin(), nc_uids.end()), nc_uids.end());

        SearchParams asp;
        asp.threads = threads;
        asp.avg_species_residues = avg_sp_res;
        asp.max_hits_per_query = 64;
        asp.symmetric = false;
        auto nc_hits = run_homology_search(ds, nc_uids, rep_uids, asp);

        std::unordered_map<uint32_t, uint32_t> nc_uid_to_qidx;
        nc_uid_to_qidx.reserve(nc_uids.size() * 2);
        for (uint32_t i = 0; i < nc_uids.size(); ++i) nc_uid_to_qidx[nc_uids[i]] = i;

        // Group non-core proteins by species for calibrated per-genome assignment
        std::unordered_map<uint32_t, std::vector<uint32_t>> nc_by_sp;
        for (uint32_t gp : non_core_prots) {
            nc_by_sp[ds.proteins[gp].species_id].push_back(gp);
        }
        std::vector<uint32_t> nc_sp_list;
        nc_sp_list.reserve(nc_by_sp.size());
        for (const auto& [s, _] : nc_by_sp) nc_sp_list.push_back(s);
        std::sort(nc_sp_list.begin(), nc_sp_list.end());

        // Precompute log10_self for rep_uids
        std::vector<float> rep_log10_self(rep_uids.size());
        for (size_t i = 0; i < rep_uids.size(); ++i) {
            rep_log10_self[i] = std::log10(std::max(1.0f, static_cast<float>(ds.unique_seqs[rep_uids[i]].self_score)));
        }

        const uint32_t n_core_sp = static_cast<uint32_t>(core_sp.size());
        std::atomic<uint32_t> next_nc_sp{0};
        std::vector<std::vector<uint32_t>> sp_unassigned(nc_sp_list.size());

        auto assign_worker = [&]() {
            while (true) {
                uint32_t si = next_nc_sp.fetch_add(1, std::memory_order_relaxed);
                if (si >= nc_sp_list.size()) break;
                uint32_t sp = nc_sp_list[si];
                const auto& prots = nc_by_sp[sp];

                // Fit calibration curves (a, b) for genome `sp` against each core species (with pooled fallback!)
                std::vector<std::vector<std::pair<float, float>>> pts_per_csp(n_core_sp);
                std::vector<std::pair<float, float>> pts_all;
                pts_all.reserve(prots.size() * 2);

                for (uint32_t gp : prots) {
                    uint32_t uid = ds.proteins[gp].unique_id;
                    auto qit = nc_uid_to_qidx.find(uid);
                    if (qit == nc_uid_to_qidx.end()) continue;
                    const auto& hvec = nc_hits.hits[qit->second];
                    if (hvec.empty()) continue;
                    float log_sq = std::log10(std::max(1.0f, static_cast<float>(ds.proteins[gp].self_score)));
                    // Record best hit per core species (up to first 16 hits for speed)
                    uint32_t seen_mask_cnt = 0;
                    std::vector<uint8_t> seen_csp(n_core_sp, 0);
                    for (size_t hi = 0; hi < hvec.size() && seen_mask_cnt < 8; ++hi) {
                        const auto& h = hvec[hi];
                        float logP = log_sq + rep_log10_self[h.target];
                        float logB = std::log10(std::max(1.0f, h.bitscore));
                        if (hi == 0) pts_all.emplace_back(logP, logB);
                        for (uint32_t rinfo_idx : rep_uid_to_infos[h.target]) {
                            uint32_t csp = reps[rinfo_idx].core_sp_local;
                            if (!seen_csp[csp]) {
                                seen_csp[csp] = 1;
                                seen_mask_cnt++;
                                pts_per_csp[csp].emplace_back(logP, logB);
                            }
                        }
                    }
                }

                auto global_reg = detail::fit_species_pair_regression(pts_all);
                std::vector<detail::RegParams> csp_reg(n_core_sp, global_reg);
                for (uint32_t csp = 0; csp < n_core_sp; ++csp) {
                    if (pts_per_csp[csp].size() >= 25) {
                        auto r = detail::fit_species_pair_regression(pts_per_csp[csp]);
                        if (r.valid) csp_reg[csp] = r;
                    }
                }

                // Candidate assignments per protein in `prots`
                struct CandAssign {
                    uint32_t gp;
                    uint32_t core_og;
                    float norm_sp;
                    float score_ratio;
                    float self_cov;
                };
                std::vector<CandAssign> cands;
                cands.reserve(prots.size());
                std::unordered_map<uint32_t, float> best_og_norm_in_sp;

                for (uint32_t gp : prots) {
                    uint32_t uid = ds.proteins[gp].unique_id;
                    // Fast path: 100% exact sequence match to a unique core orthogroup
                    auto eit = exact_uid_to_og.find(uid);
                    if (eit != exact_uid_to_og.end() && eit->second != AMBIG_OG) {
                        uint32_t cog = eit->second;
                        cands.push_back(CandAssign{gp, cog, 1.5f, 1.0f, 1.0f});
                        auto& b = best_og_norm_in_sp[cog];
                        if (1.5f > b) b = 1.5f;
                        continue;
                    }

                    auto qit = nc_uid_to_qidx.find(uid);
                    if (qit == nc_uid_to_qidx.end() || nc_hits.hits[qit->second].empty()) {
                        sp_unassigned[si].push_back(gp);
                        continue;
                    }

                    const auto& pr = ds.proteins[gp];
                    float log_sq = std::log10(std::max(1.0f, static_cast<float>(pr.self_score)));

                    struct OgScore {
                        float best_norm = 0.0f;
                        float second_norm = 0.0f;
                        float best_ratio = 0.0f;
                        float best_self_cov = 0.0f;
                    };
                    std::unordered_map<uint32_t, OgScore> og_scores;

                    for (const auto& h : nc_hits.hits[qit->second]) {
                        float self_cov = static_cast<float>(h.raw_score) / std::max(1.0f, static_cast<float>(pr.self_score));
                        float logP = log_sq + rep_log10_self[h.target];

                        for (uint32_t rinfo_idx : rep_uid_to_infos[h.target]) {
                            const auto& ri = reps[rinfo_idx];
                            const auto& reg = csp_reg[ri.core_sp_local];
                            float expected = std::pow(10.0f, reg.intercept + reg.slope * logP);
                            float nsp = h.bitscore / std::max(1e-6f, expected);

                            auto& os = og_scores[ri.core_og];
                            if (nsp > os.best_norm) {
                                os.second_norm = os.best_norm;
                                os.best_norm = nsp;
                            } else if (nsp > os.second_norm) {
                                os.second_norm = nsp;
                            }
                            if (h.score_ratio > os.best_ratio) os.best_ratio = h.score_ratio;
                            if (self_cov > os.best_self_cov) os.best_self_cov = self_cov;
                        }
                    }

                    uint32_t best_og = UNASSIGNED;
                    float best_comb = -1.0f;
                    OgScore best_os{};
                    for (const auto& [cog, os] : og_scores) {
                        // Length-ratio soft preference (discourages chimeric short/long mismatch)
                        float lr = detail::length_ratio(pr.length, og_med_len[cog]);
                        float pen = (lr < 0.38f && os.best_self_cov < 0.45f) ? 0.45f : 1.0f;
                        float comb = (os.best_norm + 0.15f * os.second_norm) * pen;
                        if (comb > best_comb || (comb == best_comb && cog < best_og)) {
                            best_comb = comb;
                            best_og = cog;
                            best_os = os;
                        }
                    }

                    // Guard A & B: significance and chimeric rejection
                    bool accept = (best_og != UNASSIGNED);
                    if (accept) {
                        float lr = detail::length_ratio(pr.length, og_med_len[best_og]);
                        if (lr < 0.38f && best_os.best_self_cov < 0.45f) accept = false;
                        if (best_os.best_norm < 0.28f && best_os.best_ratio < 0.25f) accept = false;
                    }

                    if (accept) {
                        cands.push_back(CandAssign{gp, best_og, best_os.best_norm, best_os.best_ratio, best_os.best_self_cov});
                        auto& b = best_og_norm_in_sp[best_og];
                        if (best_os.best_norm > b) b = best_os.best_norm;
                    } else {
                        sp_unassigned[si].push_back(gp);
                    }
                }

                // Second pass per species: Guard C (Crown-Radius Displaced Out-Paralog Filter)
                for (const auto& c : cands) {
                    float sp_best = best_og_norm_in_sp[c.core_og];
                    bool displaced_outpar = (og_sp_cnt[c.core_og] >= 4) &&
                                            (c.norm_sp < 0.52f * sp_best) &&
                                            (c.score_ratio < 0.72f * og_min_ratio[c.core_og]);
                    if (displaced_outpar) {
                        sp_unassigned[si].push_back(c.gp);
                    } else {
                        global_group[c.gp] = og_base + c.core_og;
                    }
                }
            }
        };

        uint32_t nt = std::min<uint32_t>(std::max<uint32_t>(1, threads), static_cast<uint32_t>(nc_sp_list.size()));
        if (nt <= 1) assign_worker();
        else {
            std::vector<std::thread> pool;
            for (uint32_t t = 0; t < nt; ++t) pool.emplace_back(assign_worker);
            for (auto& w : pool) w.join();
        }

        // Gather remaining unassigned proteins deterministically
        size_t prev_rem = remaining.size();
        remaining.clear();
        for (size_t si = 0; si < sp_unassigned.size(); ++si) {
            remaining.insert(remaining.end(), sp_unassigned[si].begin(), sp_unassigned[si].end());
        }
        std::sort(remaining.begin(), remaining.end());

        // Stop iterative rounds if progress is small (<10% assigned beyond core) and move to sparse residual
        if (round >= 1 && remaining.size() * 10 >= prev_rem * 9) {
            break;
        }
    }

    // 5. Sparse residual clustering for any remaining rare accessory genes & singletons
    if (!remaining.empty()) {
        auto res_lab = scale_detail::cluster_residual_sparse(ds, remaining, avg_sp_res, threads);
        uint32_t max_l = 0;
        for (size_t i = 0; i < remaining.size(); ++i) {
            global_group[remaining[i]] = next_global_gid + res_lab[i];
            if (res_lab[i] > max_l) max_l = res_lab[i];
        }
        next_global_gid += max_l + 1;
    }

    // Safety guarantee: every protein has a valid group ID
    for (uint32_t i = 0; i < n_prot; ++i) {
        if (global_group[i] == UNASSIGNED) {
            global_group[i] = next_global_gid++;
        }
    }

    return global_group;
}

} // namespace kladon
