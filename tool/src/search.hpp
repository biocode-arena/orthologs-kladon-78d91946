#pragma once

#include "aligner.hpp"
#include "blosum.hpp"
#include "types.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

namespace kladon {

struct SearchParams {
    uint32_t threads = 1;
    uint32_t max_candidates_per_chunk = 1536;
    uint32_t max_hits_per_query = 512;
    double evalue_per_species = 2e-2;
    double avg_species_residues = 1e6;
    bool symmetric = true;
};

struct UniqueHitList {
    std::vector<std::vector<AlignmentHit>> hits;
};

namespace detail {

struct SeedIndexChunk {
    bool use_w7 = false;
    bool large_db = false;
    int num_shapes = 0;
    uint32_t hash_bits = 22;
    uint32_t hash_mask = (1U << 22) - 1;
    std::vector<uint32_t> offsets[NUM_SEED7_SHAPES];
    // For w6: (local_tid << 20) | (pos & 0xFFFFF)
    // For w7: (tag << 56) | (local_tid << 20) | (pos & 0xFFFFF)
    //   Note: 12^7 < 2^26, hash_bits in {21, 23}, so tag fits in <= 5 bits!
    std::vector<uint64_t> postings[NUM_SEED7_SHAPES];
};

inline bool extract_seed_key6(
    const uint8_t* seq, uint32_t pos,
    const SeedShape& shape,
    uint32_t& out_key
) {
    uint32_t key = 0;
    int masked_cnt = 0;
    for (int k = 0; k < SEED_WEIGHT; ++k) {
        uint8_t raw = seq[pos + shape.offsets[k]];
        if (raw & 0x80) {
            if (++masked_cnt > 2) return false;
        }
        uint8_t red = AA_TO_RED[raw & 0x1F];
        if (red == 255) return false;
        key = key * REDUCED_ALPHA_SIZE + red;
    }
    out_key = key;
    return true;
}

inline bool extract_seed_key7(
    const uint8_t* seq, uint32_t pos,
    const SeedShape7& shape,
    uint32_t& out_key
) {
    uint32_t key = 0;
    int masked_cnt = 0;
    for (int k = 0; k < SEED7_WEIGHT; ++k) {
        uint8_t raw = seq[pos + shape.offsets[k]];
        if (raw & 0x80) {
            if (++masked_cnt > 2) return false;
        }
        uint8_t red = AA_TO_RED[raw & 0x1F];
        if (red == 255) return false;
        key = key * REDUCED_ALPHA_SIZE + red;
    }
    out_key = key;
    return true;
}

inline SeedIndexChunk build_chunk_index(
    const Dataset& ds,
    const std::vector<uint32_t>& db_uids,
    uint32_t chunk_begin,
    uint32_t chunk_end,
    uint32_t threads
) {
    SeedIndexChunk idx;
    uint32_t n_local = chunk_end - chunk_begin;
    uint64_t total_res = 0;
    for (uint32_t l = 0; l < n_local; ++l) {
        total_res += ds.unique_seqs[db_uids[chunk_begin + l]].length;
    }

    // Automatically select high-selectivity weight-7 spaced seeds (5 shapes) for medium/large DBs
    // and ultra-sensitive weight-6 (4 shapes) for small panels (< 600K residues)
    idx.use_w7 = (total_res >= 600000ULL);
    idx.large_db = (total_res >= 4000000ULL);
    idx.num_shapes = idx.use_w7 ? NUM_SEED7_SHAPES : NUM_SEED_SHAPES;
    idx.hash_bits = idx.large_db ? 23U : 21U;
    idx.hash_mask = (1U << idx.hash_bits) - 1U;
    const uint32_t num_buckets = idx.use_w7 ? (1U << idx.hash_bits) : SEED_BUCKETS;
    const uint32_t max_bucket = idx.use_w7
        ? ((total_res <= 10000000ULL) ? 2048U : 1024U)
        : 4096U;

    auto build_shape = [&](int s) {
        std::vector<uint32_t> counts(num_buckets, 0);
        const int span = idx.use_w7 ? SEED7_SHAPES[s].span : SEED_SHAPES[s].span;
        const uint32_t hmask = idx.hash_mask;
        const uint32_t hbits = idx.hash_bits;

        for (uint32_t l = 0; l < n_local; ++l) {
            const auto& u = ds.unique_seqs[db_uids[chunk_begin + l]];
            if (u.length < static_cast<uint32_t>(span)) continue;
            const uint8_t* seq = ds.seq_data.data() + u.seq_offset;
            uint32_t limit = std::min<uint32_t>(u.length - span + 1, 1000000U);
            if (idx.use_w7) {
                const auto& sh = SEED7_SHAPES[s];
                for (uint32_t p = 0; p < limit; ++p) {
                    uint32_t key;
                    if (extract_seed_key7(seq, p, sh, key)) {
                        counts[key & hmask]++;
                    }
                }
            } else {
                const auto& sh = SEED_SHAPES[s];
                for (uint32_t p = 0; p < limit; ++p) {
                    uint32_t key;
                    if (extract_seed_key6(seq, p, sh, key)) {
                        counts[key]++;
                    }
                }
            }
        }

        std::vector<uint32_t> off(num_buckets + 1, 0);
        uint64_t total_postings = 0;
        for (uint32_t b = 0; b < num_buckets; ++b) {
            off[b] = static_cast<uint32_t>(total_postings);
            uint32_t c = counts[b];
            total_postings += (c > max_bucket) ? max_bucket : c;
        }
        off[num_buckets] = static_cast<uint32_t>(total_postings);

        std::vector<uint64_t> posts(total_postings);
        std::vector<uint32_t> cursor = off;

        for (uint32_t l = 0; l < n_local; ++l) {
            const auto& u = ds.unique_seqs[db_uids[chunk_begin + l]];
            if (u.length < static_cast<uint32_t>(span)) continue;
            const uint8_t* seq = ds.seq_data.data() + u.seq_offset;
            uint32_t limit = std::min<uint32_t>(u.length - span + 1, 1000000U);
            uint64_t tid_shifted = static_cast<uint64_t>(l) << 20;

            if (idx.use_w7) {
                const auto& sh = SEED7_SHAPES[s];
                for (uint32_t p = 0; p < limit; ++p) {
                    uint32_t key;
                    if (extract_seed_key7(seq, p, sh, key)) {
                        uint32_t b = key & hmask;
                        uint64_t tag = static_cast<uint64_t>(key >> hbits) << 56;
                        uint32_t c = counts[b];
                        if (c <= max_bucket) {
                            posts[cursor[b]++] = tag | tid_shifted | static_cast<uint64_t>(p);
                        } else if (cursor[b] < off[b + 1]) {
                            uint32_t st = (c + max_bucket - 1) / max_bucket;
                            uint32_t h = (l * 2654435761U) ^ (p * 2246822519U);
                            if ((h % st) == 0) {
                                posts[cursor[b]++] = tag | tid_shifted | static_cast<uint64_t>(p);
                            }
                        }
                    }
                }
            } else {
                const auto& sh = SEED_SHAPES[s];
                for (uint32_t p = 0; p < limit; ++p) {
                    uint32_t key;
                    if (extract_seed_key6(seq, p, sh, key)) {
                        uint32_t c = counts[key];
                        if (c <= max_bucket) {
                            posts[cursor[key]++] = tid_shifted | static_cast<uint64_t>(p);
                        } else if (cursor[key] < off[key + 1]) {
                            uint32_t st = (c + max_bucket - 1) / max_bucket;
                            uint32_t h = (l * 2654435761U) ^ (p * 2246822519U);
                            if ((h % st) == 0) {
                                posts[cursor[key]++] = tid_shifted | static_cast<uint64_t>(p);
                            }
                        }
                    }
                }
            }
        }

        bool need_compact = false;
        for (uint32_t b = 0; b < num_buckets; ++b) {
            if (cursor[b] < off[b + 1]) {
                need_compact = true;
                break;
            }
        }
        if (need_compact) {
            std::vector<uint64_t> compact_posts;
            compact_posts.reserve(total_postings);
            std::vector<uint32_t> new_off(num_buckets + 1, 0);
            for (uint32_t b = 0; b < num_buckets; ++b) {
                new_off[b] = static_cast<uint32_t>(compact_posts.size());
                compact_posts.insert(compact_posts.end(),
                                     posts.begin() + off[b],
                                     posts.begin() + cursor[b]);
            }
            new_off[num_buckets] = static_cast<uint32_t>(compact_posts.size());
            off.swap(new_off);
            posts.swap(compact_posts);
        }

        idx.offsets[s] = std::move(off);
        idx.postings[s] = std::move(posts);
    };

    uint32_t nt = std::min<uint32_t>(threads, static_cast<uint32_t>(idx.num_shapes));
    if (nt <= 1) {
        for (int s = 0; s < idx.num_shapes; ++s) build_shape(s);
    } else {
        std::vector<std::thread> workers;
        for (int s = 0; s < idx.num_shapes; ++s) {
            workers.emplace_back(build_shape, s);
        }
        for (auto& w : workers) w.join();
    }
    return idx;
}

} // namespace detail

inline UniqueHitList run_homology_search(
    const Dataset& ds,
    const std::vector<uint32_t>& query_uids,
    const std::vector<uint32_t>& db_uids,
    const SearchParams& params
) {
    const uint32_t nq = static_cast<uint32_t>(query_uids.size());
    const uint32_t ndb = static_cast<uint32_t>(db_uids.size());
    UniqueHitList result;
    result.hits.resize(nq);
    if (nq == 0 || ndb == 0) return result;

    const uint32_t threads = std::max<uint32_t>(1, params.threads);
    const double log2_nsp = std::log2(std::max(1000.0, params.avg_species_residues));
    const double e_penalty = -std::log2(std::max(1e-12, params.evalue_per_species));

    std::vector<float> log_qlen(nq);
    for (uint32_t i = 0; i < nq; ++i) {
        log_qlen[i] = std::log(std::max(1.0f, static_cast<float>(ds.unique_seqs[query_uids[i]].length)));
    }
    std::vector<float> log_dblen(ndb);
    for (uint32_t i = 0; i < ndb; ++i) {
        log_dblen[i] = std::log(std::max(1.0f, static_cast<float>(ds.unique_seqs[db_uids[i]].length)));
    }
    constexpr float LN_KU = -2.0099155f;

    constexpr uint64_t CHUNK_MAX_RES = 20000000ULL;
    constexpr uint32_t CHUNK_MAX_SEQS = 500000U;
    std::vector<std::pair<uint32_t, uint32_t>> chunks;
    {
        uint32_t cur = 0;
        while (cur < ndb) {
            uint64_t res = 0;
            uint32_t end = cur;
            while (end < ndb && (end - cur) < CHUNK_MAX_SEQS) {
                uint32_t l = ds.unique_seqs[db_uids[end]].length;
                if (end > cur && res + l > CHUNK_MAX_RES) break;
                res += l;
                ++end;
            }
            chunks.emplace_back(cur, end);
            cur = end;
        }
    }

    struct Cand {
        uint32_t db_idx;
        int32_t ungapped;
        int32_t diag;
        int32_t qpos;
    };

    for (const auto& [chunk_beg, chunk_end] : chunks) {
        auto idx = detail::build_chunk_index(ds, db_uids, chunk_beg, chunk_end, threads);

        std::atomic<uint32_t> next_q{0};
        constexpr uint32_t BATCH_Q = 32;

        auto worker_fn = [&]() {
            constexpr uint32_t DIAG_HT_SIZE = 4096;
            constexpr uint32_t DIAG_HT_MASK = DIAG_HT_SIZE - 1;
            std::vector<uint64_t> diag_key(DIAG_HT_SIZE, 0);
            std::vector<uint32_t> diag_stamp(DIAG_HT_SIZE, 0);
            uint32_t stamp = 1;

            std::vector<Cand> raw_cands;
            raw_cands.reserve(1024);
            std::vector<Cand> dedup_cands;
            dedup_cands.reserve(512);

            std::vector<Cand> short_cands;
            std::vector<Cand> long_cands;
            SwScratch sw_scratch;

            while (true) {
                uint32_t q_start = next_q.fetch_add(BATCH_Q, std::memory_order_relaxed);
                if (q_start >= nq) break;
                uint32_t q_stop = std::min(nq, q_start + BATCH_Q);

                for (uint32_t qi = q_start; qi < q_stop; ++qi) {
                    if (params.symmetric && qi >= chunk_end - 1) {
                        continue;
                    }
                    const auto& qu = ds.unique_seqs[query_uids[qi]];
                    const int32_t lq = static_cast<int32_t>(qu.length);
                    if (lq < 8) continue;
                    const uint8_t* qseq = ds.seq_data.data() + qu.seq_offset;
                    const float lql = log_qlen[qi];

                    raw_cands.clear();
                    if (++stamp == 0) {
                        std::fill(diag_stamp.begin(), diag_stamp.end(), 0);
                        stamp = 1;
                    }

                    // Helper to evaluate a seed hit with fast seed-span + 15-aa centered quick-reject
                    // and single-pass outward ungapped extension!
                    const bool use_flank_reject = idx.large_db && (qu.self_score >= 240);
                    auto eval_seed_hit = [&](uint32_t local_tid, int32_t qp, int32_t tp, int span, int min_win) {
                        uint32_t db_idx = chunk_beg + local_tid;
                        if (params.symmetric) {
                            if (db_idx <= qi) return;
                        } else {
                            if (db_uids[db_idx] == query_uids[qi]) return;
                        }

                        const auto& tu = ds.unique_seqs[db_uids[db_idx]];
                        const int32_t lt = static_cast<int32_t>(tu.length);
                        const uint8_t* tseq = ds.seq_data.data() + tu.seq_offset;
                        const uint8_t* qwin = qseq + qp;
                        const uint8_t* twin = tseq + tp;
                        int32_t wscore = 0;
                        for (int k = 0; k < span; ++k) {
                            uint8_t qr = qwin[k];
                            uint8_t tr = twin[k];
                            int32_t sc = BLOSUM62[qr & 0x1F][tr & 0x1F];
                            if (((qr & tr) & 0x80) && sc > 0) sc = 0;
                            wscore += sc;
                        }
                        if (wscore < min_win) return;

                        // On large DBs, add 4 flanking residues (2 left + 2 right = 15-aa window)
                        // to slash random reduced-alphabet collisions before ungapped extension!
                        if (use_flank_reject && tu.self_score >= 240 &&
                            qp >= 2 && tp >= 2 && qp + span + 2 <= lq && tp + span + 2 <= lt) {
                            int32_t flank = wscore;
                            for (int d : {-2, -1, span, span + 1}) {
                                uint8_t qr = qwin[d];
                                uint8_t tr = twin[d];
                                int32_t sc = BLOSUM62[qr & 0x1F][tr & 0x1F];
                                if (((qr & tr) & 0x80) && sc > 0) sc = 0;
                                flank += sc;
                            }
                            if (flank < 18) return;
                        }

                        int32_t diag = qp - tp;
                        uint64_t dkey = (static_cast<uint64_t>(local_tid) << 24) |
                                        (static_cast<uint64_t>(diag + 2000000) & 0xFFFFFFULL);
                        uint32_t h = static_cast<uint32_t>((dkey * 11400714819323198485ULL) >> 52) & DIAG_HT_MASK;
                        if (diag_stamp[h] == stamp && diag_key[h] == dkey) {
                            return;
                        }
                        diag_stamp[h] = stamp;
                        diag_key[h] = dkey;

                        int32_t u_score = ungapped_extend_around_seed(
                            qseq, lq, tseq, lt, qp, tp, span, wscore, 18
                        );
                        int32_t min_self = std::min(qu.self_score, tu.self_score);
                        int32_t u_thresh;
                        int32_t u_2hit;
                        if (min_self < 240) {
                            u_thresh = std::max<int32_t>(20, min_self / 6);
                            u_2hit = std::max<int32_t>(18, u_thresh - 8);
                        } else {
                            float ka_bg = 3.15f * (LN_KU + lql + log_dblen[db_idx]);
                            u_thresh = std::clamp(static_cast<int32_t>(ka_bg + 10.5f), 28, 56);
                            u_2hit = std::max<int32_t>(25, u_thresh - 14);
                        }
                        if (u_score >= u_2hit) {
                            raw_cands.push_back(Cand{db_idx, u_score, diag, qp});
                        }
                    };

                    if (idx.use_w7) {
                        const uint32_t hmask = idx.hash_mask;
                        const uint32_t hbits = idx.hash_bits;
                        for (int s = 0; s < NUM_SEED7_SHAPES; ++s) {
                            const auto& shape = SEED7_SHAPES[s];
                            const int span = shape.span;
                            if (lq < span) continue;
                            const auto& offsets = idx.offsets[s];
                            const auto& postings = idx.postings[s];
                            int32_t limit = lq - span + 1;
                            int min_win = (qu.self_score < 240) ? 13 : 15;

                            for (int32_t qp = 0; qp < limit; ++qp) {
                                uint32_t key;
                                if (!detail::extract_seed_key7(qseq, static_cast<uint32_t>(qp), shape, key)) continue;
                                uint32_t b = key & hmask;
                                uint64_t tag = static_cast<uint64_t>(key >> hbits);
                                uint32_t pb = offsets[b];
                                uint32_t pe = offsets[b + 1];
                                for (uint32_t pi = pb; pi < pe; ++pi) {
                                    uint64_t post = postings[pi];
                                    if ((post >> 56) != tag) continue;
                                    uint32_t local_tid = static_cast<uint32_t>((post >> 20) & 0xFFFFFULL);
                                    int32_t tp = static_cast<int32_t>(post & 0xFFFFFU);
                                    eval_seed_hit(local_tid, qp, tp, span, min_win);
                                }
                            }
                        }
                    } else {
                        for (int s = 0; s < NUM_SEED_SHAPES; ++s) {
                            const auto& shape = SEED_SHAPES[s];
                            const int span = shape.span;
                            if (lq < span) continue;
                            const auto& offsets = idx.offsets[s];
                            const auto& postings = idx.postings[s];
                            int32_t limit = lq - span + 1;
                            int min_win = (qu.self_score < 240) ? 12 : 14;

                            for (int32_t qp = 0; qp < limit; ++qp) {
                                uint32_t key;
                                if (!detail::extract_seed_key6(qseq, static_cast<uint32_t>(qp), shape, key)) continue;
                                uint32_t pb = offsets[key];
                                uint32_t pe = offsets[key + 1];
                                for (uint32_t pi = pb; pi < pe; ++pi) {
                                    uint64_t post = postings[pi];
                                    uint32_t local_tid = static_cast<uint32_t>(post >> 20);
                                    int32_t tp = static_cast<int32_t>(post & 0xFFFFFU);
                                    eval_seed_hit(local_tid, qp, tp, span, min_win);
                                }
                            }
                        }
                    }

                    if (raw_cands.empty()) continue;

                    // 2. Group by db_idx and apply Karlin-Altschul 1-hit OR non-overlapping 2-hit filter
                    std::sort(raw_cands.begin(), raw_cands.end(), [](const Cand& a, const Cand& b) {
                        if (a.db_idx != b.db_idx) return a.db_idx < b.db_idx;
                        return a.ungapped > b.ungapped;
                    });
                    dedup_cands.clear();
                    size_t ri = 0;
                    while (ri < raw_cands.size()) {
                        uint32_t db_idx = raw_cands[ri].db_idx;
                        size_t rj = ri + 1;
                        while (rj < raw_cands.size() && raw_cands[rj].db_idx == db_idx) ++rj;

                        const auto& tu = ds.unique_seqs[db_uids[db_idx]];
                        int32_t min_self = std::min(qu.self_score, tu.self_score);
                        int32_t u_thresh;
                        if (min_self < 240) {
                            u_thresh = std::max<int32_t>(20, min_self / 6);
                        } else {
                            float ka_bg = 3.15f * (LN_KU + lql + log_dblen[db_idx]);
                            u_thresh = std::clamp(static_cast<int32_t>(ka_bg + 10.5f), 28, 56);
                        }

                        int32_t best_u = raw_cands[ri].ungapped;
                        int32_t best_d = raw_cands[ri].diag;
                        int32_t best_qp = raw_cands[ri].qpos;
                        bool pass = (best_u >= u_thresh);
                        if (!pass && (rj - ri) >= 2) {
                            for (size_t a = ri + 1; a < rj; ++a) {
                                if (std::abs(raw_cands[a].qpos - best_qp) >= 12 &&
                                    std::abs(raw_cands[a].diag - best_d) <= 36 &&
                                    best_u + raw_cands[a].ungapped >= u_thresh + 17) {
                                    pass = true;
                                    break;
                                }
                            }
                        }
                        if (pass) {
                            dedup_cands.push_back(raw_cands[ri]);
                        }
                        ri = rj;
                    }

                    if (dedup_cands.empty()) continue;

                    if (dedup_cands.size() > params.max_candidates_per_chunk) {
                        std::nth_element(
                            dedup_cands.begin(),
                            dedup_cands.begin() + params.max_candidates_per_chunk,
                            dedup_cands.end(),
                            [](const Cand& a, const Cand& b) {
                                if (a.ungapped != b.ungapped) return a.ungapped > b.ungapped;
                                return a.db_idx < b.db_idx;
                            }
                        );
                        dedup_cands.resize(params.max_candidates_per_chunk);
                    }

                    short_cands.clear();
                    long_cands.clear();
                    for (const auto& c : dedup_cands) {
                        uint32_t lt = ds.unique_seqs[db_uids[c.db_idx]].length;
                        if (lq <= 1024 && lt <= 1024) short_cands.push_back(c);
                        else long_cands.push_back(c);
                    }

                    auto record_if_pass = [&](uint32_t db_idx, int32_t raw_sw) {
                        if (raw_sw <= 0) return;
                        const auto& tu = ds.unique_seqs[db_uids[db_idx]];
                        float bits = raw_to_bitscore(raw_sw);
                        double geom_len = std::sqrt(static_cast<double>(lq) * static_cast<double>(tu.length));
                        float min_bits = static_cast<float>(std::log2(std::max(1.0, geom_len)) + log2_nsp + e_penalty);
                        min_bits = std::clamp(min_bits, 25.0f, 39.0f);
                        float denom = std::sqrt(static_cast<float>(qu.self_score) * static_cast<float>(tu.self_score));
                        float ratio = static_cast<float>(raw_sw) / std::max(1.0f, denom);
                        if (ratio > 1.0f) ratio = 1.0f;

                        bool pass = (bits >= min_bits && ratio >= 0.04f) ||
                                    (std::min<uint32_t>(lq, tu.length) < 70 && bits >= 20.0f && ratio >= 0.24f);
                        if (pass) {
                            result.hits[qi].push_back(AlignmentHit{db_idx, raw_sw, bits, ratio});
                        }
                    };

                    if (!short_cands.empty()) {
                        std::sort(short_cands.begin(), short_cands.end(), [&](const Cand& a, const Cand& b) {
                            uint32_t la = ds.unique_seqs[db_uids[a.db_idx]].length;
                            uint32_t lb = ds.unique_seqs[db_uids[b.db_idx]].length;
                            if (la != lb) return la < lb;
                            return a.db_idx < b.db_idx;
                        });
                        const uint8_t* t_ptrs[16];
                        int32_t t_lens[16];
                        int32_t scores[16];
                        size_t n_sc = short_cands.size();
                        for (size_t b = 0; b < n_sc; b += 16) {
                            int32_t cnt = static_cast<int32_t>(std::min<size_t>(16, n_sc - b));
                            for (int32_t k = 0; k < cnt; ++k) {
                                const auto& tu = ds.unique_seqs[db_uids[short_cands[b + k].db_idx]];
                                t_ptrs[k] = ds.seq_data.data() + tu.seq_offset;
                                t_lens[k] = static_cast<int32_t>(tu.length);
                            }
                            sw_batch_16(qseq, lq, t_ptrs, t_lens, cnt, scores, sw_scratch);
                            for (int32_t k = 0; k < cnt; ++k) {
                                record_if_pass(short_cands[b + k].db_idx, scores[k]);
                            }
                        }
                    }

                    if (!long_cands.empty()) {
                        const uint8_t* t_ptrs[16];
                        int32_t t_lens[16];
                        int32_t diags[16];
                        int32_t scores[16];
                        size_t n_lc = long_cands.size();
                        for (size_t b = 0; b < n_lc; b += 16) {
                            int32_t cnt = static_cast<int32_t>(std::min<size_t>(16, n_lc - b));
                            int32_t max_len = lq;
                            for (int32_t k = 0; k < cnt; ++k) {
                                const auto& tu = ds.unique_seqs[db_uids[long_cands[b + k].db_idx]];
                                t_ptrs[k] = ds.seq_data.data() + tu.seq_offset;
                                t_lens[k] = static_cast<int32_t>(tu.length);
                                diags[k] = long_cands[b + k].diag;
                                if (t_lens[k] > max_len) max_len = t_lens[k];
                            }
                            int32_t band_half = std::clamp(max_len / 8, 96, 192);
                            sw_banded_batch_16(qseq, lq, t_ptrs, t_lens, diags, band_half, cnt, scores, sw_scratch);
                            for (int32_t k = 0; k < cnt; ++k) {
                                record_if_pass(long_cands[b + k].db_idx, scores[k]);
                            }
                        }
                    }
                }
            }
        };

        if (threads <= 1) {
            worker_fn();
        } else {
            std::vector<std::thread> workers;
            workers.reserve(threads);
            for (uint32_t t = 0; t < threads; ++t) workers.emplace_back(worker_fn);
            for (auto& w : workers) w.join();
        }
    }

    if (params.symmetric) {
        std::vector<size_t> orig_sizes(nq);
        for (uint32_t qi = 0; qi < nq; ++qi) orig_sizes[qi] = result.hits[qi].size();
        for (uint32_t qi = 0; qi < nq; ++qi) {
            for (size_t k = 0; k < orig_sizes[qi]; ++k) {
                const auto& h = result.hits[qi][k];
                result.hits[h.target].push_back(AlignmentHit{qi, h.raw_score, h.bitscore, h.score_ratio});
            }
        }
    }

    for (uint32_t qi = 0; qi < nq; ++qi) {
        auto& vec = result.hits[qi];
        std::sort(vec.begin(), vec.end(), [](const AlignmentHit& a, const AlignmentHit& b) {
            if (a.bitscore != b.bitscore) return a.bitscore > b.bitscore;
            return a.target < b.target;
        });
        if (!params.symmetric && params.max_hits_per_query > 0 && vec.size() > params.max_hits_per_query) {
            vec.resize(params.max_hits_per_query);
        }
    }

    return result;
}

} // namespace kladon
