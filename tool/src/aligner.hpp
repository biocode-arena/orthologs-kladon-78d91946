#pragma once

#include "blosum.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace kladon {

// Fast single-pass ungapped X-drop extension outward from an already-scored seed span [qp..qp+span-1].
// Avoids re-scoring the seed span and avoids a second full backward pass -> ~2.5x faster!
inline int32_t ungapped_extend_around_seed(
    const uint8_t* q, int32_t lq,
    const uint8_t* t, int32_t lt,
    int32_t qpos, int32_t tpos,
    int32_t span, int32_t seed_score,
    int32_t xdrop = 18
) {
    // Extend right from (qpos + span, tpos + span)
    int32_t qi = qpos + span;
    int32_t tj = tpos + span;
    int32_t cur = 0;
    int32_t best_r = 0;
    while (qi < lq && tj < lt) {
        uint8_t qr = q[qi];
        uint8_t tr = t[tj];
        int32_t s = BLOSUM62[qr & 0x1F][tr & 0x1F];
        if (((qr & tr) & 0x80) && s > 0) s = 0;
        cur += s;
        if (cur > best_r) {
            best_r = cur;
        } else if (best_r - cur > xdrop) {
            break;
        }
        ++qi;
        ++tj;
    }

    // Extend left from (qpos - 1, tpos - 1)
    qi = qpos - 1;
    tj = tpos - 1;
    cur = 0;
    int32_t best_l = 0;
    while (qi >= 0 && tj >= 0) {
        uint8_t qr = q[qi];
        uint8_t tr = t[tj];
        int32_t s = BLOSUM62[qr & 0x1F][tr & 0x1F];
        if (((qr & tr) & 0x80) && s > 0) s = 0;
        cur += s;
        if (cur > best_l) {
            best_l = cur;
        } else if (best_l - cur > xdrop) {
            break;
        }
        --qi;
        --tj;
    }
    return seed_score + best_r + best_l;
}

// Fast ungapped X-drop extension centered at (qpos, tpos).
// Symmetric: masked-vs-masked positive matches are clamped to 0.
inline int32_t ungapped_extend(
    const uint8_t* q, int32_t lq,
    const uint8_t* t, int32_t lt,
    int32_t qpos, int32_t tpos,
    int32_t xdrop = 22
) {
    // Extend right from (qpos, tpos)
    int32_t qi = qpos;
    int32_t tj = tpos;
    int32_t cur = 0;
    int32_t best = 0;
    int32_t end_q = qpos;
    int32_t end_t = tpos;

    while (qi < lq && tj < lt) {
        uint8_t qr = q[qi];
        uint8_t tr = t[tj];
        int32_t s = BLOSUM62[qr & 0x1F][tr & 0x1F];
        if ((qr & tr) & 0x80) {
            if (s > 0) s = 0;
        }
        cur += s;
        if (cur > best) {
            best = cur;
            end_q = qi;
            end_t = tj;
        } else if (cur < 0) {
            cur = 0;
            if (best > xdrop) break;
        } else if (best - cur > xdrop) {
            break;
        }
        ++qi;
        ++tj;
    }

    // Extend left from (end_q, end_t)
    qi = end_q;
    tj = end_t;
    cur = 0;
    int32_t full_best = 0;
    while (qi >= 0 && tj >= 0) {
        uint8_t qr = q[qi];
        uint8_t tr = t[tj];
        int32_t s = BLOSUM62[qr & 0x1F][tr & 0x1F];
        if ((qr & tr) & 0x80) {
            if (s > 0) s = 0;
        }
        cur += s;
        if (cur > full_best) {
            full_best = cur;
        } else if (full_best - cur > xdrop) {
            break;
        }
        --qi;
        --tj;
    }
    return full_best;
}

// Exact int32 scalar Smith-Waterman-Gotoh (used for fallback / saturation / small cases).
// Symmetric: masked-vs-masked positive matches clamped to 0.
inline int32_t sw_scalar_exact(
    const uint8_t* q, int32_t lq,
    const uint8_t* t, int32_t lt,
    std::vector<int32_t>& H_buf,
    std::vector<int32_t>& E_buf
) {
    if (lq <= 0 || lt <= 0) return 0;
    H_buf.assign(static_cast<size_t>(lt), 0);
    E_buf.assign(static_cast<size_t>(lt), 0);
    int32_t* H = H_buf.data();
    int32_t* E = E_buf.data();
    int32_t max_score = 0;

    for (int32_t i = 0; i < lq; ++i) {
        uint8_t qr = q[i];
        const int8_t* row = BLOSUM62[qr & 0x1F];
        bool q_masked = (qr & 0x80) != 0;
        int32_t h_diag = 0;
        int32_t h_left = 0;
        int32_t f = 0;

        if (!q_masked) {
            for (int32_t j = 0; j < lt; ++j) {
                int32_t h_up = H[j];
                int32_t e_cur = std::max(E[j] - GAP_EXTEND, h_up - GAP_OE);
                if (e_cur < 0) e_cur = 0;
                f = std::max(f - GAP_EXTEND, h_left - GAP_OE);
                if (f < 0) f = 0;
                int32_t h_sub = h_diag + static_cast<int32_t>(row[t[j] & 0x1F]);
                int32_t h_cur = std::max({0, h_sub, e_cur, f});
                if (h_cur > max_score) max_score = h_cur;
                h_diag = h_up;
                h_left = h_cur;
                H[j] = h_cur;
                E[j] = e_cur;
            }
        } else {
            for (int32_t j = 0; j < lt; ++j) {
                uint8_t tr = t[j];
                int32_t s = static_cast<int32_t>(row[tr & 0x1F]);
                if ((tr & 0x80) && s > 0) s = 0;
                int32_t h_up = H[j];
                int32_t e_cur = std::max(E[j] - GAP_EXTEND, h_up - GAP_OE);
                if (e_cur < 0) e_cur = 0;
                f = std::max(f - GAP_EXTEND, h_left - GAP_OE);
                if (f < 0) f = 0;
                int32_t h_sub = h_diag + s;
                int32_t h_cur = std::max({0, h_sub, e_cur, f});
                if (h_cur > max_score) max_score = h_cur;
                h_diag = h_up;
                h_left = h_cur;
                H[j] = h_cur;
                E[j] = e_cur;
            }
        }
    }
    return max_score;
}

// Banded int32 Smith-Waterman-Gotoh centered on diagonal (diag = qpos - tpos).
// Used for long sequences (>1024 aa) or saturated int16 lanes.
inline int32_t sw_banded_int32(
    const uint8_t* q, int32_t lq,
    const uint8_t* t, int32_t lt,
    int32_t diag,
    int32_t band_half,
    std::vector<int32_t>& H_buf,
    std::vector<int32_t>& E_buf
) {
    if (lq <= 0 || lt <= 0) return 0;
    H_buf.assign(static_cast<size_t>(lt + 2), 0);
    E_buf.assign(static_cast<size_t>(lt + 2), 0);
    int32_t* H = H_buf.data();
    int32_t* E = E_buf.data();
    int32_t max_score = 0;

    int32_t prev_j_end = 0;
    for (int32_t i = 0; i < lq; ++i) {
        int32_t center_j = i - diag;
        int32_t j_beg = std::max(0, center_j - band_half);
        int32_t j_end = std::min(lt, center_j + band_half + 1);
        if (j_beg >= j_end) continue;

        // Clear newly exposed right-edge entries if band shifted right
        for (int32_t j = std::max(j_beg, prev_j_end); j < j_end; ++j) {
            H[j] = 0;
            E[j] = 0;
        }
        prev_j_end = j_end;

        uint8_t qr = q[i];
        const int8_t* row = BLOSUM62[qr & 0x1F];
        bool q_masked = (qr & 0x80) != 0;

        int32_t h_diag = (j_beg > 0) ? H[j_beg - 1] : 0;
        int32_t h_left = 0;
        int32_t f = 0;

        if (!q_masked) {
            for (int32_t j = j_beg; j < j_end; ++j) {
                int32_t h_up = H[j];
                int32_t e_cur = std::max(E[j] - GAP_EXTEND, h_up - GAP_OE);
                if (e_cur < 0) e_cur = 0;
                f = std::max(f - GAP_EXTEND, h_left - GAP_OE);
                if (f < 0) f = 0;
                int32_t h_sub = h_diag + static_cast<int32_t>(row[t[j] & 0x1F]);
                int32_t h_cur = std::max({0, h_sub, e_cur, f});
                if (h_cur > max_score) max_score = h_cur;
                h_diag = h_up;
                h_left = h_cur;
                H[j] = h_cur;
                E[j] = e_cur;
            }
        } else {
            for (int32_t j = j_beg; j < j_end; ++j) {
                uint8_t tr = t[j];
                int32_t s = static_cast<int32_t>(row[tr & 0x1F]);
                if ((tr & 0x80) && s > 0) s = 0;
                int32_t h_up = H[j];
                int32_t e_cur = std::max(E[j] - GAP_EXTEND, h_up - GAP_OE);
                if (e_cur < 0) e_cur = 0;
                f = std::max(f - GAP_EXTEND, h_left - GAP_OE);
                if (f < 0) f = 0;
                int32_t h_sub = h_diag + s;
                int32_t h_cur = std::max({0, h_sub, e_cur, f});
                if (h_cur > max_score) max_score = h_cur;
                h_diag = h_up;
                h_left = h_cur;
                H[j] = h_cur;
                E[j] = e_cur;
            }
        }
    }
    return max_score;
}

struct SwScratch {
    std::vector<int32_t> h32;
    std::vector<int32_t> e32;
    // Aligned storage for 16-way AVX2 Smith-Waterman (full and banded)
    std::vector<uint8_t> t_stripe; // 16 * max_len bytes
    std::vector<int16_t> h16;      // 16 * (max_len + 2) int16
    std::vector<int16_t> e16;      // 16 * (max_len + 2) int16
};

#if defined(__x86_64__) || defined(_M_X64)
// 16-way inter-sequence AVX2 Banded Smith-Waterman-Gotoh.
// Each lane k aligns query q[0..lq-1] against target targets[k][0..t_lens[k]-1]
// within band [i - diags[k] - band_half .. i - diags[k] + band_half].
// Uses 1D shifted-diagonal packing (only (lq + 2*band_half) * 16 bytes -> L1/L2 cache!).
__attribute__((target("avx2")))
inline void sw_banded_avx2_16_impl(
    const uint8_t* q, int32_t lq,
    const uint8_t* const* targets,
    const int32_t* t_lens,
    const int32_t* diags,
    int32_t band_half,
    int32_t count,
    int32_t* out_scores,
    SwScratch& scratch
) {
    if (lq <= 0 || count <= 0) {
        for (int32_t k = 0; k < count; ++k) out_scores[k] = 0;
        return;
    }
    const int32_t band_w = 2 * band_half + 1;
    const int32_t total_s = lq + band_w - 1;
    const size_t stripe_bytes = static_cast<size_t>(total_s) * 16;
    if (scratch.t_stripe.size() < stripe_bytes) {
        scratch.t_stripe.resize(stripe_bytes);
    }
    uint8_t* ts = scratch.t_stripe.data();
    std::memset(ts, AA_SENTINEL, stripe_bytes);

    for (int32_t k = 0; k < count; ++k) {
        const uint8_t* tk = targets[k];
        const int32_t lenk = t_lens[k];
        const int32_t shift = -diags[k] - band_half;
        // Valid s satisfy 0 <= s < total_s AND 0 <= s + shift < lenk
        int32_t s_beg = std::max(0, -shift);
        int32_t s_end = std::min(total_s, lenk - shift);
        for (int32_t s = s_beg; s < s_end; ++s) {
            ts[static_cast<size_t>(s) * 16 + k] = tk[s + shift];
        }
    }

    const size_t dp_elems = static_cast<size_t>(band_w + 2) * 16;
    if (scratch.h16.size() < dp_elems) {
        scratch.h16.resize(dp_elems);
        scratch.e16.resize(dp_elems);
    }
    std::memset(scratch.h16.data(), 0, dp_elems * sizeof(int16_t));
    std::memset(scratch.e16.data(), 0, dp_elems * sizeof(int16_t));

    int16_t* H_ptr = scratch.h16.data();
    int16_t* E_ptr = scratch.e16.data();

    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_ge = _mm256_set1_epi16(GAP_EXTEND);
    const __m256i v_goe = _mm256_set1_epi16(GAP_OE);
    const __m128i v_zero128 = _mm_setzero_si128();
    const __m128i v_mask1f = _mm_set1_epi8(0x1F);
    const __m128i v_add70 = _mm_set1_epi8(0x70);
    const __m128i v_sub16 = _mm_set1_epi8(16);

    __m256i v_max = v_zero;

    for (int32_t i = 0; i < lq; ++i) {
        uint8_t qr = q[i];
        const int8_t* row = BLOSUM62[qr & 0x1F];
        bool q_masked = (qr & 0x80) != 0;

        const __m128i row_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row));
        const __m128i row_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 16));
        const uint8_t* ts_row = ts + static_cast<size_t>(i) * 16;

        __m256i h_left = v_zero;
        __m256i f = v_zero;

        if (!q_masked) {
            for (int32_t b = 0; b < band_w; ++b) {
                __m128i t_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ts_row + static_cast<size_t>(b) * 16));
                __m128i t_aa = _mm_and_si128(t_raw, v_mask1f);
                __m128i lo = _mm_shuffle_epi8(row_lo, _mm_add_epi8(t_aa, v_add70));
                __m128i hi = _mm_shuffle_epi8(row_hi, _mm_sub_epi8(t_aa, v_sub16));
                __m128i sub8 = _mm_or_si128(lo, hi);
                __m256i sub16 = _mm256_cvtepi8_epi16(sub8);

                __m256i h_diag = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(H_ptr + b * 16));
                __m256i h_up = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(H_ptr + (b + 1) * 16));
                __m256i e_up = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(E_ptr + (b + 1) * 16));

                __m256i e_cur = _mm256_max_epi16(_mm256_subs_epu16(e_up, v_ge),
                                                 _mm256_subs_epu16(h_up, v_goe));
                f = _mm256_max_epi16(_mm256_subs_epu16(f, v_ge),
                                     _mm256_subs_epu16(h_left, v_goe));

                __m256i h_sub = _mm256_max_epi16(v_zero, _mm256_adds_epi16(h_diag, sub16));
                __m256i h_cur = _mm256_max_epi16(h_sub, _mm256_max_epi16(e_cur, f));
                v_max = _mm256_max_epi16(v_max, h_cur);

                h_left = h_cur;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(H_ptr + b * 16), h_cur);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(E_ptr + b * 16), e_cur);
            }
        } else {
            for (int32_t b = 0; b < band_w; ++b) {
                __m128i t_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ts_row + static_cast<size_t>(b) * 16));
                __m128i t_aa = _mm_and_si128(t_raw, v_mask1f);
                __m128i lo = _mm_shuffle_epi8(row_lo, _mm_add_epi8(t_aa, v_add70));
                __m128i hi = _mm_shuffle_epi8(row_hi, _mm_sub_epi8(t_aa, v_sub16));
                __m128i sub8 = _mm_or_si128(lo, hi);
                sub8 = _mm_blendv_epi8(sub8, _mm_min_epi8(sub8, v_zero128), t_raw);
                __m256i sub16 = _mm256_cvtepi8_epi16(sub8);

                __m256i h_diag = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(H_ptr + b * 16));
                __m256i h_up = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(H_ptr + (b + 1) * 16));
                __m256i e_up = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(E_ptr + (b + 1) * 16));

                __m256i e_cur = _mm256_max_epi16(_mm256_subs_epu16(e_up, v_ge),
                                                 _mm256_subs_epu16(h_up, v_goe));
                f = _mm256_max_epi16(_mm256_subs_epu16(f, v_ge),
                                     _mm256_subs_epu16(h_left, v_goe));

                __m256i h_sub = _mm256_max_epi16(v_zero, _mm256_adds_epi16(h_diag, sub16));
                __m256i h_cur = _mm256_max_epi16(h_sub, _mm256_max_epi16(e_cur, f));
                v_max = _mm256_max_epi16(v_max, h_cur);

                h_left = h_cur;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(H_ptr + b * 16), h_cur);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(E_ptr + b * 16), e_cur);
            }
        }
    }

    alignas(32) int16_t res[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(res), v_max);
    for (int32_t k = 0; k < count; ++k) {
        if (res[k] >= 32000) {
            out_scores[k] = sw_banded_int32(q, lq, targets[k], t_lens[k], diags[k], band_half, scratch.h32, scratch.e32);
        } else {
            out_scores[k] = static_cast<int32_t>(res[k]);
        }
    }
}
#endif

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
inline void sw_avx2_16_impl(
    const uint8_t* q, int32_t lq,
    const uint8_t* const* targets,
    const int32_t* t_lens,
    int32_t count,
    int32_t* out_scores,
    SwScratch& scratch
) {
    int32_t max_lt = 0;
    for (int32_t k = 0; k < count; ++k) {
        if (t_lens[k] > max_lt) max_lt = t_lens[k];
    }
    if (lq <= 0 || max_lt <= 0) {
        for (int32_t k = 0; k < count; ++k) out_scores[k] = 0;
        return;
    }

    const size_t stripe_bytes = static_cast<size_t>(max_lt) * 16;
    if (scratch.t_stripe.size() < stripe_bytes) {
        scratch.t_stripe.resize(stripe_bytes);
    }
    uint8_t* ts = scratch.t_stripe.data();
    // Fill padded sentinel AA_SENTINEL (23)
    std::memset(ts, AA_SENTINEL, stripe_bytes);
    for (int32_t k = 0; k < count; ++k) {
        const uint8_t* tk = targets[k];
        const int32_t lenk = t_lens[k];
        for (int32_t j = 0; j < lenk; ++j) {
            ts[j * 16 + k] = tk[j]; // preserves bit 7 mask and low 5 bits aa
        }
    }

    const size_t dp_elems = static_cast<size_t>(max_lt) * 16;
    if (scratch.h16.size() < dp_elems + 16) {
        scratch.h16.resize(dp_elems + 16);
        scratch.e16.resize(dp_elems + 16);
    }
    // Zero H and E arrays
    std::memset(scratch.h16.data(), 0, dp_elems * sizeof(int16_t));
    std::memset(scratch.e16.data(), 0, dp_elems * sizeof(int16_t));

    int16_t* H_ptr = scratch.h16.data();
    int16_t* E_ptr = scratch.e16.data();

    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_ge = _mm256_set1_epi16(GAP_EXTEND);
    const __m256i v_goe = _mm256_set1_epi16(GAP_OE);
    const __m128i v_zero128 = _mm_setzero_si128();
    const __m128i v_mask1f = _mm_set1_epi8(0x1F);
    const __m128i v_add70 = _mm_set1_epi8(0x70);
    const __m128i v_sub16 = _mm_set1_epi8(16);

    __m256i v_max = v_zero;

    for (int32_t i = 0; i < lq; ++i) {
        uint8_t qr = q[i];
        const int8_t* row = BLOSUM62[qr & 0x1F];
        bool q_masked = (qr & 0x80) != 0;

        const __m128i row_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row));
        const __m128i row_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 16));

        __m256i h_diag = v_zero;
        __m256i h_left = v_zero;
        __m256i f = v_zero;

        if (!q_masked) {
            for (int32_t j = 0; j < max_lt; ++j) {
                __m128i t_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ts + j * 16));
                __m128i t_aa = _mm_and_si128(t_raw, v_mask1f);
                __m128i lo = _mm_shuffle_epi8(row_lo, _mm_add_epi8(t_aa, v_add70));
                __m128i hi = _mm_shuffle_epi8(row_hi, _mm_sub_epi8(t_aa, v_sub16));
                __m128i sub8 = _mm_or_si128(lo, hi);
                __m256i sub16 = _mm256_cvtepi8_epi16(sub8);

                __m256i h_up = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(H_ptr + j * 16));
                __m256i e_up = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(E_ptr + j * 16));

                __m256i e_cur = _mm256_max_epi16(_mm256_subs_epu16(e_up, v_ge),
                                                 _mm256_subs_epu16(h_up, v_goe));
                f = _mm256_max_epi16(_mm256_subs_epu16(f, v_ge),
                                     _mm256_subs_epu16(h_left, v_goe));

                __m256i h_sub = _mm256_max_epi16(v_zero, _mm256_adds_epi16(h_diag, sub16));
                __m256i h_cur = _mm256_max_epi16(h_sub, _mm256_max_epi16(e_cur, f));
                v_max = _mm256_max_epi16(v_max, h_cur);

                h_diag = h_up;
                h_left = h_cur;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(H_ptr + j * 16), h_cur);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(E_ptr + j * 16), e_cur);
            }
        } else {
            for (int32_t j = 0; j < max_lt; ++j) {
                __m128i t_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ts + j * 16));
                __m128i t_aa = _mm_and_si128(t_raw, v_mask1f);
                __m128i lo = _mm_shuffle_epi8(row_lo, _mm_add_epi8(t_aa, v_add70));
                __m128i hi = _mm_shuffle_epi8(row_hi, _mm_sub_epi8(t_aa, v_sub16));
                __m128i sub8 = _mm_or_si128(lo, hi);
                // Clamp positive scores to 0 when target residue is also SEG-masked (bit 7 set)
                sub8 = _mm_blendv_epi8(sub8, _mm_min_epi8(sub8, v_zero128), t_raw);
                __m256i sub16 = _mm256_cvtepi8_epi16(sub8);

                __m256i h_up = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(H_ptr + j * 16));
                __m256i e_up = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(E_ptr + j * 16));

                __m256i e_cur = _mm256_max_epi16(_mm256_subs_epu16(e_up, v_ge),
                                                 _mm256_subs_epu16(h_up, v_goe));
                f = _mm256_max_epi16(_mm256_subs_epu16(f, v_ge),
                                     _mm256_subs_epu16(h_left, v_goe));

                __m256i h_sub = _mm256_max_epi16(v_zero, _mm256_adds_epi16(h_diag, sub16));
                __m256i h_cur = _mm256_max_epi16(h_sub, _mm256_max_epi16(e_cur, f));
                v_max = _mm256_max_epi16(v_max, h_cur);

                h_diag = h_up;
                h_left = h_cur;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(H_ptr + j * 16), h_cur);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(E_ptr + j * 16), e_cur);
            }
        }
    }

    alignas(32) int16_t res[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(res), v_max);
    for (int32_t k = 0; k < count; ++k) {
        if (res[k] >= 32000) {
            out_scores[k] = sw_scalar_exact(q, lq, targets[k], t_lens[k], scratch.h32, scratch.e32);
        } else {
            out_scores[k] = static_cast<int32_t>(res[k]);
        }
    }
}
#endif

inline bool cpu_has_avx2() {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has = __builtin_cpu_supports("avx2");
    return has;
#else
    return false;
#endif
}

// Dispatch batch of up to 16 targets against one query (full SW)
inline void sw_batch_16(
    const uint8_t* q, int32_t lq,
    const uint8_t* const* targets,
    const int32_t* t_lens,
    int32_t count,
    int32_t* out_scores,
    SwScratch& scratch
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_avx2()) {
        sw_avx2_16_impl(q, lq, targets, t_lens, count, out_scores, scratch);
        return;
    }
#endif
    for (int32_t k = 0; k < count; ++k) {
        out_scores[k] = sw_scalar_exact(q, lq, targets[k], t_lens[k], scratch.h32, scratch.e32);
    }
}

// Dispatch batch of up to 16 long targets against one query (banded SW)
inline void sw_banded_batch_16(
    const uint8_t* q, int32_t lq,
    const uint8_t* const* targets,
    const int32_t* t_lens,
    const int32_t* diags,
    int32_t band_half,
    int32_t count,
    int32_t* out_scores,
    SwScratch& scratch
) {
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_avx2() && count >= 2) {
        sw_banded_avx2_16_impl(q, lq, targets, t_lens, diags, band_half, count, out_scores, scratch);
        return;
    }
#endif
    for (int32_t k = 0; k < count; ++k) {
        out_scores[k] = sw_banded_int32(q, lq, targets[k], t_lens[k], diags[k], band_half, scratch.h32, scratch.e32);
    }
}

} // namespace kladon
