#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace kladon {

// 23 amino acids: A R N D C Q E G H I L K M F P S T W Y V B Z X
// Plus index 23 as sentinel padding (-32) for SIMD alignment batches.
constexpr int AA_COUNT = 23;
constexpr int AA_SENTINEL = 23;
constexpr int AA_PAD_SIZE = 24;
constexpr int AA_X = 22;

// Standard NCBI BLOSUM62 matrix with gap open = 11, gap extend = 1
constexpr int GAP_OPEN = 11;
constexpr int GAP_EXTEND = 1;
constexpr int GAP_OE = GAP_OPEN + GAP_EXTEND; // 12

// Karlin-Altschul parameters for BLOSUM62 (11/1)
constexpr double KA_LAMBDA = 0.267;
constexpr double KA_K = 0.041;
constexpr double KA_LN_K = -3.1941832122778293;
constexpr double INV_LN2 = 1.4426950408889634;

inline float raw_to_bitscore(int32_t raw_score) {
    if (raw_score <= 0) return 0.0f;
    double bits = (KA_LAMBDA * static_cast<double>(raw_score) - KA_LN_K) * INV_LN2;
    return bits > 0.0 ? static_cast<float>(bits) : 0.0f;
}

// 24x24 padded BLOSUM62 matrix (row 23 and col 23 = -32 sentinel)
alignas(32) constexpr int8_t BLOSUM62[24][32] = {
    // A    R    N    D    C    Q    E    G    H    I    L    K    M    F    P    S    T    W    Y    V    B    Z    X   PAD
    {  4,  -1,  -2,  -2,   0,  -1,  -1,   0,  -2,  -1,  -1,  -1,  -1,  -2,  -1,   1,   0,  -3,  -2,   0,  -2,  -1,   0, -32, 0,0,0,0,0,0,0,0 }, // A
    { -1,   5,   0,  -2,  -3,   1,   0,  -2,   0,  -3,  -2,   2,  -1,  -3,  -2,  -1,  -1,  -3,  -2,  -3,  -1,   0,  -1, -32, 0,0,0,0,0,0,0,0 }, // R
    { -2,   0,   6,   1,  -3,   0,   0,   0,   1,  -3,  -3,   0,  -2,  -3,  -2,   1,   0,  -4,  -2,  -3,   3,   0,  -1, -32, 0,0,0,0,0,0,0,0 }, // N
    { -2,  -2,   1,   6,  -3,   0,   2,  -1,  -1,  -3,  -4,  -1,  -3,  -3,  -1,   0,  -1,  -4,  -3,  -3,   4,   1,  -1, -32, 0,0,0,0,0,0,0,0 }, // D
    {  0,  -3,  -3,  -3,   9,  -3,  -4,  -3,  -3,  -1,  -1,  -3,  -1,  -2,  -3,  -1,  -1,  -2,  -2,  -1,  -3,  -3,  -2, -32, 0,0,0,0,0,0,0,0 }, // C
    { -1,   1,   0,   0,  -3,   5,   2,  -2,   0,  -3,  -2,   1,   0,  -3,  -1,   0,  -1,  -2,  -1,  -2,   0,   3,  -1, -32, 0,0,0,0,0,0,0,0 }, // Q
    { -1,   0,   0,   2,  -4,   2,   5,  -2,   0,  -3,  -3,   1,  -2,  -3,  -1,   0,  -1,  -3,  -2,  -2,   1,   4,  -1, -32, 0,0,0,0,0,0,0,0 }, // E
    {  0,  -2,   0,  -1,  -3,  -2,  -2,   6,  -2,  -4,  -4,  -2,  -3,  -3,  -2,   0,  -2,  -2,  -3,  -3,  -1,  -2,  -1, -32, 0,0,0,0,0,0,0,0 }, // G
    { -2,   0,   1,  -1,  -3,   0,   0,  -2,   8,  -3,  -3,  -1,  -2,  -1,  -2,  -1,  -2,  -2,   2,  -3,   0,   0,  -1, -32, 0,0,0,0,0,0,0,0 }, // H
    { -1,  -3,  -3,  -3,  -1,  -3,  -3,  -4,  -3,   4,   2,  -3,   1,   0,  -3,  -2,  -1,  -3,  -1,   3,  -3,  -3,  -1, -32, 0,0,0,0,0,0,0,0 }, // I
    { -1,  -2,  -3,  -4,  -1,  -2,  -3,  -4,  -3,   2,   4,  -2,   2,   0,  -3,  -2,  -1,  -2,  -1,   1,  -4,  -3,  -1, -32, 0,0,0,0,0,0,0,0 }, // L
    { -1,   2,   0,  -1,  -3,   1,   1,  -2,  -1,  -3,  -2,   5,  -1,  -3,  -1,   0,  -1,  -3,  -2,  -2,   0,   1,  -1, -32, 0,0,0,0,0,0,0,0 }, // K
    { -1,  -1,  -2,  -3,  -1,   0,  -2,  -3,  -2,   1,   2,  -1,   5,   0,  -2,  -1,  -1,  -1,  -1,   1,  -3,  -1,  -1, -32, 0,0,0,0,0,0,0,0 }, // M
    { -2,  -3,  -3,  -3,  -2,  -3,  -3,  -3,  -1,   0,   0,  -3,   0,   6,  -4,  -2,  -2,   1,   3,  -1,  -3,  -3,  -1, -32, 0,0,0,0,0,0,0,0 }, // F
    { -1,  -2,  -2,  -1,  -3,  -1,  -1,  -2,  -2,  -3,  -3,  -1,  -2,  -4,   7,  -1,  -1,  -4,  -3,  -2,  -2,  -1,  -2, -32, 0,0,0,0,0,0,0,0 }, // P
    {  1,  -1,   1,   0,  -1,   0,   0,   0,  -1,  -2,  -2,   0,  -1,  -2,  -1,   4,   1,  -3,  -2,  -2,   0,   0,   0, -32, 0,0,0,0,0,0,0,0 }, // S
    {  0,  -1,   0,  -1,  -1,  -1,  -1,  -2,  -2,  -1,  -1,  -1,  -1,  -2,  -1,   1,   5,  -2,  -2,   0,  -1,  -1,   0, -32, 0,0,0,0,0,0,0,0 }, // T
    { -3,  -3,  -4,  -4,  -2,  -2,  -3,  -2,  -2,  -3,  -2,  -3,  -1,   1,  -4,  -3,  -2,  11,   2,  -3,  -4,  -3,  -2, -32, 0,0,0,0,0,0,0,0 }, // W
    { -2,  -2,  -2,  -3,  -2,  -1,  -2,  -3,   2,  -1,  -1,  -2,  -1,   3,  -3,  -2,  -2,   2,   7,  -1,  -3,  -2,  -1, -32, 0,0,0,0,0,0,0,0 }, // Y
    {  0,  -3,  -3,  -3,  -1,  -2,  -2,  -3,  -3,   3,   1,  -2,   1,  -1,  -2,  -2,   0,  -3,  -1,   4,  -3,  -2,  -1, -32, 0,0,0,0,0,0,0,0 }, // V
    { -2,  -1,   3,   4,  -3,   0,   1,  -1,   0,  -3,  -4,   0,  -3,  -3,  -2,   0,  -1,  -4,  -3,  -3,   4,   1,  -1, -32, 0,0,0,0,0,0,0,0 }, // B
    { -1,   0,   0,   1,  -3,   3,   4,  -2,   0,  -3,  -3,   1,  -1,  -3,  -1,   0,  -1,  -3,  -2,  -2,   1,   4,  -1, -32, 0,0,0,0,0,0,0,0 }, // Z
    {  0,  -1,  -1,  -1,  -2,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -1,  -2,   0,   0,  -2,  -1,  -1,  -1,  -1,  -1, -32, 0,0,0,0,0,0,0,0 }, // X
    {-32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, -32, 0,0,0,0,0,0,0,0 }  // PAD
};

// Robinson-Robinson background amino acid frequencies (order A..V)
constexpr float BG_FREQ[20] = {
    0.07805f, 0.05129f, 0.04487f, 0.05364f, 0.01925f,
    0.04264f, 0.06295f, 0.07377f, 0.02199f, 0.05705f,
    0.09019f, 0.05744f, 0.02243f, 0.03856f, 0.05203f,
    0.07120f, 0.05841f, 0.01330f, 0.03216f, 0.06441f
};

inline const std::array<float, 24>& expected_bg_score() {
    static const std::array<float, 24> table = [] {
        std::array<float, 24> t{};
        for (int a = 0; a < AA_COUNT; ++a) {
            float sum = 0.0f;
            for (int b = 0; b < 20; ++b) {
                sum += BG_FREQ[b] * static_cast<float>(BLOSUM62[a][b]);
            }
            t[a] = sum;
        }
        t[AA_SENTINEL] = 0.0f;
        return t;
    }();
    return table;
}

// ASCII to amino acid code (0..22), 255 for ignored characters (whitespace, '*')
inline const std::array<uint8_t, 256>& ascii_to_aa() {
    static const std::array<uint8_t, 256> lut = [] {
        std::array<uint8_t, 256> t{};
        t.fill(AA_X);
        auto set_aa = [&](char c, uint8_t code) {
            t[static_cast<uint8_t>(c)] = code;
            if (c >= 'A' && c <= 'Z') {
                t[static_cast<uint8_t>(c - 'A' + 'a')] = code;
            }
        };
        set_aa('A', 0);  set_aa('R', 1);  set_aa('N', 2);  set_aa('D', 3);
        set_aa('C', 4);  set_aa('Q', 5);  set_aa('E', 6);  set_aa('G', 7);
        set_aa('H', 8);  set_aa('I', 9);  set_aa('L', 10); set_aa('K', 11);
        set_aa('M', 12); set_aa('F', 13); set_aa('P', 14); set_aa('S', 15);
        set_aa('T', 16); set_aa('W', 17); set_aa('Y', 18); set_aa('V', 19);
        set_aa('B', 20); set_aa('Z', 21); set_aa('X', 22);
        // Non-standard amino acids mapped to closest standard equivalents
        set_aa('U', 4);  // Selenocysteine -> C
        set_aa('O', 11); // Pyrrolysine -> K
        set_aa('J', 10); // Leucine/Isoleucine -> L
        // Whitespace and stop codons ignored
        t[static_cast<uint8_t>(' ')] = 255;
        t[static_cast<uint8_t>('\t')] = 255;
        t[static_cast<uint8_t>('\r')] = 255;
        t[static_cast<uint8_t>('\n')] = 255;
        t[static_cast<uint8_t>('*')] = 255;
        t[static_cast<uint8_t>('-')] = 255;
        return t;
    }();
    return lut;
}

// 11-letter balanced physicochemical reduced alphabet for spaced seeding:
// 0:A, 1:C, 2:DE, 3:FYW, 4:G, 5:H, 6:ILMV, 7:KR, 8:NQ, 9:P, 10:ST
// 255: invalid (X, masked)
// Grouping aromatic FYW adds remote-homology sensitivity with <1% bucket collision change
// and shrinks key space: 11^6 = 1,771,561 (7 MB) and 11^7 = 19,487,171 (< 2^25).
constexpr int REDUCED_ALPHA_SIZE = 11;
constexpr int SEED_WEIGHT = 6;
constexpr uint32_t SEED_BUCKETS = 1771561; // 11^6

constexpr uint8_t AA_TO_RED[24] = {
    0,   // A
    7,   // R
    8,   // N
    2,   // D
    1,   // C
    8,   // Q
    2,   // E
    4,   // G
    5,   // H
    6,   // I
    6,   // L
    7,   // K
    6,   // M
    3,   // F
    9,   // P
    10,  // S
    10,  // T
    3,   // W -> FYW
    3,   // Y -> FYW
    6,   // V
    2,   // B -> DE
    8,   // Z -> NQ
    255, // X -> invalid
    255  // PAD -> invalid
};

// 4 complementary spaced seed shapes of weight 6 (spans 8..10) for small datasets
struct SeedShape {
    int span;
    int offsets[SEED_WEIGHT];
};

constexpr int NUM_SEED_SHAPES = 4;
constexpr SeedShape SEED_SHAPES[NUM_SEED_SHAPES] = {
    { 8,  {0, 1, 2, 4, 6, 7} }, // 11101011
    { 9,  {0, 1, 3, 4, 7, 8} }, // 110110011
    { 10, {0, 1, 4, 6, 7, 9} }, // 1100101101
    { 10, {0, 2, 3, 6, 8, 9} }  // 1011001011
};

// 5 complementary spaced seed shapes of weight 7 (span 11) over 11-letter alphabet for medium/large datasets.
// 11^7 = 19,487,171 (< 2^25): indexed by low 21 or 23 bits + top exact tag in posting.
constexpr int SEED7_WEIGHT = 7;

struct SeedShape7 {
    int span;
    int offsets[SEED7_WEIGHT];
};

constexpr int NUM_SEED7_SHAPES = 5;
constexpr SeedShape7 SEED7_SHAPES[NUM_SEED7_SHAPES] = {
    { 11, {0, 1, 2, 4, 7, 9, 10} }, // 11101001011
    { 11, {0, 1, 3, 6, 7, 9, 10} }, // 11010011011
    { 11, {0, 1, 4, 5, 7, 9, 10} }, // 11001101011
    { 11, {0, 2, 3, 5, 8, 9, 10} }, // 10110100111
    { 11, {0, 1, 3, 5, 8, 9, 10} }  // 11010100111
};

} // namespace kladon
