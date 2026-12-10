#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace kladon {

struct Protein {
    std::string id;
    uint32_t species_id = 0;
    uint64_t seq_offset = 0;
    uint32_t length = 0;
    int32_t self_score = 0;
    uint32_t unique_id = 0;
};

struct UniqueSeq {
    uint64_t seq_offset = 0;
    uint32_t length = 0;
    int32_t self_score = 0;
    uint32_t members_begin = 0;
    uint32_t members_end = 0;
};

struct Dataset {
    std::vector<std::string> species_names;
    std::vector<uint32_t> species_prot_begin;
    std::vector<uint32_t> species_prot_end;
    std::vector<Protein> proteins;
    // Amino acid codes 0..22 in low 5 bits; bit 7 (0x80) indicates SEG low-complexity mask.
    std::vector<uint8_t> seq_data;

    // Exact-sequence deduplication structures
    std::vector<UniqueSeq> unique_seqs;
    std::vector<uint32_t> unique_members; // flat list of protein indices per unique_seq

    uint32_t num_species() const { return static_cast<uint32_t>(species_names.size()); }
    uint32_t num_proteins() const { return static_cast<uint32_t>(proteins.size()); }
    uint32_t num_unique() const { return static_cast<uint32_t>(unique_seqs.size()); }
};

struct AlignmentHit {
    uint32_t target = 0;
    int32_t raw_score = 0;
    float bitscore = 0.0f;
    float score_ratio = 0.0f; // raw_score / sqrt(self_q * self_t)
};

// Directed weighted graph in CSR format (sorted by target per node)
struct WeightedEdge {
    uint32_t to = 0;
    float weight = 0.0f;
};

struct SparseGraph {
    uint32_t n = 0;
    std::vector<uint64_t> row_ptr;
    std::vector<WeightedEdge> edges;
};

} // namespace kladon
