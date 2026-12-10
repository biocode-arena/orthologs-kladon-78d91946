#pragma once

#include "blosum.hpp"
#include "types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace kladon {

namespace detail {

// Fast SEG-like low-complexity masking (window=12, trigger<=2.05 bits, extend<=2.35 bits).
// Marks low-complexity residues with bit 0x80 (soft-masking for seeding & masked-vs-masked SW).
inline void soft_mask_low_complexity(uint8_t* seq, uint32_t len) {
    constexpr uint32_t W = 12;
    if (len < 30) return; // Don't mask very short proteins

    static const std::array<float, W + 1> ent_term = [] {
        std::array<float, W + 1> t{};
        t[0] = 0.0f;
        for (uint32_t c = 1; c <= W; ++c) {
            float p = static_cast<float>(c) / static_cast<float>(W);
            t[c] = -p * std::log2(p);
        }
        return t;
    }();

    constexpr float K1 = 2.00f;
    constexpr float K2 = 2.30f;

    uint8_t counts[24] = {};
    float H = 0.0f;
    for (uint32_t i = 0; i < W; ++i) {
        uint8_t c = seq[i] & 0x1F;
        H -= ent_term[counts[c]];
        counts[c]++;
        H += ent_term[counts[c]];
    }

    std::vector<uint8_t> win_state(len - W + 1, 0);
    if (H <= K1) win_state[0] = 2;
    else if (H <= K2) win_state[0] = 1;

    for (uint32_t i = 1; i + W <= len; ++i) {
        uint8_t out_c = seq[i - 1] & 0x1F;
        uint8_t in_c = seq[i + W - 1] & 0x1F;
        if (out_c != in_c) {
            H -= ent_term[counts[out_c]];
            counts[out_c]--;
            H += ent_term[counts[out_c]];

            H -= ent_term[counts[in_c]];
            counts[in_c]++;
            H += ent_term[counts[in_c]];
        }
        if (H <= K1) win_state[i] = 2;
        else if (H <= K2) win_state[i] = 1;
    }

    uint32_t nw = static_cast<uint32_t>(win_state.size());
    uint32_t masked_cnt = 0;
    uint32_t i = 0;
    while (i < nw) {
        if (win_state[i] == 0) {
            ++i;
            continue;
        }
        uint32_t j = i;
        bool triggered = false;
        while (j < nw && win_state[j] > 0) {
            if (win_state[j] == 2) triggered = true;
            ++j;
        }
        if (triggered) {
            uint32_t end_pos = std::min(len, (j - 1) + W);
            for (uint32_t p = i; p < end_pos; ++p) {
                if (!(seq[p] & 0x80)) {
                    seq[p] |= 0x80;
                    ++masked_cnt;
                }
            }
        }
        i = j;
    }
    // If >75% of the entire protein got masked (e.g., intrinsically biased family like collagen/histone),
    // unmask it so genuine family members can still align.
    if (masked_cnt * 4 > len * 3) {
        for (uint32_t p = 0; p < len; ++p) seq[p] &= 0x1F;
    }
}

inline uint64_t parse_tar_size(const char* field) {
    if (static_cast<unsigned char>(field[0]) & 0x80) {
        uint64_t val = static_cast<unsigned char>(field[0]) & 0x7F;
        for (int i = 1; i < 12; ++i) {
            val = (val << 8) | static_cast<unsigned char>(field[i]);
        }
        return val;
    }
    uint64_t val = 0;
    for (int i = 0; i < 12; ++i) {
        char c = field[i];
        if (c == ' ' || c == '\0') {
            if (val != 0) break;
            continue;
        }
        if (c >= '0' && c <= '7') {
            val = (val << 3) | static_cast<uint64_t>(c - '0');
        }
    }
    return val;
}

inline bool is_zero_block(const char* blk) {
    for (int i = 0; i < 512; ++i) {
        if (blk[i] != 0) return false;
    }
    return true;
}

inline bool ends_with_faa(const std::string& name) {
    return name.size() > 4 &&
           name.compare(name.size() - 4, 4, ".faa") == 0;
}

inline uint64_t hash_seq(const uint8_t* s, uint32_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(s[i] & 0x1F);
        h *= 1099511628211ULL;
    }
    h ^= static_cast<uint64_t>(len) * 0x9e3779b97f4a7c15ULL;
    return h;
}

} // namespace detail

inline Dataset load_proteomes_tar(const std::string& tar_path) {
    std::ifstream in(tar_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open tar archive: " + tar_path);
    }

    struct TarEntry {
        std::string name;
        uint64_t data_offset = 0;
        uint64_t size = 0;
    };
    std::vector<TarEntry> entries;

    char header[512];
    std::string gnu_longname;
    std::string pax_path;

    while (in.read(header, 512)) {
        if (detail::is_zero_block(header)) {
            break;
        }
        char typeflag = header[156];
        uint64_t size = detail::parse_tar_size(header + 124);
        uint64_t padded = (size + 511ULL) & ~511ULL;
        uint64_t data_pos = static_cast<uint64_t>(in.tellg());

        std::string name;
        if (!pax_path.empty()) {
            name = pax_path;
            pax_path.clear();
        } else if (!gnu_longname.empty()) {
            name = gnu_longname;
            gnu_longname.clear();
        } else {
            size_t nlen = strnlen(header, 100);
            std::string base(header, nlen);
            size_t plen = strnlen(header + 345, 155);
            if (plen > 0) {
                name = std::string(header + 345, plen) + "/" + base;
            } else {
                name = base;
            }
        }
        while (name.size() >= 2 && name[0] == '.' && name[1] == '/') {
            name.erase(0, 2);
        }

        if (typeflag == 'L') {
            std::string buf(size, '\0');
            if (size > 0) in.read(&buf[0], static_cast<std::streamsize>(size));
            if (padded > size) in.seekg(static_cast<std::streamoff>(padded - size), std::ios::cur);
            while (!buf.empty() && buf.back() == '\0') buf.pop_back();
            gnu_longname = std::move(buf);
            continue;
        }
        if (typeflag == 'x') {
            std::string buf(size, '\0');
            if (size > 0) in.read(&buf[0], static_cast<std::streamsize>(size));
            if (padded > size) in.seekg(static_cast<std::streamoff>(padded - size), std::ios::cur);
            size_t pos = 0;
            while (pos < buf.size()) {
                size_t nl = buf.find('\n', pos);
                if (nl == std::string::npos) break;
                size_t sp = buf.find(' ', pos);
                if (sp != std::string::npos && sp < nl) {
                    std::string kv = buf.substr(sp + 1, nl - sp - 1);
                    if (kv.rfind("path=", 0) == 0) {
                        pax_path = kv.substr(5);
                    }
                }
                pos = nl + 1;
            }
            continue;
        }

        if ((typeflag == '0' || typeflag == '\0') && detail::ends_with_faa(name)) {
            entries.push_back(TarEntry{std::move(name), data_pos, size});
        }
        if (padded > 0) {
            in.seekg(static_cast<std::streamoff>(padded), std::ios::cur);
        }
    }

    // Sort deterministically by filename
    std::sort(entries.begin(), entries.end(),
              [](const TarEntry& a, const TarEntry& b) { return a.name < b.name; });

    Dataset ds;
    const auto& lut = ascii_to_aa();

    uint64_t total_file_bytes = 0;
    for (const auto& e : entries) total_file_bytes += e.size;
    ds.seq_data.reserve(static_cast<size_t>(total_file_bytes * 9 / 10));

    std::string buf;
    in.clear();
    for (uint32_t sp = 0; sp < entries.size(); ++sp) {
        const auto& e = entries[sp];
        ds.species_names.push_back(e.name);
        ds.species_prot_begin.push_back(static_cast<uint32_t>(ds.proteins.size()));

        buf.resize(static_cast<size_t>(e.size));
        if (e.size > 0) {
            in.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);
            in.read(&buf[0], static_cast<std::streamsize>(e.size));
        }

        const char* p = buf.data();
        const char* end = p + buf.size();

        bool in_seq = false;
        Protein cur{};

        auto finish_protein = [&]() {
            if (!in_seq) return;
            cur.length = static_cast<uint32_t>(static_cast<uint64_t>(ds.seq_data.size()) - cur.seq_offset);
            int32_t self_s = 0;
            uint8_t* sptr = ds.seq_data.data() + cur.seq_offset;
            for (uint32_t i = 0; i < cur.length; ++i) {
                uint8_t aa = sptr[i] & 0x1F;
                self_s += BLOSUM62[aa][aa];
            }
            cur.self_score = std::max<int32_t>(1, self_s);
            detail::soft_mask_low_complexity(sptr, cur.length);
            ds.proteins.push_back(std::move(cur));
            in_seq = false;
        };

        while (p < end) {
            const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
            const char* line_end = nl ? nl : end;
            const char* trim_end = line_end;
            while (trim_end > p && (*(trim_end - 1) == '\r' || *(trim_end - 1) == ' ' || *(trim_end - 1) == '\t')) {
                --trim_end;
            }
            if (p < trim_end && *p == '>') {
                finish_protein();
                const char* id_start = p + 1;
                while (id_start < trim_end && (*id_start == ' ' || *id_start == '\t')) ++id_start;
                const char* id_end = id_start;
                while (id_end < trim_end && *id_end != ' ' && *id_end != '\t') ++id_end;
                cur = Protein{};
                cur.id.assign(id_start, static_cast<size_t>(id_end - id_start));
                cur.species_id = sp;
                cur.seq_offset = static_cast<uint64_t>(ds.seq_data.size());
                in_seq = true;
            } else if (in_seq) {
                for (const char* q = p; q < trim_end; ++q) {
                    uint8_t code = lut[static_cast<uint8_t>(*q)];
                    if (code != 255) {
                        ds.seq_data.push_back(code);
                    }
                }
            }
            p = nl ? (nl + 1) : end;
        }
        finish_protein();
        ds.species_prot_end.push_back(static_cast<uint32_t>(ds.proteins.size()));
    }

    // Exact-sequence deduplication (100% lossless and deterministic)
    const uint32_t nprot = ds.num_proteins();
    std::unordered_map<uint64_t, std::vector<uint32_t>> hash_buckets;
    hash_buckets.reserve(nprot);

    std::vector<std::vector<uint32_t>> groups;
    groups.reserve(nprot);

    for (uint32_t i = 0; i < nprot; ++i) {
        const auto& pr = ds.proteins[i];
        const uint8_t* s = ds.seq_data.data() + pr.seq_offset;
        uint64_t h = detail::hash_seq(s, pr.length);

        auto& bkt = hash_buckets[h];
        int32_t found = -1;
        for (uint32_t uid : bkt) {
            const auto& u = ds.unique_seqs[uid];
            if (u.length != pr.length) continue;
            const uint8_t* su = ds.seq_data.data() + u.seq_offset;
            bool eq = true;
            for (uint32_t k = 0; k < pr.length; ++k) {
                if ((s[k] & 0x1F) != (su[k] & 0x1F)) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                found = static_cast<int32_t>(uid);
                break;
            }
        }
        if (found >= 0) {
            uint32_t uid = static_cast<uint32_t>(found);
            ds.proteins[i].unique_id = uid;
            groups[uid].push_back(i);
        } else {
            uint32_t uid = static_cast<uint32_t>(ds.unique_seqs.size());
            UniqueSeq u{};
            u.seq_offset = pr.seq_offset;
            u.length = pr.length;
            u.self_score = pr.self_score;
            ds.unique_seqs.push_back(u);
            ds.proteins[i].unique_id = uid;
            bkt.push_back(uid);
            groups.push_back({i});
        }
    }

    ds.unique_members.reserve(nprot);
    for (uint32_t uid = 0; uid < ds.unique_seqs.size(); ++uid) {
        ds.unique_seqs[uid].members_begin = static_cast<uint32_t>(ds.unique_members.size());
        for (uint32_t pid : groups[uid]) {
            ds.unique_members.push_back(pid);
        }
        ds.unique_seqs[uid].members_end = static_cast<uint32_t>(ds.unique_members.size());
    }

    return ds;
}

} // namespace kladon
