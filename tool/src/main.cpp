#include "blosum.hpp"
#include "flow_cluster.hpp"
#include "normalize.hpp"
#include "phylogeny.hpp"
#include "scale.hpp"
#include "search.hpp"
#include "tar_fasta.hpp"
#include "types.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace kladon {

inline void write_orthogroups_tsv(
    const Dataset& ds,
    const std::vector<uint32_t>& group_ids,
    const std::string& out_path
) {
    const uint32_t n = ds.num_proteins();
    uint32_t max_g = 0;
    for (uint32_t g : group_ids) {
        if (g > max_g) max_g = g;
    }

    std::vector<std::vector<uint32_t>> groups(max_g + 1);
    for (uint32_t i = 0; i < n; ++i) {
        groups[group_ids[i]].push_back(i);
    }

    std::vector<std::vector<uint32_t>> non_empty;
    non_empty.reserve(groups.size());
    for (auto& g : groups) {
        if (g.empty()) continue;
        std::sort(g.begin(), g.end(), [&](uint32_t a, uint32_t b) {
            return ds.proteins[a].id < ds.proteins[b].id;
        });
        non_empty.push_back(std::move(g));
    }

    std::sort(non_empty.begin(), non_empty.end(), [&](const auto& a, const auto& b) {
        if (a.size() != b.size()) return a.size() > b.size();
        return ds.proteins[a[0]].id < ds.proteins[b[0]].id;
    });

    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open output file: " + out_path);
    }

    std::string buf;
    buf.reserve(1 << 20);
    char gname[32];
    for (size_t gi = 0; gi < non_empty.size(); ++gi) {
        int glen = std::snprintf(gname, sizeof(gname), "OG%07zu", gi + 1);
        for (uint32_t pid : non_empty[gi]) {
            buf.append(gname, static_cast<size_t>(glen));
            buf.push_back('\t');
            buf.append(ds.proteins[pid].id);
            buf.push_back('\n');
            if (buf.size() >= (1 << 20)) {
                out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
                buf.clear();
            }
        }
    }
    if (!buf.empty()) {
        out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    }
    out.flush();
    if (!out) {
        throw std::runtime_error("Failed while writing output file: " + out_path);
    }
}

} // namespace kladon

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: kladon <proteomes.tar> <out.tsv> <threads>\n";
        return 1;
    }

    const std::string tar_path = argv[1];
    const std::string out_path = argv[2];
    uint32_t threads = static_cast<uint32_t>(std::max(1, std::atoi(argv[3])));

    try {
        auto t0 = std::chrono::steady_clock::now();
        kladon::Dataset ds = kladon::load_proteomes_tar(tar_path);
        const uint32_t n_prot = ds.num_proteins();
        const uint32_t n_sp = ds.num_species();
        const uint32_t n_uniq = ds.num_unique();

        if (n_prot == 0) {
            std::ofstream out(out_path);
            return 0;
        }
        if (n_sp <= 1) {
            std::vector<uint32_t> singletons(n_prot);
            std::iota(singletons.begin(), singletons.end(), 0);
            kladon::write_orthogroups_tsv(ds, singletons, out_path);
            return 0;
        }

        auto t1 = std::chrono::steady_clock::now();
        auto final_labels = kladon::infer_orthogroups_scalable(ds, threads);
        auto t2 = std::chrono::steady_clock::now();

        kladon::write_orthogroups_tsv(ds, final_labels, out_path);
        auto t3 = std::chrono::steady_clock::now();

        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::cerr << "[Kladon] species=" << n_sp
                  << " proteins=" << n_prot
                  << " unique=" << n_uniq
                  << " load=" << ms(t0, t1) << "ms"
                  << " infer=" << ms(t1, t2) << "ms"
                  << " write=" << ms(t2, t3) << "ms"
                  << " total=" << ms(t0, t3) << "ms\n";
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
