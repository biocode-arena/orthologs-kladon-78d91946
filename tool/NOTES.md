# Kladon

Kladon (`v0.1.0`) is an original, standalone C++20 CPU tool for inferring root-level orthogroups from multi-species protein archives (`proteomes.tar`). It executes entirely in memory with zero external bioinformatics dependencies, deterministic multi-threaded execution, AVX2-accelerated local sequence alignment, length- and phylogenetic-distance-normalized reciprocal homology graphs, sparse Markov flow clustering, species-tree/gene-tree duplication-loss reconciliation, and sub-quadratic core-panel scaling for hundreds of genomes.

## Algorithm

### 1. Ingestion, Low-Complexity Soft-Masking, and Exact Deduplication
- Kladon streams regular `*.faa` members directly from the uncompressed POSIX/USTAR/GNU tar archive in deterministic sorted filename order, reading one proteome into memory at a time.
- Sequences are encoded into a 23-symbol NCBI BLOSUM62 alphabet (`A..V, B, Z, X`; mapping `U->C`, `O->K`, `J->L`, skipping `*` stop codons and whitespace) stored in a single flat 64-bit-indexed byte buffer. Exact BLOSUM62 self-alignment scores $S_{\text{self}}(u) = \sum_i M[u_i, u_i]$ are precomputed per protein.
- A fast sliding-window Shannon-entropy filter ($W = 12$, trigger $K_1 = 2.00$ bits, extension $K_2 = 2.30$ bits; skipped for proteins $< 30$ aa or when $> 75\%$ of the protein is compositionally biased) sets a soft-mask bit (`0x80`) on low-complexity segments. Soft-masked residues are filtered during seed extraction (seeds with $> 2$ masked match positions are skipped) and symmetrically damped during alignment (masked-vs-masked positive BLOSUM62 scores are clamped to `0`), preventing poly-Q/E/S/G/P tails from fusing unrelated families without breaking alignment symmetry.
- Identical amino acid sequences across or within genomes are deduplicated losslessly into unique sequences (`UniqueSeq`) via 64-bit FNV-1a hashing plus exact byte verification. Alignment runs once per unique sequence and expands deterministically to all member proteins, adding exact self-score links among identical copies.

### 2. Spaced-Seed Homology Search and Runtime-Dispatched AVX2 Smith-Waterman
- **Reduced-Alphabet Spaced Seeding**: Amino acids are projected to an 11-letter balanced physicochemical alphabet (`A`, `C`, `DE`, `FYW`, `G`, `H`, `ILMV`, `KR`, `NQ`, `P`, `ST`).
  - For small database chunks ($< 6 \times 10^5$ residues), Kladon indexes 4 complementary weight-6 spaced seeds (spans 8–10, exact $11^6 = 1{,}771{,}561$ bucket CSR table).
  - For medium and large chunks ($\ge 6 \times 10^5$ residues), Kladon indexes 5 complementary weight-7 spaced seeds (span 11; $11^7 = 19{,}487{,}171 < 2^{25}$) into a compact radix CSR table with adaptive 21-bit ($2.1\text{M}$ buckets) or 23-bit ($8.4\text{M}$ buckets for $\ge 4 \times 10^6$ residues) indexing and exact top-bit key tags packed into each 64-bit `(tag, local_tid, pos)` posting. Databases larger than $2 \times 10^7$ residues are processed in memory-bounded chunks with deterministic uniform strided capping on pathological repetitive buckets.
- **Seed-Window Pre-Filter and Karlin-Altschul 1-Hit / 2-Hit Diagonal Filter**:
  - In symmetric all-vs-all mode, only pairs with `db_idx > qi` are evaluated (halving compute) and mirrored deterministically.
  - Each matching seed first sums BLOSUM62 over the seed span (plus 4 flanking residues on large databases $\ge 4 \times 10^6$ residues) to reject low-scoring collisions before diagonal deduplication (per-thread stamp-reset direct-mapped hash table) and single-pass outward X-drop ungapped extension (`xdrop = 18`).
  - Pairs advance to gapped alignment if either their best ungapped score exceeds a length-adjusted Karlin-Altschul threshold $u_{\text{thresh}} = \text{clamp}(\lfloor 3.15 \ln(0.134\, L_q L_t) + 10.5 \rfloor, 28, 56)$ (relaxed for short proteins), or two non-overlapping ungapped hits within $|\Delta \text{diag}| \le 36$ satisfy $u_1 + u_2 \ge u_{\text{thresh}} + 17$.
- **SIMD Smith-Waterman-Gotoh Alignment**:
  - Pairs with $\max(L_q, L_t) \le 1024$ are sorted by target length into batches of 16 and scored simultaneously using branchless 16-way inter-sequence AVX2 `int16_t` Smith-Waterman-Gotoh (BLOSUM62, gap open 11, gap extend 1; 24-entry matrix lookup via two `pshufb` instructions; sentinel padding `-32`; automatic `int32_t` scalar fallback if any lane approaches saturation $\ge 32{,}000$).
  - Pairs with $\max(L_q, L_t) > 1024$ are batched into a 16-way AVX2 shifted-diagonal banded Smith-Waterman-Gotoh kernel (1D shifted-stripe layout keeping band memory in L1/L2 cache; adaptive half-width $\text{clamp}(\max(L_q, L_t)/8, 96, 192)$; `int32_t` banded fallback on saturation).
  - AVX2 kernels are compiled with `__attribute__((target("avx2")))` and dispatched at runtime via `__builtin_cpu_supports("avx2")` with portable scalar `int32_t` fallbacks on CPUs without AVX2.
  - Raw alignment scores are converted to Karlin-Altschul bitscores $B = (\lambda S - \ln K)/\ln 2$ ($\lambda = 0.267, K = 0.041$) and symmetric self-score ratios $r(u, v) = S(u, v) / \sqrt{S_{\text{self}}(u)\, S_{\text{self}}(v)}$. Acceptance uses a species-count-invariant single-proteome E-value cutoff based on the average single-species residue count $n_{\text{sp}}$.

### 3. Length/Composition and Phylogenetic-Distance Normalization & Orthogroup Graph
- Unique-sequence hits are expanded to proteins (capped at top 24 hits per target species per query).
- For every unordered species pair $(X, Y)$ ($X < Y$), pooled top cross-species hits are sorted by joint self-score product $P_{qh} = S_{\text{self}}(q) S_{\text{self}}(h)$, binned by $P_{qh}$, and the upper score envelope (top 5%–20% per bin) is fitted by least-squares log-linear regression $\log_{10} B_{qh} = a_{XY} \log_{10} P_{qh} + b_{XY}$ with empirical-Bayes shrinkage of $a_{XY}$ toward `0.48` (stabilizing small panels while capturing full-proteome length scaling and inter-species divergence). Normalized cross-species scores are $B'_{qh} = B_{qh} / (10^{b_{XY}} P_{qh}^{a_{XY}})$, which is strictly symmetric between $X$ and $Y$.
- Within-species paralog hits are assigned graph edge weights using the species' mean cross-species regression curve, while their inclusion test compares pure length/composition-normalized bitscore $B^{\text{len}}_{qh} = B_{qh} / P_{qh}^{0.48}$ against the gene's cross-species Reciprocal Best Normalized Hit (RBNH) bound.
- **Graph Denoising & Rescue Rules**:
  1. *Two-sided chimeric guard*: Pairs with length ratio $< 0.45$ are rejected only when *both* endpoints independently belong to full-length RBNH families (median length ratio $> 0.70$) and score below $0.78\times$ their family median; this blocks multi-domain chimeric fusions while preserving truncated gene fragments.
  2. *Outlier-protected RBNH lower bound*: When a gene has $\ge 4$ RBNHs, its cross-species lower bound is floored at $0.72 \times \text{median}(B'_{\text{RBNH}})$ so a single spurious RBNH caused by gene loss cannot collapse the threshold and pull in out-paralogs.
  3. *Reciprocal out-paralog exclusion*: Non-RBNH cross-species edges $(u \in X, h \in Y)$ are excluded when both $u$ has a stronger RBNH $w \in Y$ and $h$ has a stronger RBNH $u_2 \in X$ ($B'(u, h) < 0.86 \min(B'(u, w), B'(h, u_2))$).
  4. *Asymmetric in-paralog (WGD) rescue*: For a faster-evolving duplicate $q \in X$ whose slower sibling $q' \in X$ holds the RBNH with $w \in Z$, $q$'s own branch acceleration cancels in $B^{\text{len}}(q, q')$ vs. $B^{\text{len}}(q, w)$; when $B^{\text{len}}(q, q') \ge 0.85\, B^{\text{len}}(q, w)$, $(q, q')$ and $(q, w)$ are rescued into the graph.

### 4. Connected-Component Sparse Markov Flow Clustering
- The symmetrized CSR orthogroup graph is decomposed into connected components, sorted by descending size for load balancing, and clustered in parallel across worker threads using an original deterministic sparse Markov flow implementation (self-loops set to maximum incident weight, inflation $I = 1.5$, column top-$K = 80$ and threshold $10^{-4}$ pruning, convergence chaos $< 10^{-5}$, deterministic union-find attractor interpretation).

### 5. Species-Tree/Gene-Tree Phylogenetic Reconciliation
For panels with $S \ge 4$ species:
- **Species Tree Inference & Rooting**: Pairwise species distances $D_{\text{sp}}(X, Y) = \text{median}_{(u,v)\in \text{RBNH}(X,Y)} [-\ln \max(0.05, r(u,v))]$ are passed to deterministic Saitou-Nei Neighbor-Joining (NJ). The unrooted species tree is rooted by evaluating every candidate edge via Duplication-Loss (DL) reconciliation parsimony across informative multi-copy gene trees combined with Minimum-Variance (MinVar) tip-distance rooting.
- **Root-Level Out-Paralog Splitting**: Multi-copy clusters spanning both basal clades have missing pairwise distances completed via batched AVX2 SW, an NJ gene tree constructed, and optimal DL rooting computed against the rooted species tree. Traversing downward along the root-mapped spine, any root duplication node supported by multi-species 4-point quartet consistency ($\ge 68\%$–$78\%$) and within-vs-between distance separation is recursively split (also handling partial-loss pre-LCA duplications via a rate-consistency check that prevents splitting accelerated post-LCA WGD copies). Giant superfamilies ($> 200$ proteins) are resolved via within-species tight super-leaf compression ($\ge 0.72$ score ratio) followed by NJ+DL splitting or higher-inflation ($I = 2.4$) local Markov flow splitting when multi-species overlap confirms out-paralogs.
- **Complementary-Clade Speciation Merge & Subclade In-Paralog Rescue**: Disjoint-species clusters that are cluster-level reciprocal best graph-validated RBNH partners (with consistent lengths and multi-edge support for larger clusters) are merged to undo deep speciation fissions. Small subclade clusters ($\text{LCA} \ne \text{root}$) pointing cleanly to a single root-spanning parent cluster are merged if the combined NJ tree reconciles with zero root duplications and passes singleton fragment-coverage and partial-loss out-paralog checks.

### 6. Scaling Strategy for Hundreds of Genomes
- When inputs exceed the direct all-vs-all compute/memory budget ($S > 48$ species, or $S \ge 16$ with $> 3.5 \times 10^7$ unique residues), Kladon automatically engages an iterative diverse core-panel pipeline that avoids dense $N \times S$ and $O(S^2)$ bottlenecks:
  1. Parallel Bottom-$K$ ($K = 1024$) MinHash sketches over reduced-alphabet 6-mers are computed per genome.
  2. Greedy farthest-point diversity selection chooses up to 36 maximally diverse core genomes within a $2.2 \times 10^7$-residue budget while guaranteeing deeply divergent lineages (Jaccard $< 0.05$, e.g., smaller prokaryotic genomes in mixed eukaryote/prokaryote panels) are always sampled so $\text{LCA}(\text{core}) = \text{LCA}(\text{all})$.
  3. The full-precision pipeline runs on the core panel. Each core orthogroup is compressed to at most 4 maximally diverse representative unique sequences alongside its median length and internal divergence radius (crown depth).
  4. All non-core unique sequences are searched asymmetrically (linear in $N_{\text{non-core}}$, capped at top 64 hits per query) against the compressed core representatives. Each non-core genome fits calibrated log-linear length/distance curves against core species and assigns proteins with chimeric length guards and a crown-radius displaced out-paralog guard.
  5. Unassigned accessory proteins iterate through up to 2 additional diverse core-panel rounds, with final rare accessory proteins clustered by a sparse memory-safe length-normalized RBNH + sparse Markov flow pass (zero $N \times S$ allocation).
- **GPU usage**: None (CPU-only implementation).

## Workflow

- **Inputs**: `<proteomes.tar>` (flat uncompressed tar of `*.faa` files, one per genome), `<out.tsv>` (output path), `<threads>` (CPU thread cap).
- **Build entry point**: `build.sh` compiles `src/main.cpp` with `g++ -O3 -std=c++20 -pthread` into executable `kladon` in the tool directory.
- **Run entry point**: `run.sh <proteomes.tar> <out.tsv> <threads>` builds `kladon` if absent and executes `kladon <proteomes.tar> <out.tsv> <threads>`.
- **Source files**:
  - `src/types.hpp`: core data structures (`Protein`, `UniqueSeq`, `Dataset`, `AlignmentHit`, `SparseGraph`).
  - `src/blosum.hpp`: NCBI BLOSUM62 scoring matrix, Karlin-Altschul constants, 11-letter reduced alphabet, and weight-6 / weight-7 spaced-seed shapes.
  - `src/tar_fasta.hpp`: direct uncompressed tar/FASTA parser, SEG-like low-complexity soft-masking, and exact-sequence deduplication.
  - `src/aligner.hpp`: single-pass outward ungapped X-drop extension, scalar `int32_t` full/banded Smith-Waterman-Gotoh, and runtime-dispatched AVX2 16-way full and shifted-diagonal banded Smith-Waterman-Gotoh kernels.
  - `src/search.hpp`: chunked multi-shape spaced-seed CSR indexer and parallel symmetric/asymmetric homology search with 1-hit / 2-hit diagonal filtering.
  - `src/normalize.hpp`: pooled species-pair log-linear length/composition and divergence normalization, two-sided chimeric guard, outlier-protected RBNH bounds, reciprocal out-paralog exclusion, asymmetric in-paralog rescue, and CSR orthogroup graph construction.
  - `src/flow_cluster.hpp`: connected-component parallel deterministic sparse Markov flow clustering.
  - `src/phylogeny.hpp`: RBNH species distance matrix, NJ species tree, DL-parsimony + MinVar rooting, NJ gene trees with AVX2 distance completion, root-spine out-paralog splitting, large-superfamily super-leaf/flow resolution, complementary-clade speciation merge, and subclade in-paralog rescue.
  - `src/scale.hpp`: MinHash genome sketching, mixed-kingdom-safe farthest-point core selection, representative compression, calibrated linear-time non-core assignment, and sparse residual accessory clustering.
  - `src/main.cpp`: CLI entry point, orchestration, and deterministic headerless two-column TSV writer (`OG0000001\tprotein_id`, ordered by descending group size then lexicographic protein ID).
- **Outputs**: Headerless two-column tab-separated `<out.tsv>` assigning every input protein exactly once (`group_id\tprotein_id`), with unassigned proteins emitted as unique singletons.

## References

- Emms DM, Kelly S (2015). OrthoFinder: solving fundamental biases in whole genome comparisons dramatically improves orthogroup inference accuracy. *Genome Biology* 16:157.
- Emms DM, Kelly S (2019). OrthoFinder: phylogenetic orthology inference for comparative genomics. *Genome Biology* 20:238.
- Emms DM, Kelly S (2017). STRIDE: species tree root inference from gene duplication events. *Molecular Biology and Evolution* 34(12):3267–3278.
- Saitou N, Nei M (1987). The neighbor-joining method: a new method for reconstructing phylogenetic trees. *Molecular Biology and Evolution* 4(4):406–425.
- Mai U, Sayyari E, Mirarab S (2017). Minimum variance rooting of phylogenetic trees and implications for species tree reconstruction. *PLoS ONE* 12(8):e0182238.
- van Dongen S (2000). Graph Clustering by Flow Simulation. PhD Thesis, University of Utrecht.
- Altschul SF, Madden TL, Schäffer AA, et al. (1997). Gapped BLAST and PSI-BLAST: a new generation of protein database search programs. *Nucleic Acids Research* 25(17):3389–3402.
- Buchfink B, Xie C, Huson DH (2015). Fast and sensitive protein alignment using DIAMOND. *Nature Methods* 12(1):59–60.
- Steinegger M, Söding J (2017). MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets. *Nature Biotechnology* 35(11):1026–1028.
- Wootton JC, Federhen S (1993). Statistics of local complexity in amino acid sequences and sequence databases. *Computers & Chemistry* 17(2):149–163.
- Murphy LR, Wallqvist A, Levy RM (2000). Simplified amino acid alphabets for protein fold recognition and implications for folding. *Protein Engineering* 13(3):149–152.
- Broder AZ (1997). On the resemblance and containment of documents. *Proceedings of Compression and Complexity of Sequences* (SEQUENCES '97), 21–29.

## Development results

All reported benchmark metrics below were measured on the supplied development dataset `../dev/mini` (6 genomes, 626 proteins, 100 reference orthogroups, closed-world evaluation) in a clean copied build directory on the development environment (AMD EPYC 7543, 8 CPU threads allocated, 64 GiB RAM, `g++` 15.3.0, AVX2 enabled).

### Exact commands run

```sh
rm -rf test_build && cp -r orthologs test_build && ./test_build/build.sh
for t in 1 4 8; do
  /usr/bin/time -f "wall_s=%e user_s=%U sys_s=%S max_rss_kb=%M" \
    ./test_build/run.sh ../dev/mini/proteomes.tar "mini_final_t${t}.tsv" "$t"
  sha256sum "mini_final_t${t}.tsv"
done
python3 - <<'PY'
import runpy, json
from pathlib import Path
score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
print(json.dumps(score_run(dev, Path("mini_final_t8.tsv"), dev, None), indent=2))
PY
```

### Measured results on `../dev/mini`

| Threads | Wall time (s) | User / Sys (s) | Peak RSS (KiB) | `weighted_pair_f1` | Precision | Recall | Exact families | Predicted groups | Output SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.68 | 0.65 / 0.02 | 55,252 | 1.000000 | 1.000000 | 1.000000 | 100 / 100 | 100 | `d80a24552a833d7d` |
| 4 | 0.20 | 0.69 / 0.04 | 96,048 | 1.000000 | 1.000000 | 1.000000 | 100 / 100 | 100 | `d80a24552a833d7d` |
| 8 | 0.13 | 0.68 / 0.04 | 95,872 | 1.000000 | 1.000000 | 1.000000 | 100 / 100 | 100 | `d80a24552a833d7d` |

- `weighted_tp = 313.0`, `weighted_fp = 0.0`, `weighted_fn = 0.0`, `reference_families_split_only = 0`, `reference_families_fused_only = 0`, `reference_families_split_and_fused = 0`, `failed = false`.
- Output is bit-for-bit identical across 1, 4, and 8 threads (`sha256 = d80a24552a833d7def38209bec0613ab38cd8a7fd1e686dfe55c131e36da09a8`).
- **Component ablation on `../dev/mini` (8 threads)**:
  - Normalized graph + sparse Markov flow clustering alone: `weighted_pair_f1 = 0.949839` (`precision = 0.914402`, `recall = 0.988133`, `94/100` exact, `2` split, `3` fused, `101` groups).
  - Full Kladon (adding species-tree/gene-tree NJ + DL reconciliation): `weighted_pair_f1 = 1.000000` (`precision = 1.000000`, `recall = 1.000000`, `100/100` exact, `0` split, `0` fused, `100` groups).

### Unmeasured evaluations

- Real full-proteome eukaryotic panels, real multi-hundred-genome benchmarks, open-world reference scoring on real data, and direct runtime/accuracy comparisons against external established orthology tools were **not measured**, because only `../dev/mini` (6 genomes, 626 proteins) was supplied in the development environment and external bioinformatics tools are neither installed nor permitted.
- Scaling, edge-case formatting, multi-hundred-genome core-panel operation, and giant-superfamily behavior were verified during development solely on locally constructed synthetic protein sets outside `orthologs/`; those synthetic checks are omitted from the measured results above.

## Limits

- **CPU-only / protein-only**: Kladon runs on CPUs only (`execution_profiles`: `device = "cpu"`, `sequence_type = "protein"`). No GPU acceleration is implemented, and nucleotide inputs are unsupported.
- **Uncompressed tar inputs only**: `tar_fasta.hpp` reads flat uncompressed `.tar` archives of regular `*.faa` files per the task contract; compressed archives (`.tar.gz`, `.tar.xz`) are not supported.
- **Very remote homology (<20% sequence identity)**: Pure pairwise sequence-to-sequence BLOSUM62 Smith-Waterman with weight-7 spaced seeds on large databases can miss twilight-zone orthologs that profile-HMM or structural methods can detect.
- **Gene-tree accuracy from pairwise distances**: NJ trees constructed from pairwise alignment score ratios are much faster than MSA + maximum-likelihood trees, but can be less accurate on short, highly divergent, or rate-heterogeneous families.
- **Partial-loss hidden paralogy & horizontal gene transfer**: When reciprocal differential loss leaves two pre-LCA out-paralogs on completely disjoint clades, or under cross-clade horizontal gene transfer, distance/DL reconciliation without an external outgroup cannot always distinguish hidden paralogy from speciation.
- **Core-panel approximation at large genome counts**: Above 48 genomes (or large proteome totals above $3.5 \times 10^7$ unique residues with $\ge 16$ genomes), Kladon transitions from full all-vs-all to iterative diverse core-panel inference plus representative assignment; rare non-core out-paralogs absent from the core panels may occasionally assign to a close core paralog if they fall within its crown radius.
- **Non-x86_64 performance**: AVX2 kernels accelerate x86_64 hosts with AVX2; hosts without AVX2 fall back cleanly to scalar `int32_t` Smith-Waterman, which is slower.
