// Boltz-2's symmetry correction for its confidence losses (boltz/data/mol.py: get_chain_symmetries,
// get_amino_acids_symmetries, minimum_lddt_symmetry_coords), on the trainer's layout: the truth the confidence head is
// scored against, chosen against the rollout sample by lDDT.
//
//   chain swaps   every chain in the crop may take the atoms of any chain of its entity with as many atoms (itself
//                 included); the combinations are itertools.product over the crop's chains in order, the first 1000,
//                 those sending no two chains to one, and at most 100 of them (a random sample beyond) - each scored by
//                 lDDT over the crop's atoms (cutoff 15 for every pair, resolved in the swapped truth, l != m) against
//                 the sample, the first best kept where more than 3 atoms are resolved
//   atom swaps    then greedily, a residue or molecule at a time - the standard ones first (const.ref_symmetries: ASP
//                 OD1/OD2, GLU OE1/OE2, PHE and TYR CD1/CD2 with CE1/CE2, a nucleotide OP1/OP2; nothing else, so
//                 not ARG's NH1/NH2), then the ligands and modified residues (their components' automorphisms) - the
//                 alternative whose lDDT over the residue's columns improves most, if any does
//
// The ligand and modified-residue alternatives are perms.txt's (make_of3_example.py: RDKit's self-matches of the CCD
// component, as Boltz-2's are of its CCD molecule); a standard residue's perms.txt entry is not read. Boltz-2's sample
// of 100 is Python's unseeded random.sample, so beyond 100 combinations the sample here is the trainer's own.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#include "of3perm.h"

namespace b2 {

struct SymReport { int combos = 0, chosen = -1; double lddt = -1; int atomSwaps = 0; };

// two sums over rows [0, n) on fixed parts, each part's added in order (the same sums on any machine)
template <class F> inline std::pair<double, double> sums2(size_t n, const F& f) {
  const int T = (int)std::min<size_t>(of3::LOSS_THREADS, std::max<size_t>(n, 1));
  std::vector<std::pair<double, double>> part(T, {0, 0});
  std::vector<std::thread> th;
  for (int t = 1; t < T; ++t) th.emplace_back([&, t] { part[t] = f(n * t / T, n * (t + 1) / T); });
  part[0] = f(0, n / T);
  for (auto& h : th) h.join();
  std::pair<double, double> s{0, 0};
  for (auto& p : part) { s.first += p.first; s.second += p.second; }
  return s;
}
// one lDDT term (lddt_dist): counted where the true distance is under 15
inline void lddtTerm(double dp, double dt, double& s, double& c) {
  if (!(dt < 15)) return;
  const double d = std::fabs(dt - dp);
  s += 0.25 * ((d < 0.5) + (d < 1) + (d < 2) + (d < 4)); c += 1;
}
inline double dist3(const std::vector<double>& x, size_t a, size_t b) {
  double d2 = 0; for (int k = 0; k < 3; ++k) { const double e = x[a * 3 + k] - x[b * 3 + k]; d2 += e * e; } return std::sqrt(d2);
}

namespace sym_detail {

// Exact binary cell width strictly above the 15 A cutoff so |x - y| < 15 always maps to adjacent cells (|dc| <= 1)
// with >50 million ULPs of IEEE-754 rounding margin across [-1e7, +1e7].
constexpr double GRID_CELL = 15.0625;
constexpr double INV_GRID_CELL = 1.0 / GRID_CELL;
constexpr double MAX_GRID_COORD = 1.0e7;
constexpr uint64_t EMPTY_CELL_KEY = ~uint64_t(0);

inline bool coordSafe(double v) {
  return std::isfinite(v) && std::fabs(v) <= MAX_GRID_COORD;
}

inline int32_t cellCoord(double v) {
  return (int32_t)std::floor(v * INV_GRID_CELL);
}

// Packs three signed 21-bit cell coordinates in [-1048576, +1048575] into bits 0..62 (bit 63 is always 0).
inline uint64_t packCell(int32_t cx, int32_t cy, int32_t cz) {
  constexpr int32_t BIAS = 1 << 20;
  return (uint64_t)(uint32_t)(cx + BIAS) |
         ((uint64_t)(uint32_t)(cy + BIAS) << 21) |
         ((uint64_t)(uint32_t)(cz + BIAS) << 42);
}

inline size_t hashKey64(uint64_t k, size_t mask) {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ULL;
  k ^= k >> 33;
  return (size_t)k & mask;
}

// Matches dist3's exact per-axis accumulation / FMA contraction structure.
inline double distSq3Ptr(const double* a, const double* b) {
  double d2 = 0;
  for (int k = 0; k < 3; ++k) {
    const double e = a[k] - b[k];
    d2 += e * e;
  }
  return d2;
}

struct Pt {
  double t[3];
  double p[3];
};

struct ScoreCounts {
  int64_t qPts = 0;  // integer quarter-points (4 * s); exact in double since 4 * A^2 << 2^53
  int64_t cnt = 0;   // integer pair count (c)
};

inline void scoreUnorderedPair(const Pt& a, const Pt& b, ScoreCounts& out) {
  const double d2 = distSq3Ptr(a.t, b.t);
  if (!(d2 < 225.0)) return;
  const double dt = std::sqrt(d2);
  if (!(dt < 15.0)) return;
  const double dp = std::sqrt(distSq3Ptr(a.p, b.p));
  const double d = std::fabs(dt - dp);
  const int64_t hits = (int64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
  out.qPts += 2 * hits;
  out.cnt += 2;
}

// Immutable CSR 3D spatial grid for fast intra-chain and inter-chain lDDT block scoring.
struct StaticVoxelGrid {
  size_t mask = 0;
  std::vector<uint64_t> slotKey;
  std::vector<uint32_t> slotCell;
  int numCells = 0;
  std::vector<int32_t> cellCx, cellCy, cellCz;
  std::vector<uint32_t> cellStart;
  std::vector<Pt> sortedPts;

  void build(const std::vector<Pt>& pts) {
    const size_t n = pts.size();
    size_t cap = 16;
    while (cap < n * 2) cap <<= 1;
    mask = cap - 1;
    slotKey.assign(cap, EMPTY_CELL_KEY);
    slotCell.assign(cap, 0);
    numCells = 0;
    cellCx.clear();
    cellCy.clear();
    cellCz.clear();

    std::vector<uint32_t> ptCell(n);
    std::vector<uint32_t> counts;
    counts.reserve(std::min<size_t>(n, 256));

    for (size_t i = 0; i < n; ++i) {
      const int32_t cx = cellCoord(pts[i].t[0]);
      const int32_t cy = cellCoord(pts[i].t[1]);
      const int32_t cz = cellCoord(pts[i].t[2]);
      const uint64_t key = packCell(cx, cy, cz);
      size_t s = hashKey64(key, mask);
      while (slotKey[s] != EMPTY_CELL_KEY && slotKey[s] != key) s = (s + 1) & mask;
      uint32_t cid;
      if (slotKey[s] == EMPTY_CELL_KEY) {
        cid = (uint32_t)numCells++;
        slotKey[s] = key;
        slotCell[s] = cid;
        cellCx.push_back(cx);
        cellCy.push_back(cy);
        cellCz.push_back(cz);
        counts.push_back(0);
      } else {
        cid = slotCell[s];
      }
      ptCell[i] = cid;
      ++counts[cid];
    }

    cellStart.resize((size_t)numCells + 1);
    cellStart[0] = 0;
    for (int c = 0; c < numCells; ++c) cellStart[c + 1] = cellStart[c] + counts[c];

    sortedPts.resize(n);
    std::vector<uint32_t> writePos(cellStart.begin(), cellStart.begin() + numCells);
    for (size_t i = 0; i < n; ++i) {
      sortedPts[writePos[ptCell[i]]++] = pts[i];
    }
  }

  int findCell(int32_t cx, int32_t cy, int32_t cz) const {
    const uint64_t key = packCell(cx, cy, cz);
    size_t s = hashKey64(key, mask);
    while (slotKey[s] != EMPTY_CELL_KEY) {
      if (slotKey[s] == key) return (int)slotCell[s];
      s = (s + 1) & mask;
    }
    return -1;
  }
};

struct BlockData {
  std::vector<Pt> pts;
  double minC[3] = {0, 0, 0};
  double maxC[3] = {0, 0, 0};
  bool gridSafe = true;
  bool hasGrid = false;
  StaticVoxelGrid grid;

  void init(const std::vector<size_t>& cropIdxs, int targetChain,
            const std::vector<std::vector<size_t>>& chainSlots,
            const size_t* atomInChain, const size_t* atomSlot,
            const of3::PermInput& P, const std::vector<double>& xp, bool wantGrid) {
    pts.clear();
    pts.reserve(cropIdxs.size());
    gridSafe = true;
    minC[0] = minC[1] = minC[2] = std::numeric_limits<double>::infinity();
    maxC[0] = maxC[1] = maxC[2] = -std::numeric_limits<double>::infinity();

    const auto& cSlots = chainSlots[targetChain];
    for (size_t idx : cropIdxs) {
      const size_t sa = cSlots[atomInChain[idx]];
      if (!(P.gm[sa] > 0)) continue;
      Pt pt;
      const size_t ps = atomSlot[idx];
      for (int k = 0; k < 3; ++k) {
        const double tv = P.xt[sa * 3 + k];
        pt.t[k] = tv;
        pt.p[k] = xp[ps * 3 + k];
        if (!coordSafe(tv)) gridSafe = false;
        else {
          if (tv < minC[k]) minC[k] = tv;
          if (tv > maxC[k]) maxC[k] = tv;
        }
      }
      pts.push_back(pt);
    }
    if (wantGrid && gridSafe && pts.size() > 48) {
      grid.build(pts);
      hasGrid = true;
    }
  }
};

inline ScoreCounts evalDiagCells(const StaticVoxelGrid& g, int c0, int c1) {
  static constexpr int POS_OFF[13][3] = {
      {0, 0, 1},
      {0, 1, -1}, {0, 1, 0}, {0, 1, 1},
      {1, -1, -1}, {1, -1, 0}, {1, -1, 1},
      {1, 0, -1},  {1, 0, 0},  {1, 0, 1},
      {1, 1, -1},  {1, 1, 0},  {1, 1, 1}
  };
  ScoreCounts sc;
  for (int c = c0; c < c1; ++c) {
    const uint32_t s0 = g.cellStart[c], s1 = g.cellStart[c + 1];
    for (uint32_t i = s0; i < s1; ++i) {
      const Pt& pi = g.sortedPts[i];
      for (uint32_t j = i + 1; j < s1; ++j) scoreUnorderedPair(pi, g.sortedPts[j], sc);
    }
    const int32_t cx = g.cellCx[c], cy = g.cellCy[c], cz = g.cellCz[c];
    for (int d = 0; d < 13; ++d) {
      const int nb = g.findCell(cx + POS_OFF[d][0], cy + POS_OFF[d][1], cz + POS_OFF[d][2]);
      if (nb < 0) continue;
      const uint32_t n0 = g.cellStart[nb], n1 = g.cellStart[nb + 1];
      for (uint32_t i = s0; i < s1; ++i) {
        const Pt& pi = g.sortedPts[i];
        for (uint32_t j = n0; j < n1; ++j) scoreUnorderedPair(pi, g.sortedPts[j], sc);
      }
    }
  }
  return sc;
}

inline ScoreCounts evalDiagBlock(const BlockData& b, bool allowInnerThreads) {
  const size_t n = b.pts.size();
  if (n < 2) return {};
  if (!b.gridSafe || !b.hasGrid) {
    ScoreCounts sc;
    for (size_t i = 0; i < n; ++i) {
      const Pt& pi = b.pts[i];
      for (size_t j = i + 1; j < n; ++j) scoreUnorderedPair(pi, b.pts[j], sc);
    }
    return sc;
  }
  const int nc = b.grid.numCells;
  if (!allowInnerThreads || of3::LOSS_THREADS <= 1 || nc < 16 || n < 2048) {
    return evalDiagCells(b.grid, 0, nc);
  }
  const int T = std::min<int>(of3::LOSS_THREADS, std::min<int>(nc, (int)(n / 1024)));
  std::vector<ScoreCounts> part(T);
  std::vector<std::thread> th;
  th.reserve(T - 1);
  for (int t = 1; t < T; ++t) {
    th.emplace_back([&, t] { part[t] = evalDiagCells(b.grid, (nc * t) / T, (nc * (t + 1)) / T); });
  }
  part[0] = evalDiagCells(b.grid, 0, nc / T);
  for (auto& h : th) h.join();
  ScoreCounts tot;
  for (int t = 0; t < T; ++t) { tot.qPts += part[t].qPts; tot.cnt += part[t].cnt; }
  return tot;
}

inline ScoreCounts evalOffBlock(const BlockData& a, const BlockData& b) {
  if (a.pts.empty() || b.pts.empty()) return {};
  if (a.gridSafe && b.gridSafe) {
    for (int k = 0; k < 3; ++k) {
      if (a.minC[k] - b.maxC[k] >= GRID_CELL || b.minC[k] - a.maxC[k] >= GRID_CELL) return {};
    }
  }
  if (!a.gridSafe || !b.gridSafe || (a.pts.size() * b.pts.size() <= 2304) || (!a.hasGrid && !b.hasGrid)) {
    ScoreCounts sc;
    for (const Pt& pa : a.pts) {
      if (a.gridSafe && b.gridSafe) {
        if (pa.t[0] < b.minC[0] - GRID_CELL || pa.t[0] > b.maxC[0] + GRID_CELL ||
            pa.t[1] < b.minC[1] - GRID_CELL || pa.t[1] > b.maxC[1] + GRID_CELL ||
            pa.t[2] < b.minC[2] - GRID_CELL || pa.t[2] > b.maxC[2] + GRID_CELL) continue;
      }
      for (const Pt& pb : b.pts) scoreUnorderedPair(pa, pb, sc);
    }
    return sc;
  }
  // Query the larger block's CSR grid with the smaller block's interface-slab atoms.
  const BlockData* qBlk = &a;
  const BlockData* gBlk = &b;
  if (!gBlk->hasGrid || (qBlk->hasGrid && qBlk->pts.size() > gBlk->pts.size())) {
    std::swap(qBlk, gBlk);
  }
  const StaticVoxelGrid& g = gBlk->grid;
  const double lo0 = gBlk->minC[0] - GRID_CELL, hi0 = gBlk->maxC[0] + GRID_CELL;
  const double lo1 = gBlk->minC[1] - GRID_CELL, hi1 = gBlk->maxC[1] + GRID_CELL;
  const double lo2 = gBlk->minC[2] - GRID_CELL, hi2 = gBlk->maxC[2] + GRID_CELL;
  ScoreCounts sc;
  for (const Pt& pq : qBlk->pts) {
    if (pq.t[0] < lo0 || pq.t[0] > hi0 || pq.t[1] < lo1 || pq.t[1] > hi1 || pq.t[2] < lo2 || pq.t[2] > hi2) continue;
    const int32_t cx = cellCoord(pq.t[0]), cy = cellCoord(pq.t[1]), cz = cellCoord(pq.t[2]);
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const int nb = g.findCell(cx + dx, cy + dy, cz + dz);
          if (nb < 0) continue;
          const uint32_t n0 = g.cellStart[nb], n1 = g.cellStart[nb + 1];
          for (uint32_t j = n0; j < n1; ++j) scoreUnorderedPair(pq, g.sortedPts[j], sc);
        }
      }
    }
  }
  return sc;
}

// Dynamic 3D voxel grid maintained in O(|idx|) per accepted residue/ligand atom swap.
struct DynamicAtomGrid {
  size_t mask = 0;
  std::vector<uint64_t> slotKey;
  std::vector<uint32_t> slotBucket;
  std::vector<std::vector<uint32_t>> buckets;
  std::vector<uint64_t> atomKey;
  bool valid = false;

  void build(size_t A, const std::vector<double>& xt, const std::vector<double>& gm) {
    valid = false;
    if (A <= 64) return;
    for (size_t i = 0; i < A; ++i) {
      if (!(gm[i] > 0)) continue;
      if (!coordSafe(xt[i * 3]) || !coordSafe(xt[i * 3 + 1]) || !coordSafe(xt[i * 3 + 2])) return;
    }
    size_t cap = 32;
    while (cap < A * 4) cap <<= 1;
    mask = cap - 1;
    slotKey.assign(cap, EMPTY_CELL_KEY);
    slotBucket.assign(cap, 0);
    buckets.clear();
    buckets.reserve(std::min<size_t>(A, 512));
    atomKey.assign(A, EMPTY_CELL_KEY);

    for (size_t i = 0; i < A; ++i) {
      if (!(gm[i] > 0)) continue;
      const uint64_t key = packCell(cellCoord(xt[i * 3]), cellCoord(xt[i * 3 + 1]), cellCoord(xt[i * 3 + 2]));
      atomKey[i] = key;
      buckets[ensureBucket(key)].push_back((uint32_t)i);
    }
    valid = true;
  }

  uint32_t ensureBucket(uint64_t key) {
    size_t s = hashKey64(key, mask);
    while (slotKey[s] != EMPTY_CELL_KEY && slotKey[s] != key) s = (s + 1) & mask;
    if (slotKey[s] == EMPTY_CELL_KEY) {
      const uint32_t b = (uint32_t)buckets.size();
      slotKey[s] = key;
      slotBucket[s] = b;
      buckets.emplace_back();
      return b;
    }
    return slotBucket[s];
  }

  int findBucket(uint64_t key) const {
    size_t s = hashKey64(key, mask);
    while (slotKey[s] != EMPTY_CELL_KEY) {
      if (slotKey[s] == key) return (int)slotBucket[s];
      s = (s + 1) & mask;
    }
    return -1;
  }

  void updateAtom(size_t i, const std::vector<double>& xt, const std::vector<double>& gm) {
    if (!valid) return;
    const uint64_t oldKey = atomKey[i];
    const uint64_t newKey = (gm[i] > 0)
        ? packCell(cellCoord(xt[i * 3]), cellCoord(xt[i * 3 + 1]), cellCoord(xt[i * 3 + 2]))
        : EMPTY_CELL_KEY;
    if (oldKey == newKey) return;
    if (oldKey != EMPTY_CELL_KEY) {
      const int bOld = findBucket(oldKey);
      if (bOld >= 0) {
        auto& vec = buckets[bOld];
        for (size_t k = 0; k < vec.size(); ++k) {
          if (vec[k] == (uint32_t)i) {
            vec[k] = vec.back();
            vec.pop_back();
            break;
          }
        }
      }
    }
    atomKey[i] = newKey;
    if (newKey != EMPTY_CELL_KEY) {
      buckets[ensureBucket(newKey)].push_back((uint32_t)i);
    }
  }
};

struct StdSwapPair { const char* a; const char* b; };
inline int stdResidueSwaps(const std::string& res, const StdSwapPair*& outPairs) {
  static constexpr StdSwapPair ASP_P[2] = {{"OD1", "OD2"}, {"OD2", "OD1"}};
  static constexpr StdSwapPair GLU_P[2] = {{"OE1", "OE2"}, {"OE2", "OE1"}};
  static constexpr StdSwapPair RING_P[4] = {{"CD1", "CD2"}, {"CD2", "CD1"}, {"CE1", "CE2"}, {"CE2", "CE1"}};
  static constexpr StdSwapPair NUC_P[2] = {{"OP1", "OP2"}, {"OP2", "OP1"}};
  const size_t len = res.size();
  if (len == 1) {
    const char c = res[0];
    if (c == 'A' || c == 'G' || c == 'C' || c == 'U') { outPairs = NUC_P; return 2; }
    return 0;
  }
  if (len == 2) {
    if (res[0] == 'D' && (res[1] == 'A' || res[1] == 'G' || res[1] == 'C' || res[1] == 'T')) {
      outPairs = NUC_P;
      return 2;
    }
    return 0;
  }
  if (len == 3) {
    if (res == "ASP") { outPairs = ASP_P; return 2; }
    if (res == "GLU") { outPairs = GLU_P; return 2; }
    if (res == "PHE" || res == "TYR") { outPairs = RING_P; return 4; }
  }
  return 0;
}

struct PairIntHash {
  size_t operator()(const std::pair<int, int>& p) const noexcept {
    uint64_t k = ((uint64_t)(uint32_t)p.first << 32) | (uint64_t)(uint32_t)p.second;
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return (size_t)k;
  }
};

}  // namespace sym_detail

// P: the chain-cropped entry (of3perm.h's); keep: the crop's tokens in P; xp: the sample in the crop's dense layout;
// standard[k]: crop token k's residue name for a standard residue (the twenty, UNK, A G C U N, DA DG DC DT DN), "" for a
// ligand or a modified residue - a standard one swaps only by the table (and most have nothing to swap), the others by
// their perms.txt alternatives. Writes the truth in the crop's dense layout.
inline SymReport symmetryTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                               const std::vector<std::string>& standard, std::mt19937_64& gen,
                               std::vector<double>& xtOut, std::vector<double>& gmOut) {
  SymReport rep;
  const int D = P.dense, m = (int)keep.size();
  // the chains, in P's order, and each chain's existing atom slots (flat, matching Boltz-2's atom_idx + offset)
  std::vector<int> chainOf(P.n), count, ent;
  std::vector<std::vector<size_t>> chainSlots;
  std::vector<size_t> atomInChain((size_t)P.n * D, 0);
  for (int t = 0; t < P.n; ++t) {
    if (t == 0 || P.asym[t] != P.asym[t - 1]) { count.push_back(0); ent.push_back(P.ent[t]); chainSlots.emplace_back(); }
    chainOf[t] = (int)count.size() - 1;
    for (int s = 0; s < D; ++s) {
      const size_t slot = (size_t)t * D + s;
      if (!P.name[slot].empty()) {
        atomInChain[slot] = chainSlots.back().size();
        chainSlots.back().push_back(slot);
        ++count.back();
      }
    }
  }
  const int nc = (int)count.size();
  // the crop's atoms, in its order: the crop slot, its chain, its flat index within the chain, the dense slot
  struct At { size_t slot; int chain; size_t inChain; int s; };
  std::vector<At> atoms;
  std::vector<size_t> atomSlotVec, atomInChainVec;
  std::vector<char> inCrop(nc, 0);
  std::vector<size_t> tokenStart(m + 1, 0);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k], c = chainOf[t];
    inCrop[c] = 1;
    tokenStart[k] = atoms.size();
    for (int s = 0; s < D; ++s) {
      const size_t slot = (size_t)t * D + s;
      if (!P.name[slot].empty()) {
        atoms.push_back({(size_t)k * D + s, c, atomInChain[slot], s});
        atomSlotVec.push_back((size_t)k * D + s);
        atomInChainVec.push_back(atomInChain[slot]);
      }
    }
  }
  tokenStart[m] = atoms.size();
  const size_t A = atoms.size();
  auto source = [&](const At& a, int to) { return chainSlots[to][a.inChain]; };

  // the combinations: product over the crop's chains of their swaps
  std::vector<int> cropChains;
  std::vector<int> chainToCropIdx(nc, -1);
  for (int c = 0; c < nc; ++c) {
    if (inCrop[c]) {
      chainToCropIdx[c] = (int)cropChains.size();
      cropChains.push_back(c);
    }
  }
  const size_t K = cropChains.size();
  std::vector<std::vector<size_t>> cropChainAtoms(K);
  for (size_t i = 0; i < A; ++i) cropChainAtoms[chainToCropIdx[atoms[i].chain]].push_back(i);

  std::vector<std::vector<int>> options(K);
  for (size_t a = 0; a < K; ++a) {
    const int c = cropChains[a];
    for (int j = 0; j < nc; ++j) if (ent[j] == ent[c] && count[j] == count[c]) options[a].push_back(j);
  }
  std::vector<std::vector<int>> combos;
  {
    std::vector<size_t> at(K, 0);
    std::vector<int> pick(K);
    std::vector<uint32_t> seenChain(nc, 0);
    uint32_t stamp = 0;
    for (int seen = 0; seen < 1000; ++seen) {
      ++stamp;
      bool unique = true;
      for (size_t i = 0; i < K; ++i) {
        const int v = options[i][at[i]];
        pick[i] = v;
        if (seenChain[v] == stamp) unique = false;
        seenChain[v] = stamp;
      }
      if (unique) combos.push_back(pick);
      size_t i = K;  // (itertools.product: the last position fastest)
      while (i > 0 && ++at[i - 1] == options[i - 1].size()) at[--i] = 0;
      if (i == 0) break;
    }
  }
  if (combos.size() > 100) { std::shuffle(combos.begin(), combos.end(), gen); combos.resize(100); }
  rep.combos = (int)combos.size();

  // Score combinations via memoized (cropChain, truthChain) diagonal and off-diagonal blocks.
  std::vector<int> bestToVec(nc, -1);
  for (int c : cropChains) bestToVec[c] = c;

  if (A > 0 && !combos.empty() && K > 0) {
    const size_t nSlotStates = K * (size_t)nc;
    std::vector<int> stateId(nSlotStates, -1);
    struct StateRef { size_t a; int u; };
    std::vector<StateRef> states;
    std::vector<uint8_t> stateNeedsGrid(nSlotStates, 0);

    // Precompute resolved count per (a, u) appearing in combos so combos with resolved <= 3 are skipped early.
    std::vector<size_t> stateResolved(nSlotStates, SIZE_MAX);
    std::vector<size_t> comboResolved(combos.size(), 0);
    size_t validCombos = 0;
    for (size_t ci = 0; ci < combos.size(); ++ci) {
      size_t res = 0;
      for (size_t a = 0; a < K; ++a) {
        const int u = combos[ci][a];
        const size_t sk = a * (size_t)nc + (size_t)u;
        if (stateResolved[sk] == SIZE_MAX) {
          size_t cntRes = 0;
          const auto& cSlots = chainSlots[u];
          for (size_t idx : cropChainAtoms[a]) cntRes += (P.gm[cSlots[atomInChainVec[idx]]] > 0);
          stateResolved[sk] = cntRes;
        }
        res += stateResolved[sk];
      }
      comboResolved[ci] = res;
      if (res > 3) {
        ++validCombos;
        for (size_t a = 0; a < K; ++a) {
          const int u = combos[ci][a];
          const size_t sk = a * (size_t)nc + (size_t)u;
          if (stateId[sk] < 0) {
            stateId[sk] = (int)states.size();
            states.push_back({a, u});
          }
          if (stateResolved[sk] > 48) stateNeedsGrid[sk] = 1;
        }
      }
    }

    if (validCombos > 0) {
      const size_t nStates = states.size();
      std::vector<sym_detail::BlockData> blocks(nStates);
      for (size_t sid = 0; sid < nStates; ++sid) {
        const size_t a = states[sid].a;
        const int u = states[sid].u;
        const size_t sk = a * (size_t)nc + (size_t)u;
        blocks[sid].init(cropChainAtoms[a], u, chainSlots, atomInChainVec.data(), atomSlotVec.data(),
                         P, xp, stateNeedsGrid[sk] != 0);
      }

      // Deduplicate off-diagonal block pairs (sidA, sidB) with a < b across valid combos.
      std::vector<int> offPairId(nStates * nStates, -1);
      std::vector<std::pair<int, int>> offPairs;
      offPairs.reserve(validCombos * K * (K - 1) / 2);
      for (size_t ci = 0; ci < combos.size(); ++ci) {
        if (comboResolved[ci] <= 3) continue;
        for (size_t a = 0; a < K; ++a) {
          const int sidA = stateId[a * (size_t)nc + (size_t)combos[ci][a]];
          for (size_t b = a + 1; b < K; ++b) {
            const int sidB = stateId[b * (size_t)nc + (size_t)combos[ci][b]];
            const size_t pk = (size_t)sidA * nStates + (size_t)sidB;
            if (offPairId[pk] < 0) {
              offPairId[pk] = (int)offPairs.size();
              offPairs.push_back({sidA, sidB});
            }
          }
        }
      }

      const size_t nDiag = nStates, nOff = offPairs.size(), totalTasks = nDiag + nOff;
      std::vector<sym_detail::ScoreCounts> diagScores(nDiag), offScores(nOff);

      size_t workEst = 0;
      for (size_t sid = 0; sid < nDiag; ++sid) workEst += blocks[sid].pts.size();
      for (const auto& [sidA, sidB] : offPairs) {
        const auto& bA = blocks[sidA];
        const auto& bB = blocks[sidB];
        if (bA.pts.empty() || bB.pts.empty()) continue;
        if (bA.gridSafe && bB.gridSafe) {
          if (bA.minC[0] - bB.maxC[0] >= sym_detail::GRID_CELL || bB.minC[0] - bA.maxC[0] >= sym_detail::GRID_CELL ||
              bA.minC[1] - bB.maxC[1] >= sym_detail::GRID_CELL || bB.minC[1] - bA.maxC[1] >= sym_detail::GRID_CELL ||
              bA.minC[2] - bB.maxC[2] >= sym_detail::GRID_CELL || bB.minC[2] - bA.maxC[2] >= sym_detail::GRID_CELL) continue;
        }
        workEst += std::min(bA.pts.size(), bB.pts.size());
      }

      if (totalTasks == 1) {
        diagScores[0] = sym_detail::evalDiagBlock(blocks[0], true);
      } else {
        const int T = (workEst < 8192)
            ? 1
            : (int)std::min<size_t>(of3::LOSS_THREADS, std::min<size_t>(totalTasks, workEst / 4096));
        auto runSlice = [&](size_t t0, size_t t1) {
          for (size_t task = t0; task < t1; ++task) {
            if (task < nDiag) {
              diagScores[task] = sym_detail::evalDiagBlock(blocks[task], T == 1);
            } else {
              const auto [sidA, sidB] = offPairs[task - nDiag];
              offScores[task - nDiag] = sym_detail::evalOffBlock(blocks[sidA], blocks[sidB]);
            }
          }
        };
        if (T <= 1) {
          runSlice(0, totalTasks);
        } else {
          std::vector<std::thread> th;
          th.reserve(T - 1);
          for (int t = 1; t < T; ++t) {
            th.emplace_back([&, t] { runSlice((totalTasks * (size_t)t) / (size_t)T, (totalTasks * (size_t)(t + 1)) / (size_t)T); });
          }
          runSlice(0, totalTasks / (size_t)T);
          for (auto& h : th) h.join();
        }
      }

      for (size_t ci = 0; ci < combos.size(); ++ci) {
        if (comboResolved[ci] <= 3) continue;
        int64_t qTot = 0, cTot = 0;
        for (size_t a = 0; a < K; ++a) {
          const int sidA = stateId[a * (size_t)nc + (size_t)combos[ci][a]];
          qTot += diagScores[sidA].qPts;
          cTot += diagScores[sidA].cnt;
          for (size_t b = a + 1; b < K; ++b) {
            const int sidB = stateId[b * (size_t)nc + (size_t)combos[ci][b]];
            const int pid = offPairId[(size_t)sidA * nStates + (size_t)sidB];
            qTot += offScores[pid].qPts;
            cTot += offScores[pid].cnt;
          }
        }
        const double l = (1e-10 + 0.25 * (double)qTot) / (1e-10 + (double)cTot);
        if (l > rep.lddt) {
          rep.lddt = l;
          rep.chosen = (int)ci;
        }
      }
      if (rep.chosen >= 0) {
        for (size_t a = 0; a < K; ++a) bestToVec[cropChains[a]] = combos[rep.chosen][a];
      }
    }
  }

  // Materialize the chosen chain-swapped truth once.
  std::vector<double> xt(A * 3), gm(A);
  for (size_t i = 0; i < A; ++i) {
    const size_t sa = source(atoms[i], bestToVec[atoms[i].chain]);
    for (int k = 0; k < 3; ++k) xt[i * 3 + k] = P.xt[sa * 3 + k];
    gm[i] = P.gm[sa];
  }

  // the atom swaps: each a list of alternatives, an alternative a list of (i, j) - atom i takes atom j's truth
  using Alt = std::vector<std::pair<size_t, size_t>>;
  std::vector<std::vector<Alt>> groups;
  auto atomOf = [&](size_t a0, size_t a1, const char* nm) -> long {
    for (size_t i = a0; i < a1; ++i) {
      const At& a = atoms[i];
      if (P.name[(size_t)keep[(a.slot / D)] * D + a.s] == nm) return (long)i;
    }
    return -1;
  };
  for (int k = 0; k < m; ++k) {
    const sym_detail::StdSwapPair* pairs = nullptr;
    const int nPairs = sym_detail::stdResidueSwaps(standard[k], pairs);
    if (nPairs == 0) continue;
    Alt a;
    a.reserve((size_t)nPairs);
    bool ok = true;
    for (int p = 0; p < nPairs; ++p) {
      const long i = atomOf(tokenStart[k], tokenStart[k + 1], pairs[p].a);
      const long j = atomOf(tokenStart[k], tokenStart[k + 1], pairs[p].b);
      if (i < 0 || j < 0) { ok = false; break; }
      a.push_back({(size_t)i, (size_t)j});
    }
    if (ok) groups.push_back({std::move(a)});
  }

  // the ligands and modified residues: a molecule (asym, residue) a group, first appearance in the crop's order; an
  // alternative's atom pairs where every alternative names an atom the crop has (slice_valid_index)
  // The featuriser can move a residue to another chain. Truth atoms and perms.txt use its original chain.
  const auto& chainKey = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  auto component = [&](int t) { return std::make_pair(chainKey[t], P.ri[t]); };

  // Pre-group non-standard crop tokens by component in O(m) while preserving first-appearance crop order.
  std::unordered_map<std::pair<int, int>, size_t, sym_detail::PairIntHash> molToGroup;
  std::vector<std::vector<int>> molCropTokens;
  for (int k = 0; k < m; ++k) {
    if (!standard[k].empty()) continue;
    const auto mol = component(keep[k]);
    auto [it, inserted] = molToGroup.emplace(mol, molCropTokens.size());
    if (inserted) molCropTokens.emplace_back();
    molCropTokens[it->second].push_back(k);
  }

  for (const auto& tokList : molCropTokens) {
    std::unordered_map<std::string, size_t> byName;  // the molecule's atoms in the crop
    int gtTok = -1;
    for (int k2 : tokList) {
      for (size_t i = tokenStart[k2]; i < tokenStart[k2 + 1]; ++i) {
        const size_t sa = source(atoms[i], bestToVec[atoms[i].chain]);
        if (gtTok < 0) gtTok = (int)(sa / D);
        byName[P.name[sa]] = i;
      }
    }
    if (gtTok < 0) continue;
    auto pit = P.perms.find(component(gtTok));
    if (pit == P.perms.end()) continue;
    const auto& namings = pit->second;
    if (namings.empty() || namings[0].empty()) continue;
    // Reject malformed rows before they can remove columns from valid alternatives.
    const auto& ref = namings[0];
    const size_t width = ref.size();
    std::unordered_map<std::string, size_t> refIdx;
    refIdx.reserve(width * 2);
    for (size_t q = 0; q < width; ++q) refIdx.emplace(ref[q], q);
    if (refIdx.size() != width) continue;

    std::vector<const std::vector<std::string>*> valid{&ref};
    std::vector<uint32_t> rowSeen(width, 0);
    for (size_t r = 1; r < namings.size(); ++r) {
      if (namings[r].size() != width) continue;
      bool permOk = true;
      for (size_t q = 0; q < width; ++q) {
        auto it = refIdx.find(namings[r][q]);
        if (it == refIdx.end() || rowSeen[it->second] == (uint32_t)r) { permOk = false; break; }
        rowSeen[it->second] = (uint32_t)r;
      }
      if (permOk) valid.push_back(&namings[r]);
    }
    std::vector<size_t> cols;
    std::vector<uint8_t> isRetained(width, 0);
    std::vector<size_t> refCropAtom(width, 0);
    for (size_t q = 0; q < width; ++q) {
      auto baseIt = byName.find(ref[q]);
      if (baseIt == byName.end()) continue;
      bool all = true;
      for (size_t vi = 1; vi < valid.size(); ++vi) {
        if (!byName.count((*valid[vi])[q])) { all = false; break; }
      }
      if (all) {
        cols.push_back(q);
        isRetained[q] = 1;
        refCropAtom[q] = baseIt->second;
      }
    }
    if (cols.empty()) continue;
    std::vector<Alt> alts;
    for (const auto* nm : valid) {
      // A full permutation is still one on the crop only if every source is also a destination. (Boltz-2 itself scores the others
      // too, two atoms then taking one atom's place: a departure from it.)
      bool closed = true;
      for (size_t q : cols) {
        if (!isRetained[refIdx.at((*nm)[q])]) { closed = false; break; }
      }
      if (!closed) continue;
      Alt a;
      a.reserve(cols.size());
      for (size_t q : cols) a.push_back({refCropAtom[q], byName.at((*nm)[q])});
      alts.push_back(std::move(a));
    }
    groups.push_back(std::move(alts));
  }

  if (!groups.empty() && A > 0) {
    sym_detail::DynamicAtomGrid atomGrid;
    atomGrid.build(A, xt, gm);
    std::vector<uint32_t> seenAtom(A, 0);
    uint32_t stamp = 0;
    std::vector<size_t> idx, touched, nearR;
    std::vector<double> savedXt, savedGm, dpLocal;

    for (const auto& alts : groups) {
      if (alts.empty()) continue;
      idx.clear();
      touched.clear();
      ++stamp;
      for (const auto& a : alts) {
        for (auto [i, j] : a) {
          if (seenAtom[i] != stamp) { seenAtom[i] = stamp; idx.push_back(i); touched.push_back(i); }
        }
      }
      if (idx.empty()) continue;
      std::sort(idx.begin(), idx.end());
      for (const auto& a : alts) {
        for (auto [i, j] : a) {
          (void)i;
          if (seenAtom[j] != stamp) { seenAtom[j] = stamp; touched.push_back(j); }
        }
      }

      nearR.clear();
      if (!atomGrid.valid) {
        nearR.resize(A);
        for (size_t r = 0; r < A; ++r) nearR[r] = r;
      } else {
        ++stamp;
        for (size_t q : idx) { seenAtom[q] = stamp; nearR.push_back(q); }
        double minT[3] = {std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::infinity()};
        double maxT[3] = {-std::numeric_limits<double>::infinity(),
                          -std::numeric_limits<double>::infinity(),
                          -std::numeric_limits<double>::infinity()};
        bool anyResolvedTouched = false;
        for (size_t u : touched) {
          if (!(gm[u] > 0)) continue;
          anyResolvedTouched = true;
          for (int k = 0; k < 3; ++k) {
            const double v = xt[u * 3 + k];
            if (v < minT[k]) minT[k] = v;
            if (v > maxT[k]) maxT[k] = v;
          }
        }
        if (anyResolvedTouched) {
          const double lo0 = minT[0] - sym_detail::GRID_CELL, hi0 = maxT[0] + sym_detail::GRID_CELL;
          const double lo1 = minT[1] - sym_detail::GRID_CELL, hi1 = maxT[1] + sym_detail::GRID_CELL;
          const double lo2 = minT[2] - sym_detail::GRID_CELL, hi2 = maxT[2] + sym_detail::GRID_CELL;
          const int32_t cx0 = sym_detail::cellCoord(lo0), cx1 = sym_detail::cellCoord(hi0);
          const int32_t cy0 = sym_detail::cellCoord(lo1), cy1 = sym_detail::cellCoord(hi1);
          const int32_t cz0 = sym_detail::cellCoord(lo2), cz1 = sym_detail::cellCoord(hi2);
          for (int32_t cx = cx0; cx <= cx1; ++cx) {
            for (int32_t cy = cy0; cy <= cy1; ++cy) {
              for (int32_t cz = cz0; cz <= cz1; ++cz) {
                const int b = atomGrid.findBucket(sym_detail::packCell(cx, cy, cz));
                if (b < 0) continue;
                for (uint32_t r : atomGrid.buckets[b]) {
                  if (seenAtom[r] == stamp) continue;
                  const double* xr = &xt[(size_t)r * 3];
                  if (xr[0] < lo0 || xr[0] > hi0 || xr[1] < lo1 || xr[1] > hi1 || xr[2] < lo2 || xr[2] > hi2) continue;
                  bool withinAny = false;
                  for (size_t u : touched) {
                    if (gm[u] > 0 && sym_detail::distSq3Ptr(xr, &xt[u * 3]) < 225.0) {
                      withinAny = true;
                      break;
                    }
                  }
                  if (withinAny) {
                    seenAtom[r] = stamp;
                    nearR.push_back((size_t)r);
                  }
                }
              }
            }
          }
        }
      }

      const size_t nNear = nearR.size(), nIdx = idx.size();
      dpLocal.resize(nNear * nIdx);
      for (size_t ni = 0; ni < nNear; ++ni) {
        const size_t sR = atomSlotVec[nearR[ni]];
        for (size_t qi = 0; qi < nIdx; ++qi) {
          const size_t sQ = atomSlotVec[idx[qi]];
          dpLocal[ni * nIdx + qi] = (nearR[ni] == idx[qi]) ? 0.0 : dist3(xp, sR, sQ);
        }
      }

      auto subLddtCur = [&]() -> double {
        int64_t qPts = 0, cnt = 0;
        for (size_t ni = 0; ni < nNear; ++ni) {
          const size_t r = nearR[ni];
          if (!(gm[r] > 0)) continue;
          const double* xr = &xt[r * 3];
          const double* dpRow = &dpLocal[ni * nIdx];
          for (size_t qi = 0; qi < nIdx; ++qi) {
            const size_t q = idx[qi];
            if (q == r || !(gm[q] > 0)) continue;
            const double d2 = sym_detail::distSq3Ptr(xr, &xt[q * 3]);
            if (!(d2 < 225.0)) continue;
            const double dt = std::sqrt(d2);
            if (!(dt < 15.0)) continue;
            const double d = std::fabs(dt - dpRow[qi]);
            qPts += (int64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
            cnt += 1;
          }
        }
        return (1e-10 + 0.25 * (double)qPts) / (1e-10 + (double)cnt);
      };

      // Save touched truth slots so each alternative can be evaluated in place without O(A) copies.
      savedXt.resize(touched.size() * 3);
      savedGm.resize(touched.size());
      for (size_t ti = 0; ti < touched.size(); ++ti) {
        const size_t u = touched[ti];
        savedXt[ti * 3 + 0] = xt[u * 3 + 0];
        savedXt[ti * 3 + 1] = xt[u * 3 + 1];
        savedXt[ti * 3 + 2] = xt[u * 3 + 2];
        savedGm[ti] = gm[u];
      }
      auto findTouched = [&](size_t u) -> size_t {
        for (size_t ti = 0; ti < touched.size(); ++ti) if (touched[ti] == u) return ti;
        return 0;
      };

      const double cur = subLddtCur();
      double bestGain = 0;
      long bestAlt = -1;
      for (size_t ai = 0; ai < alts.size(); ++ai) {
        for (auto [i, j] : alts[ai]) {
          const size_t tj = findTouched(j);
          xt[i * 3 + 0] = savedXt[tj * 3 + 0];
          xt[i * 3 + 1] = savedXt[tj * 3 + 1];
          xt[i * 3 + 2] = savedXt[tj * 3 + 2];
          gm[i] = savedGm[tj];
        }
        const double gain = subLddtCur() - cur;
        if (gain > bestGain) { bestGain = gain; bestAlt = (long)ai; }
        for (size_t ti = 0; ti < touched.size(); ++ti) {
          const size_t u = touched[ti];
          xt[u * 3 + 0] = savedXt[ti * 3 + 0];
          xt[u * 3 + 1] = savedXt[ti * 3 + 1];
          xt[u * 3 + 2] = savedXt[ti * 3 + 2];
          gm[u] = savedGm[ti];
        }
      }
      if (bestAlt >= 0) {
        for (auto [i, j] : alts[(size_t)bestAlt]) {
          const size_t tj = findTouched(j);
          xt[i * 3 + 0] = savedXt[tj * 3 + 0];
          xt[i * 3 + 1] = savedXt[tj * 3 + 1];
          xt[i * 3 + 2] = savedXt[tj * 3 + 2];
          gm[i] = savedGm[tj];
        }
        for (size_t q : idx) atomGrid.updateAtom(q, xt, gm);
        ++rep.atomSwaps;
      }
    }
  }

  xtOut.assign((size_t)m * D * 3, 0); gmOut.assign((size_t)m * D, 0);
  for (size_t i = 0; i < A; ++i) {
    for (int k = 0; k < 3; ++k) xtOut[atoms[i].slot * 3 + k] = xt[i * 3 + k];
    gmOut[atoms[i].slot] = gm[i];
  }
  return rep;
}

}  // namespace b2

namespace b2 {
// a crop token's standard residue name (symmetryTruth's `standard`), from AF3's aatype and the token's kind
inline std::string standardName(int aatype, bool dna, bool ligand, bool modified) {
  static const char* NAMES[] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
                                "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK", "-", "A", "G", "C", "U", "DA", "DG",
                                "DC", "DT", "N"};
  if (ligand || modified || aatype < 0 || aatype > 30 || aatype == 21) return "";
  if (aatype == 30) return dna ? "DN" : "N";
  return NAMES[aatype];
}
}  // namespace b2
