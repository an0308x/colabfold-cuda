// Differential 0-ULP parity, adversarial edge-case, RNG-sync, and performance benchmark suite for grad/boltz2sym.h.
#include "boltz2sym.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// Verbatim baseline b2::symmetryTruth from origin/faster (6ed40a56) for exact 0-ULP differential testing.
namespace ref_b2 {

struct SymReport { int combos = 0, chosen = -1; double lddt = -1; int atomSwaps = 0; };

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
inline void lddtTerm(double dp, double dt, double& s, double& c) {
  if (!(dt < 15)) return;
  const double d = std::fabs(dt - dp);
  s += 0.25 * ((d < 0.5) + (d < 1) + (d < 2) + (d < 4)); c += 1;
}
inline double dist3(const std::vector<double>& x, size_t a, size_t b) {
  double d2 = 0; for (int k = 0; k < 3; ++k) { const double e = x[a * 3 + k] - x[b * 3 + k]; d2 += e * e; } return std::sqrt(d2);
}

inline SymReport symmetryTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                               const std::vector<std::string>& standard, std::mt19937_64& gen,
                               std::vector<double>& xtOut, std::vector<double>& gmOut) {
  SymReport rep;
  const int D = P.dense, m = (int)keep.size();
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
  struct At { size_t slot; int chain; size_t inChain; int s; };
  std::vector<At> atoms;
  std::vector<char> inCrop(nc, 0);
  std::vector<size_t> tokenStart(m + 1, 0);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k], c = chainOf[t];
    inCrop[c] = 1;
    tokenStart[k] = atoms.size();
    for (int s = 0; s < D; ++s) {
      const size_t slot = (size_t)t * D + s;
      if (!P.name[slot].empty()) atoms.push_back({(size_t)k * D + s, c, atomInChain[slot], s});
    }
  }
  tokenStart[m] = atoms.size();
  const size_t A = atoms.size();
  auto source = [&](const At& a, int to) { return chainSlots[to][a.inChain]; };
  std::vector<int> cropChains; for (int c = 0; c < nc; ++c) if (inCrop[c]) cropChains.push_back(c);
  std::vector<std::vector<int>> options;
  for (int c : cropChains) {
    std::vector<int> o; for (int j = 0; j < nc; ++j) if (ent[j] == ent[c] && count[j] == count[c]) o.push_back(j);
    options.push_back(o);
  }
  std::vector<std::vector<int>> combos;
  {
    std::vector<size_t> at(options.size(), 0);
    for (int seen = 0; seen < 1000; ++seen) {
      std::vector<int> pick(options.size());
      for (size_t i = 0; i < options.size(); ++i) pick[i] = options[i][at[i]];
      std::vector<int> sorted = pick; std::sort(sorted.begin(), sorted.end());
      if (std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end()) combos.push_back(pick);
      size_t i = options.size();
      while (i > 0 && ++at[i - 1] == options[i - 1].size()) at[--i] = 0;
      if (i == 0) break;
    }
  }
  if (combos.size() > 100) { std::shuffle(combos.begin(), combos.end(), gen); combos.resize(100); }
  rep.combos = (int)combos.size();
  std::vector<double> dp(A * A);
  sums2(A, [&](size_t i0, size_t i1) {
    for (size_t i = i0; i < i1; ++i) for (size_t j = 0; j < A; ++j) dp[i * A + j] = dist3(xp, atoms[i].slot, atoms[j].slot);
    return std::pair<double, double>{0, 0};
  });
  std::vector<double> xt(A * 3), gm(A);
  auto fill = [&](const std::vector<size_t>& src) {
    for (size_t i = 0; i < A; ++i) { for (int k = 0; k < 3; ++k) xt[i * 3 + k] = P.xt[src[i] * 3 + k]; gm[i] = P.gm[src[i]]; }
  };
  std::vector<size_t> src(A);
  for (size_t i = 0; i < A; ++i) src[i] = source(atoms[i], atoms[i].chain);
  fill(src);
  std::map<int, int> bestTo;
  for (int c : cropChains) bestTo[c] = c;
  std::vector<double> xc(A * 3), gc(A);
  for (size_t ci = 0; ci < combos.size(); ++ci) {
    std::map<int, int> to; for (size_t i = 0; i < cropChains.size(); ++i) to[cropChains[i]] = combos[ci][i];
    size_t resolved = 0;
    for (size_t i = 0; i < A; ++i) {
      const size_t sa = source(atoms[i], to[atoms[i].chain]);
      for (int k = 0; k < 3; ++k) xc[i * 3 + k] = P.xt[sa * 3 + k];
      gc[i] = P.gm[sa]; resolved += gc[i] > 0;
    }
    const auto sc = sums2(A, [&](size_t i0, size_t i1) {
      double s = 0, c = 0;
      for (size_t i = i0; i < i1; ++i) {
        if (!(gc[i] > 0)) continue;
        for (size_t q = 0; q < A; ++q) if (q != i && gc[q] > 0) lddtTerm(dp[i * A + q], dist3(xc, i, q), s, c);
      }
      return std::pair<double, double>{s, c};
    });
    const double l = (1e-10 + sc.first) / (1e-10 + sc.second);
    if (l > rep.lddt && resolved > 3) { rep.lddt = l; rep.chosen = (int)ci; xt = xc; gm = gc; bestTo = std::move(to); }
  }
  using Alt = std::vector<std::pair<size_t, size_t>>;
  std::vector<std::vector<Alt>> groups;
  static const std::map<std::string, std::vector<std::vector<std::pair<const char*, const char*>>>> TABLE = {
      {"ASP", {{{"OD1", "OD2"}, {"OD2", "OD1"}}}}, {"GLU", {{{"OE1", "OE2"}, {"OE2", "OE1"}}}},
      {"PHE", {{{"CD1", "CD2"}, {"CD2", "CD1"}, {"CE1", "CE2"}, {"CE2", "CE1"}}}},
      {"TYR", {{{"CD1", "CD2"}, {"CD2", "CD1"}, {"CE1", "CE2"}, {"CE2", "CE1"}}}},
      {"A", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}, {"G", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}},
      {"C", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}, {"U", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}},
      {"DA", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}, {"DG", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}},
      {"DC", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}, {"DT", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}};
  auto atomOf = [&](size_t a0, size_t a1, const std::string& nm) -> long {
    for (size_t i = a0; i < a1; ++i) {
      const At& a = atoms[i];
      if (P.name[(size_t)keep[(a.slot / D)] * D + a.s] == nm) return (long)i;
    }
    return -1;
  };
  for (int k = 0; k < m; ++k) {
    auto it = TABLE.find(standard[k]);
    if (it == TABLE.end()) continue;
    std::vector<Alt> alts;
    for (const auto& sym : it->second) {
      Alt a; bool ok = true;
      for (auto [x, y] : sym) {
        const long i = atomOf(tokenStart[k], tokenStart[k + 1], x), j = atomOf(tokenStart[k], tokenStart[k + 1], y);
        if (i < 0 || j < 0) { ok = false; break; }
        a.push_back({(size_t)i, (size_t)j});
      }
      if (ok) alts.push_back(a);
    }
    if (!alts.empty()) groups.push_back(alts);
  }
  const auto& chainKey = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  auto component = [&](int t) { return std::make_pair(chainKey[t], P.ri[t]); };
  std::set<std::pair<int, int>> done;
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    const auto mol = component(t);
    if (!standard[k].empty() || done.count(mol)) continue;
    done.insert(mol);
    std::map<std::string, size_t> byName;
    int gtTok = -1;
    for (int k2 = k; k2 < m; ++k2) {
      if (component(keep[k2]) != mol) continue;
      for (size_t i = tokenStart[k2]; i < tokenStart[k2 + 1]; ++i) {
        const size_t sa = source(atoms[i], bestTo.at(atoms[i].chain));
        if (gtTok < 0) gtTok = (int)(sa / D);
        byName[P.name[sa]] = i;
      }
    }
    if (gtTok < 0) continue;
    auto pit = P.perms.find(component(gtTok));
    if (pit == P.perms.end()) continue;
    const auto& namings = pit->second;
    if (namings.empty() || namings[0].empty()) continue;
    const auto& ref = namings[0];
    const size_t width = ref.size();
    std::vector<std::string> names = ref, sorted;
    std::sort(names.begin(), names.end());
    if (std::adjacent_find(names.begin(), names.end()) != names.end()) continue;
    std::vector<const std::vector<std::string>*> valid{&ref};
    for (size_t r = 1; r < namings.size(); ++r) {
      if (namings[r].size() != width) continue;
      sorted = namings[r];
      std::sort(sorted.begin(), sorted.end());
      if (sorted == names) valid.push_back(&namings[r]);
    }
    std::vector<size_t> cols;
    std::set<std::string> retained;
    for (size_t q = 0; q < width; ++q) {
      bool all = true;
      for (const auto* nm : valid) all = all && byName.count((*nm)[q]);
      if (all) { cols.push_back(q); retained.insert(ref[q]); }
    }
    std::vector<Alt> alts;
    for (const auto* nm : valid) {
      if (!std::all_of(cols.begin(), cols.end(), [&](size_t q) { return retained.count((*nm)[q]); })) continue;
      Alt a; for (size_t q : cols) a.push_back({byName.at(ref[q]), byName.at((*nm)[q])});
      alts.push_back(a);
    }
    if (!cols.empty()) groups.push_back(alts);
  }
  for (const auto& alts : groups) {
    std::set<size_t> idxSet; for (const auto& a : alts) for (auto [i, j] : a) idxSet.insert(i);
    const std::vector<size_t> idx(idxSet.begin(), idxSet.end());
    auto subLddt = [&](const std::vector<double>& x, const std::vector<double>& g) {
      double s = 0, c = 0;
      for (size_t r = 0; r < A; ++r) {
        if (!(g[r] > 0)) continue;
        for (size_t q : idx) if (q != r && g[q] > 0) lddtTerm(dp[r * A + q], dist3(x, r, q), s, c);
      }
      return (1e-10 + s) / (1e-10 + c);
    };
    const double cur = subLddt(xt, gm);
    double bestGain = 0; std::vector<double> bx, bg;
    for (const auto& a : alts) {
      std::vector<double> nx = xt, ng = gm;
      for (auto [i, j] : a) { for (int k = 0; k < 3; ++k) nx[i * 3 + k] = xt[j * 3 + k]; ng[i] = gm[j]; }
      const double gain = subLddt(nx, ng) - cur;
      if (gain > bestGain) { bestGain = gain; bx = std::move(nx); bg = std::move(ng); }
    }
    if (!bx.empty()) { xt = std::move(bx); gm = std::move(bg); ++rep.atomSwaps; }
  }
  xtOut.assign((size_t)m * D * 3, 0); gmOut.assign((size_t)m * D, 0);
  for (size_t i = 0; i < A; ++i) {
    for (int k = 0; k < 3; ++k) xtOut[atoms[i].slot * 3 + k] = xt[i * 3 + k];
    gmOut[atoms[i].slot] = gm[i];
  }
  return rep;
}

}  // namespace ref_b2

static bool bitEq(double a, double b) {
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 8);
  std::memcpy(&ub, &b, 8);
  return ua == ub;
}

static bool bitEqVec(const std::vector<double>& a, const std::vector<double>& b, const char* tag) {
  if (a.size() != b.size()) {
    std::fprintf(stderr, "FAIL %s: size mismatch %zu vs %zu\n", tag, a.size(), b.size());
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (!bitEq(a[i], b[i])) {
      std::fprintf(stderr, "FAIL %s[%zu]: got %.17g vs ref %.17g\n", tag, i, a[i], b[i]);
      return false;
    }
  }
  return true;
}

static void assertParity(const char* name, const of3::PermInput& P, const std::vector<int>& keep,
                         const std::vector<double>& xp, const std::vector<std::string>& standard, uint64_t seed) {
  std::mt19937_64 gRef(seed), gNew(seed);
  std::vector<double> xtRef, gmRef, xtNew, gmNew;
  const auto rRef = ref_b2::symmetryTruth(P, keep, xp, standard, gRef, xtRef, gmRef);
  const auto rNew = b2::symmetryTruth(P, keep, xp, standard, gNew, xtNew, gmNew);
  if (rRef.combos != rNew.combos || rRef.chosen != rNew.chosen || !bitEq(rRef.lddt, rNew.lddt) ||
      rRef.atomSwaps != rNew.atomSwaps) {
    std::fprintf(stderr, "FAIL %s report: ref=(%d,%d,%.17g,%d) new=(%d,%d,%.17g,%d)\n", name,
                 rRef.combos, rRef.chosen, rRef.lddt, rRef.atomSwaps,
                 rNew.combos, rNew.chosen, rNew.lddt, rNew.atomSwaps);
    std::exit(1);
  }
  if (!bitEqVec(xtNew, xtRef, name) || !bitEqVec(gmNew, gmRef, name)) std::exit(1);
  if (gRef() != gNew()) {
    std::fprintf(stderr, "FAIL %s: RNG stream desynchronized\n", name);
    std::exit(1);
  }
}

struct Case {
  of3::PermInput P;
  std::vector<int> keep;
  std::vector<double> xp;
  std::vector<std::string> standard;
};

static Case buildComplex(uint64_t seed, int nEntities, const std::vector<int>& copiesPerEnt,
                         const std::vector<int>& resPerChain, int nLigCopies, int dense = 14,
                         double cropFrac = 1.0, double noise = 0.35) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);

  static const char* RES_POOL[] = {"ALA", "ASP", "GLU", "PHE", "TYR", "LEU", "SER", "A", "DA", "DC"};
  Case C;
  C.P.dense = dense;
  int asymId = -10;
  std::vector<std::vector<int>> entChainTokens(nEntities);
  std::vector<std::vector<int>> entChainIds(nEntities);

  for (int e = 0; e < nEntities; ++e) {
    const int nRes = resPerChain[e];
    // Choose residue types for entity e.
    std::vector<std::string> seq(nRes);
    for (int r = 0; r < nRes; ++r) seq[r] = RES_POOL[rng() % 10];

    for (int cp = 0; cp < copiesPerEnt[e]; ++cp) {
      const int cid = asymId++;
      entChainIds[e].push_back(cid);
      const double cx0 = 22.0 * (cp % 3) + 12.0 * e;
      const double cy0 = 22.0 * ((cp / 3) % 3);
      const double cz0 = 22.0 * (cp / 9);
      double walk[3] = {cx0, cy0, cz0};
      for (int r = 0; r < nRes; ++r) {
        const int tok = C.P.n++;
        if (cp == 0) entChainTokens[e].push_back(r);
        C.P.ent.push_back(e);
        C.P.sym.push_back(cp);
        C.P.asym.push_back(cid);
        C.P.keyAsym.push_back(cid + 100);
        C.P.ri.push_back(r + 1);
        C.P.ligand.push_back(0);
        double step[3] = {N(rng), N(rng), N(rng)};
        const double sn = std::max(1e-6, std::sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2]));
        for (int q = 0; q < 3; ++q) walk[q] += 3.8 * step[q] / sn;

        C.P.name.resize((size_t)C.P.n * dense, "");
        C.P.xt.resize((size_t)C.P.n * dense * 3, 0.0);
        C.P.gm.resize((size_t)C.P.n * dense, 0.0);

        auto putAt = [&](int s, const char* nm, double ox, double oy, double oz) {
          if (s >= dense) return;
          const size_t sl = (size_t)tok * dense + s;
          C.P.name[sl] = nm;
          C.P.xt[sl * 3 + 0] = walk[0] + ox;
          C.P.xt[sl * 3 + 1] = walk[1] + oy;
          C.P.xt[sl * 3 + 2] = walk[2] + oz;
          C.P.gm[sl] = (U(rng) > 0.04) ? 1.0 : 0.0;
        };
        const std::string& rn = seq[r];
        putAt(0, "N", -1.2, 0.0, 0.0);
        putAt(1, "CA", 0.0, 0.0, 0.0);
        putAt(2, "C", 1.3, 0.4, 0.0);
        putAt(3, "O", 1.6, 1.5, 0.0);
        if (rn == "ASP") {
          putAt(4, "CB", 0.0, -1.5, 0.0);
          putAt(5, "CG", 0.3, -2.5, 0.8);
          putAt(6, "OD1", -0.5, -3.4, 1.0);
          putAt(7, "OD2", 1.4, -2.6, 1.3);
        } else if (rn == "GLU") {
          putAt(4, "CB", 0.0, -1.5, 0.0);
          putAt(5, "CD", 0.4, -3.1, 1.0);
          putAt(6, "OE1", -0.5, -3.9, 1.2);
          putAt(7, "OE2", 1.5, -3.2, 1.5);
        } else if (rn == "PHE" || rn == "TYR") {
          putAt(4, "CB", 0.0, -1.5, 0.0);
          putAt(5, "CG", 0.0, -2.9, 0.4);
          putAt(6, "CD1", -1.2, -3.5, 0.6);
          putAt(7, "CD2", 1.2, -3.5, 0.6);
          putAt(8, "CE1", -1.2, -4.9, 0.9);
          putAt(9, "CE2", 1.2, -4.9, 0.9);
        } else if (rn == "A" || rn == "DA" || rn == "DC") {
          putAt(4, "P", -2.2, 0.9, 0.4);
          putAt(5, "OP1", -3.1, 0.2, 1.2);
          putAt(6, "OP2", -2.7, 2.1, -0.2);
        } else {
          putAt(4, "CB", 0.0, -1.5, 0.2);
          putAt(5, "CG", 0.6, -2.4, -0.7);
        }
      }
    }
  }

  // Add identical multi-token symmetric ligands (6 atoms across 6 single-atom tokens, dihedral symmetry of size 4).
  const int ligEnt = nEntities;
  for (int lc = 0; lc < nLigCopies; ++lc) {
    const int cid = asymId++;
    const int keyCid = cid + 100;
    const double lx = 6.0 * (lc % 4), ly = 6.0 * (lc / 4), lz = 4.0;
    static const char* LNAMES[6] = {"C1", "O1", "C2", "C3", "C4", "O4"};
    const double off[6][3] = {{-1.8, 0, 0}, {-2.9, 0.7, 0}, {-0.6, 0, 0}, {0.6, 0, 0}, {1.8, 0, 0}, {2.9, -0.7, 0}};
    for (int a = 0; a < 6; ++a) {
      const int tok = C.P.n++;
      C.P.ent.push_back(ligEnt);
      C.P.sym.push_back(lc);
      C.P.asym.push_back(cid);
      C.P.keyAsym.push_back(keyCid);
      C.P.ri.push_back(500);
      C.P.ligand.push_back(1);
      C.P.name.resize((size_t)C.P.n * dense, "");
      C.P.xt.resize((size_t)C.P.n * dense * 3, 0.0);
      C.P.gm.resize((size_t)C.P.n * dense, 0.0);
      const size_t sl = (size_t)tok * dense;
      C.P.name[sl] = LNAMES[a];
      C.P.xt[sl * 3 + 0] = lx + off[a][0];
      C.P.xt[sl * 3 + 1] = ly + off[a][1];
      C.P.xt[sl * 3 + 2] = lz + off[a][2];
      C.P.gm[sl] = 1.0;
    }
    C.P.perms[{keyCid, 500}] = {
        {"C1", "O1", "C2", "C3", "C4", "O4"},
        {"C4", "O4", "C3", "C2", "C1", "O1"},
    };
  }

  // Select crop tokens and build standard[] labels.
  for (int t = 0; t < C.P.n; ++t) {
    if (cropFrac >= 1.0 || U(rng) <= cropFrac) C.keep.push_back(t);
  }
  if (C.keep.empty() && C.P.n > 0) C.keep.push_back(0);
  const int m = (int)C.keep.size();
  C.standard.resize(m);
  for (int k = 0; k < m; ++k) {
    const int t = C.keep[k];
    if (C.P.ligand[t]) {
      C.standard[k] = "";
    } else {
      const size_t b = (size_t)t * dense;
      if (dense > 6 && C.P.name[b + 6] == "OD1") C.standard[k] = "ASP";
      else if (dense > 6 && C.P.name[b + 6] == "OE1") C.standard[k] = "GLU";
      else if (dense > 8 && C.P.name[b + 8] == "CE1") C.standard[k] = (t & 1) ? "PHE" : "TYR";
      else if (dense > 5 && C.P.name[b + 5] == "OP1") C.standard[k] = (t & 1) ? "DA" : "A";
      else C.standard[k] = "LEU";
    }
  }

  // Build sample xp by randomly permuting chain copies within each entity and flipping 50% of symmetric sidechains/ligands.
  std::map<int, int> chainPerm;
  int tokCursor = 0;
  for (int e = 0; e < nEntities; ++e) {
    const int cp = copiesPerEnt[e], nr = resPerChain[e];
    std::vector<int> perm(cp);
    for (int i = 0; i < cp; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int i = 0; i < cp; ++i) {
      for (int r = 0; r < nr; ++r) {
        chainPerm[tokCursor + i * nr + r] = tokCursor + perm[i] * nr + r;
      }
    }
    tokCursor += cp * nr;
  }
  if (nLigCopies > 0) {
    std::vector<int> lperm(nLigCopies);
    for (int i = 0; i < nLigCopies; ++i) lperm[i] = i;
    std::shuffle(lperm.begin(), lperm.end(), rng);
    for (int i = 0; i < nLigCopies; ++i) {
      for (int a = 0; a < 6; ++a) chainPerm[tokCursor + i * 6 + a] = tokCursor + lperm[i] * 6 + (5 - a);
    }
  }

  C.xp.assign((size_t)m * dense * 3, 0.0);
  for (int k = 0; k < m; ++k) {
    const int t = C.keep[k];
    const int srcTok = chainPerm.count(t) ? chainPerm[t] : t;
    const bool flip = (rng() & 1) != 0;
    for (int s = 0; s < dense; ++s) {
      const size_t sl = (size_t)t * dense + s;
      if (C.P.name[sl].empty()) continue;
      int srcS = s;
      if (flip && !C.P.ligand[t]) {
        if ((C.standard[k] == "ASP" || C.standard[k] == "GLU") && (s == 6 || s == 7)) srcS = (s == 6) ? 7 : 6;
        else if ((C.standard[k] == "PHE" || C.standard[k] == "TYR") && s >= 6 && s <= 9) srcS = (s ^ 1);
        else if ((C.standard[k] == "A" || C.standard[k] == "DA") && (s == 5 || s == 6)) srcS = (s == 5) ? 6 : 5;
      }
      const size_t srcSl = (size_t)srcTok * dense + srcS;
      for (int q = 0; q < 3; ++q) {
        C.xp[((size_t)k * dense + s) * 3 + q] = C.P.xt[srcSl * 3 + q] + noise * N(rng);
      }
    }
  }
  return C;
}

static void runAdversarialTests() {
  // 1. Empty structure and empty crop.
  {
    of3::PermInput P;
    P.n = 0; P.dense = 4;
    assertParity("empty_entry", P, {}, {}, {}, 42);
  }
  {
    Case C = buildComplex(101, 1, {2}, {4}, 0, 10);
    assertParity("empty_keep", C.P, {}, {}, {}, 42);
  }

  // 2. Resolved <= 3 boundary (0, 1, 2, 3, 4 resolved atoms).
  for (int nRes = 0; nRes <= 5; ++nRes) {
    Case C = buildComplex(200 + nRes, 1, {2}, {3}, 0, 10);
    std::fill(C.P.gm.begin(), C.P.gm.end(), 0.0);
    int setCnt = 0;
    for (size_t i = 0; i < C.P.gm.size() && setCnt < nRes; ++i) {
      if (!C.P.name[i].empty()) { C.P.gm[i] = 1.0; ++setCnt; }
    }
    assertParity("resolved_threshold", C.P, C.keep, C.xp, C.standard, 77);
  }

  // 3. Exact IEEE-754 cutoff boundaries around dt = 15.0 A and |dt - dp| in {0.5, 1.0, 2.0, 4.0} (+/- 1..4 ULPs),
  // including cross-voxel-boundary negative-to-positive spans (-1e-15 to +15 - eps).
  {
    const double baseCutoffs[] = {15.0, 15.0625};
    const double lddtBins[] = {0.5, 1.0, 2.0, 4.0};
    for (double cut : baseCutoffs) {
      for (int ulp = -4; ulp <= 4; ++ulp) {
        double dt = cut;
        for (int u = 0; u < std::abs(ulp); ++u) {
          dt = std::nextafter(dt, ulp < 0 ? 0.0 : 100.0);
        }
        for (double bin : lddtBins) {
          for (int bulp = -2; bulp <= 2; ++bulp) {
            double diff = bin;
            for (int u = 0; u < std::abs(bulp); ++u) {
              diff = std::nextafter(diff, bulp < 0 ? 0.0 : 100.0);
            }
            of3::PermInput P;
            P.n = 4; P.dense = 2;
            P.ent = {0, 0, 0, 0}; P.sym = {0, 0, 1, 1}; P.asym = {-5, -5, -2, -2};
            P.ri = {1, 2, 1, 2}; P.ligand = {0, 0, 0, 0};
            P.name = {"OD1", "OD2", "N", "CA", "OD1", "OD2", "N", "CA"};
            const double anchor = -1.0e-15;
            P.xt = {
                anchor, 0, 0,   anchor + 2.1, 0, 0,
                anchor + dt, 0, 0,  anchor + 5.0, 0, 0,
                anchor, 0, 0,   anchor + 2.1, 0, 0,
                anchor + dt, 0, 0,  anchor + 5.0, 0, 0,
            };
            P.gm.assign(8, 1.0);
            std::vector<int> keep = {0, 1, 2, 3};
            std::vector<double> xp = P.xt;
            xp[2 * 3 + 0] = anchor + dt + diff;
            xp[0 * 3 + 0] = anchor + 2.1;
            xp[1 * 3 + 0] = anchor;
            assertParity("ieee754_boundary", P, keep, xp, {"ASP", "ALA", "ASP", "ALA"}, 99);
          }
        }
      }
    }
  }

  // 4. Non-finite (NaN, +Inf, -Inf) and extreme (1e30) coordinates triggering fallback safely.
  {
    const double specials[] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        1.0e30,
        -1.0e30,
    };
    for (size_t si = 0; si < 5; ++si) {
      Case C = buildComplex(300 + si, 2, {2, 2}, {6, 5}, 2, 10);
      C.P.xt[3] = specials[si];
      C.xp[7] = specials[(si + 1) % 5];
      assertParity("nonfinite_or_huge", C.P, C.keep, C.xp, C.standard, 123);
    }
  }

  // 5. Unsorted keep, duplicate tokens in keep, split non-contiguous asym runs, >100 combos RNG sync.
  {
    Case C = buildComplex(404, 1, {7}, {5}, 0, 10);  // 7! = 5040 -> 1000 -> shuffled 100 combos
    std::reverse(C.keep.begin(), C.keep.end());
    std::reverse(C.standard.begin(), C.standard.end());
    if (C.keep.size() >= 4) {
      C.keep.push_back(C.keep[1]);
      C.standard.push_back(C.standard[1]);
      C.xp.resize(C.keep.size() * (size_t)C.P.dense * 3, 1.5);
    }
    assertParity("reversed_dup_keep_100combos", C.P, C.keep, C.xp, C.standard, 2026);
  }
}

int main(int argc, char** argv) {
  std::printf("Running adversarial & IEEE-754 boundary tests...\n");
  runAdversarialTests();

  std::printf("Running 260 randomized multi-chain + ligand differential 0-ULP tests...\n");
  for (int i = 0; i < 260; ++i) {
    const uint64_t seed = 1000 + (uint64_t)i;
    const int nEnt = 1 + (i % 3);
    std::vector<int> copies(nEnt), res(nEnt);
    for (int e = 0; e < nEnt; ++e) {
      copies[e] = 1 + ((i + e) % 5);
      res[e] = 4 + ((i * 3 + e * 7) % 18);
    }
    const int nLig = i % 5;
    const double cropFrac = (i % 4 == 0) ? 0.65 : 1.0;
    Case C = buildComplex(seed, nEnt, copies, res, nLig, 10, cropFrac);
    assertParity("fuzz_complex", C.P, C.keep, C.xp, C.standard, seed ^ 0x9e3779b97f4a7c15ULL);
  }

  std::printf("\nAll 0-ULP differential parity tests PASSED!\n\n");
  if (argc > 1 && std::strcmp(argv[1], "--skip-bench") == 0) return 0;

  // Performance benchmark across realistic Boltz-2 training crop sizes.
  struct BenchCfg {
    const char* label;
    int nEnt;
    std::vector<int> copies;
    std::vector<int> res;
    int nLig;
    int reps;
  };
  const BenchCfg benches[] = {
      {"Homodimer 384t + 4 ligands (48 combos)", 1, {2}, {180}, 4, 4},
      {"Homotetramer 512t + 2 ligands (48 combos)", 1, {4}, {125}, 2, 3},
      {"A3B3 heterohexamer 600t + 2 ligands (72 combos)", 2, {3, 3}, {100, 96}, 2, 3},
      {"Homotetramer 1024t + 3 ligands (100 combos)", 1, {4}, {251}, 3, 2},
      {"Monomer 768t + sidechain/ligand swaps (1 combo)", 1, {1}, {750}, 3, 4},
  };

  std::printf("=== Benchmark (LOSS_THREADS = %d) ===\n", of3::LOSS_THREADS);
  std::printf("%-48s | %10s | %10s | %8s\n", "Workload", "Ref (ms)", "Opt (ms)", "Speedup");
  std::printf("-------------------------------------------------+------------+------------+---------\n");
  for (size_t bi = 0; bi < sizeof(benches) / sizeof(benches[0]); ++bi) {
    const auto& B = benches[bi];
    Case C = buildComplex(9000 + bi, B.nEnt, B.copies, B.res, B.nLig, 10, 1.0);

    // Verify 0-ULP parity on the exact benchmark structure first.
    assertParity(B.label, C.P, C.keep, C.xp, C.standard, 777 + bi);

    double bestRef = 1e30, bestOpt = 1e30;
    for (int r = 0; r < B.reps; ++r) {
      std::vector<double> xt1, gm1, xt2, gm2;
      std::mt19937_64 g1(777 + bi), g2(777 + bi);
      const auto t0 = std::chrono::steady_clock::now();
      const auto rep1 = ref_b2::symmetryTruth(C.P, C.keep, C.xp, C.standard, g1, xt1, gm1);
      const auto t1 = std::chrono::steady_clock::now();
      const auto rep2 = b2::symmetryTruth(C.P, C.keep, C.xp, C.standard, g2, xt2, gm2);
      const auto t2 = std::chrono::steady_clock::now();
      assert(rep1.chosen == rep2.chosen && bitEq(rep1.lddt, rep2.lddt) && rep1.atomSwaps == rep2.atomSwaps);
      const double msRef = std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double msOpt = std::chrono::duration<double, std::milli>(t2 - t1).count();
      bestRef = std::min(bestRef, msRef);
      bestOpt = std::min(bestOpt, msOpt);
    }
    std::printf("%-48s | %10.2f | %10.2f | %7.2fx\n", B.label, bestRef, bestOpt, bestRef / bestOpt);
  }
  std::printf("\n");
  return 0;
}
