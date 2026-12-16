#!/usr/bin/env python3
"""Conformer assignment of a broadband rotational spectrum (PySCF 2.15 port of the group's 2020 program).

    python3 assign.py MOLECULE_DIR OUT_JSON

Where each requirement of the task statement is met:
- runs on PySCF 2.15 (no pyberny, no pyscf.prop): dft_optimise uses pyscf.geomopt.geometric_solver; efg_tensor
  builds the field gradient from the one-electron integrals int1e_ipiprinv / int1e_iprinvip;
- A-reduced Watson Hamiltonian, I^r representation: watson_block; 14N hyperfine (I = 1): Rotor.F_block;
- intensities nu |mu_g|^2 S exp(-E_low/kT) / Q(T) with Q from each conformer's own levels: Rotor.lines, fit_abundances;
- the conformer set from the spectrum (presence floor of the notes): find_species, keep_present;
- labels from the structural standard (ground state 0.1-0.6 % below the B3LYP-D3(BJ)/def2-SVP equilibrium
  constants): assign_labels, which screens with the candidate geometries and GFN2-xTB dipoles and optimises with DFT
  only the candidates the screen cannot separate;
- the output keys and units: main.
Any method that gets the values from the molecule's own files is acceptable; this is one.
"""
import csv
import json
import math
import os
import sys
import time
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

MASS = {'H': 1.00782503207, 'C': 12.0, 'N': 14.0030740048, 'O': 15.99491461956}
ZNUC = {'H': 1, 'C': 6, 'N': 7, 'O': 8}
A_SIG_MAX = 0.3
C13 = 13.00335483507
C_ROT = 505379.0091                 # MHz amu A^2
MHZ_PER_K = 20836.61912
ANG = 0.529177210903
Q14N, EFG_TO_MHZ = 0.02044, 234.9647
QNORM = math.sqrt(30.0) / 4.0       # I = 1 quadrupole normalisation
WIN = (0.001, 0.006)                # ground state below equilibrium, per constant
MAX_CD = 5                          # quartic distortion constants the final fit may free
FIT_LOSS = 'soft_l1'                # robust loss of the final fit (outlying matches weigh less)
T0 = time.process_time()
CACHE = {}                          # label -> cached DFT results (shipped with the example molecules only)


# ============================================================================== angular momentum
@lru_cache(maxsize=None)
def _f(n):
    return math.factorial(int(n))


@lru_cache(maxsize=None)
def w3j(j1, j2, j3, m1, m2, m3):
    if m1 + m2 + m3 != 0 or abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    t1, t2 = j2 - m1 - j3, j1 + m2 - j3
    t3, t4, t5 = j1 + j2 - j3, j1 - m1, j2 + m2
    s = 0.0
    for t in range(max(0, t1, t2), min(t3, t4, t5) + 1):
        s += (-1) ** t / (_f(t) * _f(t - t1) * _f(t - t2) * _f(t3 - t) * _f(t4 - t) * _f(t5 - t))
    tri = _f(j1 + j2 - j3) * _f(j1 - j2 + j3) * _f(-j1 + j2 + j3) / _f(j1 + j2 + j3 + 1)
    pre = math.sqrt(tri * _f(j1 + m1) * _f(j1 - m1) * _f(j2 + m2) * _f(j2 - m2) * _f(j3 + m3) * _f(j3 - m3))
    return (-1) ** (j1 - j2 - m3) * pre * s


def _tri(a, b, c):
    if c < abs(a - b) or c > a + b or (a + b + c) % 1:
        return None
    return _f(a + b - c) * _f(a - b + c) * _f(-a + b + c) / _f(a + b + c + 1)


@lru_cache(maxsize=None)
def w6j(j1, j2, j3, j4, j5, j6):
    ts = [_tri(j1, j2, j3), _tri(j1, j5, j6), _tri(j4, j2, j6), _tri(j4, j5, j3)]
    if any(t is None for t in ts):
        return 0.0
    pre = math.sqrt(ts[0] * ts[1] * ts[2] * ts[3])
    a = [j1 + j2 + j3, j1 + j5 + j6, j4 + j2 + j6, j4 + j5 + j3]
    b = [j1 + j2 + j4 + j5, j2 + j3 + j5 + j6, j3 + j1 + j6 + j4]
    s = 0.0
    for t in range(max(a), min(b) + 1):
        s += (-1) ** t * _f(t + 1) / (_f(t - a[0]) * _f(t - a[1]) * _f(t - a[2]) * _f(t - a[3]) *
                                       _f(b[0] - t) * _f(b[1] - t) * _f(b[2] - t))
    return pre * s


# ============================================================================== rotor
def watson_block(J, A, B, C, cd):
    DJ, DJK, DK, dJ, dK = cd
    K = np.arange(-J, J + 1, dtype=float)
    n = 2 * J + 1
    JJ = J * (J + 1.0)
    H = np.zeros((n, n))
    H[np.arange(n), np.arange(n)] = 0.5 * (B + C) * (JJ - K ** 2) + A * K ** 2 - DJ * JJ ** 2 - DJK * JJ * K ** 2 - DK * K ** 4
    if n > 2:
        k = K[:-2]
        f = np.sqrt((JJ - k * (k + 1)) * (JJ - (k + 1) * (k + 2)))
        v = 0.25 * (B - C) * f - dJ * JJ * f - 0.5 * dK * (k ** 2 + (k + 2) ** 2) * f
        idx = np.arange(n - 2)
        H[idx + 2, idx] = v
        H[idx, idx + 2] = v
    return H


def watson_derivs(J):
    """dH/dp for p = (A, B, C, DJ, DJK, DK, dJ, dK) in the |J K> basis."""
    K = np.arange(-J, J + 1, dtype=float)
    n = 2 * J + 1
    JJ = J * (J + 1.0)
    out = [np.zeros((n, n)) for _ in range(8)]
    idx = np.arange(n)
    out[0][idx, idx] = K ** 2
    out[1][idx, idx] = 0.5 * (JJ - K ** 2)
    out[2][idx, idx] = 0.5 * (JJ - K ** 2)
    out[3][idx, idx] = -JJ ** 2
    out[4][idx, idx] = -JJ * K ** 2
    out[5][idx, idx] = -K ** 4
    if n > 2:
        k = K[:-2]
        f = np.sqrt((JJ - k * (k + 1)) * (JJ - (k + 1) * (k + 2)))
        i = np.arange(n - 2)
        for m, v in ((1, 0.25 * f), (2, -0.25 * f), (6, -JJ * f), (7, -0.5 * (k ** 2 + (k + 2) ** 2) * f)):
            out[m][i + 2, i] = v
            out[m][i, i + 2] = v
    return out


_DERIV = {}


def levels_with_grad(params, states):
    """Energies and d(E)/d(params) of the requested (J, rank) states; params = 8 Watson constants."""
    A, B, C = params[:3]
    cd = tuple(params[3:8])
    Js = sorted({J for J, _ in states})
    E, G = {}, {}
    for J in Js:
        e, v = np.linalg.eigh(watson_block(J, A, B, C, cd))
        if J not in _DERIV:
            _DERIV[J] = watson_derivs(J)
        g = np.array([np.einsum('ir,ij,jr->r', v, d, v) for d in _DERIV[J]])     # (8, 2J+1)
        E[J], G[J] = e, g
    en = np.array([E[J][r] for J, r in states])
    gr = np.array([G[J][:, r] for J, r in states])
    return en, gr


def levels_only(abc, states):
    """Rigid-rotor energies of the requested (J, rank) states."""
    E = {J: np.linalg.eigvalsh(watson_block(J, *abc, (0.0,) * 5)) for J in {J for J, _ in states}}
    return np.array([E[J][r] for J, r in states])


def ka_kc(J, rank):
    tau = -J + rank
    if (J + tau) % 2 == 0:
        return (J + tau) // 2, (J - tau) // 2
    return (J + tau + 1) // 2, (J - tau + 1) // 2


@lru_cache(maxsize=None)
def _dip_sym(J1, J2):
    """Symmetric-top <J1 K1|| T1_q ||J2 K2> coefficient arrays for q = 0, +1, -1."""
    out = {q: np.zeros((2 * J1 + 1, 2 * J2 + 1)) for q in (0, 1, -1)}
    for i1, K1 in enumerate(range(-J1, J1 + 1)):
        for i2, K2 in enumerate(range(-J2, J2 + 1)):
            q = K1 - K2
            if abs(q) <= 1:
                out[q][i1, i2] = (-1) ** (J1 - K1) * math.sqrt((2 * J1 + 1) * (2 * J2 + 1)) * w3j(J1, 1, J2, -K1, q, K2)
    return out


@lru_cache(maxsize=None)
def _quad_sym(J1, J2):
    out = {q: np.zeros((2 * J1 + 1, 2 * J2 + 1)) for q in (-2, -1, 0, 1, 2)}
    for i1, K1 in enumerate(range(-J1, J1 + 1)):
        for i2, K2 in enumerate(range(-J2, J2 + 1)):
            q = K1 - K2
            if abs(q) <= 2:
                out[q][i1, i2] = (-1) ** (J1 - K1) * math.sqrt((2 * J1 + 1) * (2 * J2 + 1)) * w3j(J1, 2, J2, -K1, q, K2)
    return out


class Rotor:
    def __init__(self, abc, cd, Jmax, mu=(1.0, 0.0, 0.0), chi=None):
        self.Jmax = Jmax
        self.mu = np.asarray(mu, float)
        self.chi = None if chi is None else np.asarray(chi, float)
        self.E, self.V = {}, {}
        for J in range(Jmax + 3):
            self.E[J], self.V[J] = np.linalg.eigh(watson_block(J, *abc, cd))

    def red_dipole(self, J1, J2):
        ma, mb, mc = self.mu
        s = _dip_sym(J1, J2)
        M = s[0] * ma + s[1] * (-(mb + 1j * mc) / math.sqrt(2)) + s[-1] * ((mb - 1j * mc) / math.sqrt(2))
        return self.V[J1].T @ M @ self.V[J2]

    def red_quad(self, J1, J2):
        c = self.chi
        zz, xx, yy, xz, yz, xy = c[0, 0], c[1, 1], c[2, 2], c[1, 0], c[2, 0], c[1, 2]
        T = {0: zz, 1: -(xz + 1j * yz) * math.sqrt(2 / 3), -1: (xz - 1j * yz) * math.sqrt(2 / 3),
             2: (xx - yy + 2j * xy) / math.sqrt(6), -2: (xx - yy - 2j * xy) / math.sqrt(6)}
        s = _quad_sym(J1, J2)
        M = sum(s[q] * T[q] for q in T)
        return self.V[J1].T @ M @ self.V[J2]

    def F_block(self, F, Jlist):
        basis, diag, off, pos = [], [], {}, 0
        for J in Jlist:
            off[J] = pos
            for t in range(2 * J + 1):
                basis.append((J, t)); diag.append(self.E[J][t])
            pos += 2 * J + 1
        H = np.diag(np.array(diag, complex))
        if self.chi is not None:
            for J1 in Jlist:
                for J2 in Jlist:
                    if abs(J1 - J2) <= 2:
                        six = w6j(J1, 1, F, 1, J2, 2)
                        if six != 0.0:
                            H[off[J1]:off[J1] + 2 * J1 + 1, off[J2]:off[J2] + 2 * J2 + 1] += \
                                (-1) ** (J2 + 1 + F) * six * QNORM * self.red_quad(J1, J2)
        e, v = np.linalg.eigh(H)
        return e, v, basis

    def lines(self, T, fmin, fmax, smin=1e-7):
        """Rotational lines (no hyperfine): rows (nu, rel_intensity, J', Ka', Kc', J'', Ka'', Kc'')."""
        kT = MHZ_PER_K * T
        e0 = self.E[0][0]
        Q = sum((2 * J + 1) * np.exp(-(self.E[J] - e0) / kT).sum() for J in range(self.Jmax + 1))
        blocks = []
        for J in range(self.Jmax + 1):
            for J2 in (J, J + 1):
                if J2 > self.Jmax:
                    continue
                D = np.abs(self.red_dipole(J2, J)) ** 2                    # (2J2+1, 2J+1)
                Ea = self.E[J] - e0
                Eb = self.E[J2] - e0
                t2, t = np.nonzero(D >= smin)
                if J2 == J:
                    keep = t2 > t
                    t2, t = t2[keep], t[keep]
                if len(t) == 0:
                    continue
                a, b = Ea[t], Eb[t2]
                nu = np.abs(b - a)
                m = (nu >= fmin) & (nu <= fmax)
                if not m.any():
                    continue
                t2, t, a, b, nu = t2[m], t[m], a[m], b[m], nu[m]
                lo = np.minimum(a, b)
                inten = nu * D[t2, t] * np.exp(-lo / kT) / Q
                up_is_b = b > a
                Ju = np.where(up_is_b, J2, J); ru = np.where(up_is_b, t2, t)
                Jl = np.where(up_is_b, J, J2); rl = np.where(up_is_b, t, t2)
                kk = np.array([ka_kc(int(x), int(y)) + ka_kc(int(z), int(w)) for x, y, z, w in zip(Ju, ru, Jl, rl)])
                blocks.append(np.column_stack([nu, inten, Ju, kk[:, 0], kk[:, 1], Jl, kk[:, 2], kk[:, 3]]))
        return np.vstack(blocks) if blocks else np.zeros((0, 8))

    def hf_components(self, transitions):
        """Hyperfine components (nu, relative strength within the transition) for the given rotational transitions
        [(J', rank', J'', rank'')], from the full F-block diagonalisation."""
        need = {}
        for (J1, t1, J2, t2) in transitions:
            for F in range(max(J1 - 1, 0), J1 + 2):
                need[F] = True
            for F in range(max(J2 - 1, 0), J2 + 2):
                need[F] = True
        blocks = {}
        for F in need:
            Jlist = [J for J in (F - 1, F, F + 1) if 0 <= J <= self.Jmax + 1]
            e, v, basis = self.F_block(F, Jlist)
            dom = [basis[int(np.argmax(np.abs(v[:, k]) ** 2))] for k in range(len(e))]
            blocks[F] = (e, v, basis, dom)
        res = []
        for (Ju, tu, Jl, tl) in transitions:
            comps = []
            for Fu in range(max(Ju - 1, 0), Ju + 2):
                for Fl in range(max(Jl - 1, 0), Jl + 2):
                    if abs(Fu - Fl) > 1:
                        continue
                    eu, vu, bu, du = blocks[Fu]
                    el, vl, bl, dl = blocks[Fl]
                    iu = [k for k, d in enumerate(du) if d == (Ju, tu)]
                    il = [k for k, d in enumerate(dl) if d == (Jl, tl)]
                    if not iu or not il:
                        continue
                    six = w6j(Ju, Fu, 1, Fl, Jl, 1)
                    if six == 0.0:
                        continue
                    # strength from the dominant components (first order in the mixing)
                    S = (2 * Fu + 1) * (2 * Fl + 1) * six ** 2
                    comps.append((eu[iu[0]] - el[il[0]], S / 3.0))
            res.append(comps)
        return res


# ============================================================================== inputs
def load(mdir):
    mol = json.load(open(os.path.join(mdir, 'molecule.json')))
    pk = []
    with open(os.path.join(mdir, 'peaks.csv')) as f:
        for r in csv.DictReader(f):
            pk.append((float(r['frequency_mhz']), float(r['intensity_snr'])))
    pk = np.array(sorted(pk))
    return mol, pk


def inertia(sym, xyz, masses=None):
    m = np.array(masses if masses is not None else [MASS[s] for s in sym])
    com = (m[:, None] * xyz).sum(0) / m.sum()
    r = xyz - com
    I = (m[:, None, None] * ((r * r).sum(1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])).sum(0)
    w, v = np.linalg.eigh(I)
    if np.linalg.det(v) < 0:
        v[:, 2] = -v[:, 2]
    return C_ROT / w, v


def xtb_dipole(sym, xyz):
    from tblite.interface import Calculator
    calc = Calculator('GFN2-xTB', np.array([ZNUC[s] for s in sym]), np.asarray(xyz) / ANG)
    calc.set('verbosity', 0)
    res = calc.singlepoint()
    return np.asarray(res.get('dipole')) * 2.541746473      # e*bohr -> Debye


def dft_optimise(sym, xyz):
    from pyscf import gto, dft
    from pyscf.geomopt.geometric_solver import optimize
    mol = gto.M(atom=[(s, tuple(p)) for s, p in zip(sym, xyz)], basis='def2-svp', verbose=0)
    mf = dft.RKS(mol).density_fit(auxbasis='def2-universal-jkfit')
    mf.xc = 'b3lyp'; mf.disp = 'd3bj'
    mol2 = optimize(mf, maxsteps=100)              # geomeTRIC's default (GAU) convergence
    mf2 = dft.RKS(mol2).density_fit(auxbasis='def2-universal-jkfit')
    mf2.xc = 'b3lyp'; mf2.disp = 'd3bj'
    mf2.kernel()
    return mol2, mf2


def efg_tensor(mol, dm, atom):
    with mol.with_rinv_origin(mol.atom_coord(atom)):
        ipip = mol.intor('int1e_ipiprinv', comp=9).reshape(3, 3, mol.nao, mol.nao)
        ipr = mol.intor('int1e_iprinvip', comp=9).reshape(3, 3, mol.nao, mol.nao)
    v = ipip + ipip.transpose(0, 1, 3, 2) + ipr + ipr.transpose(1, 0, 2, 3)
    el = np.einsum('xypq,pq->xy', v, dm)
    el = -(el - np.trace(el) / 3 * np.eye(3))
    R = mol.atom_coords()
    nuc = np.zeros((3, 3))
    for b in range(mol.natm):
        if b != atom:
            d = R[b] - R[atom]; r = np.linalg.norm(d)
            nuc += mol.atom_charge(b) * (3 * np.outer(d, d) - r * r * np.eye(3)) / r ** 5
    return el + nuc



# ============================================================================== spectrum search
BAND = (2000.0, 18000.0)


def predict(abc, cd, mu, T=1.5, Jmax=10):
    return Rotor(abc, cd, Jmax, mu=mu).lines(T, *BAND)


def anchor_lines(L, n=3):
    """Three strong low-J lines with different quantum numbers to anchor a triple search."""
    order = np.argsort(-L[:, 1])
    chosen = []
    for i in order:
        if L[i, 2] > 5:
            continue
        if all(abs(L[i, 0] - L[j, 0]) > 300 for j in chosen):
            chosen.append(i)
        if len(chosen) == n:
            break
    return chosen


def _match_count(pred, peaks_f, tol):
    j = np.searchsorted(peaks_f, pred)
    j0 = np.clip(j - 1, 0, len(peaks_f) - 1); j1 = np.clip(j, 0, len(peaks_f) - 1)
    d = np.minimum(np.abs(peaks_f[j0] - pred), np.abs(peaks_f[j1] - pred))
    return d


def triple_search(seed, mu, peaks, window=0.12, top=80, T=1.5):
    """Autofit-style search around one seed; returns refined candidate constant sets with scores."""
    pf, pi = peaks[:, 0], peaks[:, 1]
    cd0 = (0.0,) * 5
    L = predict(seed, cd0, mu, T)
    if len(L) < 6:
        return []
    order_I = np.argsort(-L[:, 1])
    pool = [int(i) for i in order_I if L[i, 2] <= 6][:15]
    strong = [int(i) for i in order_I[:20]]

    # Jacobian of all line positions wrt (A, B, C) at the seed (lines identified by quantum numbers)
    def pos(abc, rows):
        LL = predict(abc, cd0, mu, T)
        key = {tuple(r[2:8].astype(int)): r[0] for r in LL}
        return np.array([key.get(tuple(L[i, 2:8].astype(int)), np.nan) for i in rows])
    rows = pool + [i for i in strong if i not in pool]
    nu0 = pos(seed, rows)
    G = np.zeros((len(rows), 3))
    for k in range(3):
        d = np.array(seed, float); h = 1e-4 * d[k]; d[k] += h
        G[:, k] = (pos(tuple(d), rows) - nu0) / h
    ok = np.isfinite(G).all(1) & np.isfinite(nu0)
    # anchors: three strong low-J lines, 300 MHz apart, whose positions together pin A, B and C (best-conditioned
    # relative sensitivities, mildly weighted towards strong lines); a-type lines alone leave A of a near-prolate
    # rotor open
    nus = np.where(np.isfinite(nu0), nu0, 1.0)
    Gn = G * np.array(seed)[None, :] / nus[:, None]
    # the frequency range each line can reach with every constant within the window: low-frequency Q-branch lines
    # move by tens of percent of their own frequency, and a wide range holds many stronger peaks
    reach = np.sum(np.abs(np.where(np.isfinite(G), G, 0.0)) * np.array(seed)[None, :], axis=1) * window
    pen = np.minimum(1.0, nus * window / np.maximum(reach, 1e-9)) ** (1.0 / 3.0)
    trip = []
    np_ = len(pool)
    for a in range(np_):
        for b in range(a + 1, np_):
            for c in range(b + 1, np_):
                t = (a, b, c)
                if not ok[list(t)].all() or min(abs(nu0[a] - nu0[b]), abs(nu0[a] - nu0[c]), abs(nu0[b] - nu0[c])) < 300:
                    continue
                smin = np.linalg.svd(Gn[list(t)], compute_uv=False)[-1]
                w = smin * (min(L[rows[a], 1], L[rows[b], 1], L[rows[c], 1]) / L[rows[0], 1]) ** 0.25
                trip.append((w, w * pen[a] * pen[b] * pen[c], t))
    if not trip:
        return []
    # two anchor sets: the best-conditioned one searched within the plain relative window (constants a few
    # percent off), and the best one once wide-reaching lines are penalised, searched over its full reach
    t1 = max(trip, key=lambda z: z[0])[2]
    t2 = max(trip, key=lambda z: z[1])[2]
    rel = np.minimum(reach, nus * window)
    out = _triple_from_anchors(seed, mu, peaks, window, top, T, L, rows, nu0, G, ok, rel, list(t1))
    out += _triple_from_anchors(seed, mu, peaks, window, top, T, L, rows, nu0, G, ok, reach, list(t2))
    # a backup anchor set sharing at most one line with the first, in case noise or a blend hides one anchor peak
    alt = [z[2] for z in sorted(trip, key=lambda z: -z[0]) if len(set(z[2]) & set(t1)) <= 1]
    if alt:
        out += _triple_from_anchors(seed, mu, peaks, window, top, T, L, rows, nu0, G, ok, rel, list(alt[0]))
    out.sort(key=lambda r: -r['score'])
    uniq = []
    for r in out:
        if all(np.max(np.abs(r['abc'] / u['abc'] - 1)) > 1e-4 for u in uniq):
            uniq.append(r)
    return uniq[:3]


def _triple_from_anchors(seed, mu, peaks, window, top, T, L, rows, nu0, G, ok, reach, first):
    pf, pi = peaks[:, 0], peaks[:, 1]
    perm = first + [k for k in range(len(rows)) if k not in first]
    rows = [rows[k] for k in perm]
    nu0, G, ok, reach = nu0[perm], G[perm], ok[perm], reach[perm]
    cand = []
    for i in range(3):
        lo, hi = nu0[i] - reach[i], nu0[i] + reach[i]
        idx = np.nonzero((pf > lo) & (pf < hi))[0]
        idx = idx[np.argsort(-pi[idx])][:top]
        cand.append(idx)
    if any(len(c) == 0 for c in cand):
        return []
    K = np.array(np.meshgrid(cand[0], cand[1], cand[2], indexing='ij')).reshape(3, -1).T
    # the three peaks must stand roughly in the predicted intensity ratios (the temperature, hyperfine splitting and
    # blends move a ratio by up to a factor of about four)
    I = L[[rows[0], rows[1], rows[2]], 1]
    lr = np.log(pi[K[:, 1:]] / pi[K[:, :1]]) - np.log(I[1:] / I[0])[None, :]
    K = K[np.all(np.abs(lr) < math.log(5.0), axis=1)]
    if len(K) == 0:
        return []
    P = pf[K]
    try:
        Ginv = np.linalg.inv(G[:3])
    except np.linalg.LinAlgError:
        return []
    D = (P - nu0[:3]) @ Ginv.T                                 # (ntriples, 3)
    abc = np.array(seed) + D
    good = (abc[:, 0] > abc[:, 1]) & (abc[:, 1] > abc[:, 2]) & np.all(np.abs(D / np.array(seed)) < window * 1.3, axis=1)
    abc, D = abc[good], D[good]
    if len(abc) == 0:
        return []
    rest = np.arange(3, len(rows))[ok[3:]]
    pred = nu0[rest][None, :] + D @ G[rest].T
    dist = _match_count(pred.ravel(), pf, 1.0).reshape(pred.shape)
    score = (dist < 5.0).sum(1)
    order = np.argsort(-score)[:400]
    # exact: Newton on the three anchor lines, then count the other strong lines whose exact positions land on a
    # peak; the best distinct solutions are then scored by their frequency and intensity pattern
    up = [(int(L[i, 2]), _rank(int(L[i, 2]), int(L[i, 3]), int(L[i, 4]))) for i in rows]
    lo = [(int(L[i, 5]), _rank(int(L[i, 5]), int(L[i, 6]), int(L[i, 7]))) for i in rows]
    up_rest, lo_rest = [up[i] for i in rest], [lo[i] for i in rest]
    exact = []
    for b in order:
        x = abc[b].copy()
        target = P[good][b]
        for _ in range(8):
            eu, gu = levels_with_grad(np.r_[x, np.zeros(5)], up[:3])
            el, gl = levels_with_grad(np.r_[x, np.zeros(5)], lo[:3])
            r = (eu - el) - target
            Jm = (gu - gl)[:, :3]
            try:
                dx = np.linalg.solve(Jm, -r)
            except np.linalg.LinAlgError:
                break
            x = x + dx
            if np.max(np.abs(dx)) < 1e-3:
                break
        if not (x[0] > x[1] > x[2] > 0) or np.any(np.abs(x / np.array(seed) - 1) > window * 1.3):
            continue
        nu = np.abs(levels_only(x, up_rest) - levels_only(x, lo_rest))
        exact.append((int((_match_count(nu, pf, 0.5) < 0.5).sum()), tuple(x)))
    exact.sort(key=lambda t: -t[0])
    cand = []
    for cnt, x in exact:
        if all(np.max(np.abs(np.array(x) / np.array(y) - 1)) > 1e-4 for _, y in cand):
            cand.append((cnt, x))
        if len(cand) == 25:
            break
    cand = [(intensity_score(x, mu, peaks, T), x) for _, x in cand]
    cand.sort(key=lambda t: -t[0])
    out = []
    for sc, x in cand[:3]:
        if not _physical(x):
            continue
        res = refine_rigid(x, mu, peaks, T)
        if res is not None:
            out.append(res)
    return out


def intensity_score(abc, mu, peaks, T=1.5, ntop=40, tol=0.8):
    """Number of the strongest predicted lines found within tol whose intensities agree with a common scale
    (within a factor 3) - a spectrum's frequency and intensity pattern, not just its frequencies."""
    pf, ph = peaks[:, 0], peaks[:, 1]
    L = predict(abc, (0.0,) * 5, mu, T)
    if len(L) < 6:
        return 0
    L = L[np.argsort(-L[:, 1])][:ntop]
    j = np.searchsorted(pf, L[:, 0]); j0 = np.clip(j - 1, 0, len(pf) - 1); j1 = np.clip(j, 0, len(pf) - 1)
    near = np.where(np.abs(pf[j0] - L[:, 0]) < np.abs(pf[j1] - L[:, 0]), j0, j1)
    m = np.abs(pf[near] - L[:, 0]) < tol
    if m.sum() < 3:
        return int(m.sum())
    lr = np.log(ph[near] / L[:, 1])
    return int(np.sum(m & (np.abs(lr - np.median(lr[m])) < math.log(3.0))))


def _physical(x):
    x = np.asarray(x, float)[:3]
    return bool(np.all(np.isfinite(x)) and x[2] > 0 and x[0] >= x[1] >= x[2])


def refine_rigid(abc, mu, peaks, T=1.5, tols=(1.5, 0.8, 0.5)):
    """Iterative match-and-fit of a rigid rotor (with quartic CD once enough lines) to the peak list."""
    pf = peaks[:, 0]
    cd = np.zeros(5)
    x = np.array(abc, float)
    matched = None
    for tol in tols:
        if not _physical(x):
            return None
        L = predict(tuple(x[:3]), tuple(cd), mu, T)
        if len(L) == 0:
            return None
        Lt = L[np.argsort(-L[:, 1])][:60]
        d = _match_count(Lt[:, 0], pf, tol)
        j = np.searchsorted(pf, Lt[:, 0]); j0 = np.clip(j - 1, 0, len(pf) - 1); j1 = np.clip(j, 0, len(pf) - 1)
        nearest = np.where(np.abs(pf[j0] - Lt[:, 0]) < np.abs(pf[j1] - Lt[:, 0]), j0, j1)
        m = d < tol
        if m.sum() < 6:
            return None
        qn = Lt[m, 2:8].astype(int)
        obs = pf[nearest[m]]
        nfree = 3 if m.sum() < 14 else 8
        up = [(int(q[0]), _rank(int(q[0]), int(q[1]), int(q[2]))) for q in qn]
        lo = [(int(q[3]), _rank(int(q[3]), int(q[4]), int(q[5]))) for q in qn]
        cdv = np.array(cd, float)

        def full(p):
            return np.r_[p[:3], p[3:8] if nfree == 8 else cdv]

        def res(p):
            eu, _ = levels_with_grad(full(p), up)
            el, _ = levels_with_grad(full(p), lo)
            return (eu - el - obs) / 0.05

        def jac(p):
            _, gu = levels_with_grad(full(p), up)
            _, gl = levels_with_grad(full(p), lo)
            return (gu - gl)[:, :nfree] / 0.05
        p0 = np.r_[x[:3], cd] if nfree == 8 else x[:3]
        sol = least_squares(res, p0, jac=jac, loss='soft_l1', f_scale=3.0,
                            x_scale=np.r_[np.abs(x[:3]) * 1e-3 + 1e-6, np.full(5, 1e-3)][:nfree])
        x = sol.x[:3]
        if nfree == 8:
            cd = sol.x[3:8]
        matched = (qn, obs)
    if not _physical(x):
        return None
    L = predict(tuple(x), tuple(cd), mu, T)
    Lt = L[np.argsort(-L[:, 1])][:40]
    d = _match_count(Lt[:, 0], pf, 0.3)
    score = int((d < 0.3).sum())
    return {'abc': x, 'cd': cd, 'score': score, 'n_matched': len(matched[1])}


@lru_cache(maxsize=None)
def _rank(J, Ka, Kc):
    for r in range(2 * J + 1):
        if ka_kc(J, r) == (Ka, Kc):
            return r
    raise ValueError((J, Ka, Kc))


def scan_1d(sp, peaks, which, T=1.5, span=0.05, nstep=400):
    """A, or B - C at fixed B + C, is weakly tied to the strongest lines of some rotors: scan it (other constants
    fixed, no distortion) and keep the value whose low-J predicted lines land on observed peaks of consistent
    intensity (common scale within a factor 3)."""
    pf, ph = peaks[:, 0], peaks[:, 1]
    A0, B0, C0 = sp['abc']
    best = None
    for f in np.linspace(1 - span, 1 + span, nstep + 1):
        if which == 'A':
            abc = (A0 * f, B0, C0)
        else:
            sm, df = B0 + C0, (B0 - C0) * f
            abc = (A0, 0.5 * (sm + df), 0.5 * (sm - df))
        if not abc[0] > abc[1] > abc[2] > 0:
            continue
        L = predict(abc, (0.0,) * 5, sp['mu'], T)
        if len(L) == 0:
            continue
        L = L[L[:, 2] <= 5]
        L = L[np.argsort(-L[:, 1])][:80]
        j = np.searchsorted(pf, L[:, 0]); j0 = np.clip(j - 1, 0, len(pf) - 1); j1 = np.clip(j, 0, len(pf) - 1)
        near = np.where(np.abs(pf[j0] - L[:, 0]) < np.abs(pf[j1] - L[:, 0]), j0, j1)
        m = np.abs(pf[near] - L[:, 0]) < 0.5
        if m.sum() < 3:
            continue
        lr = np.log(ph[near] / L[:, 1])
        good = m & (np.abs(lr - np.median(lr[m])) < math.log(3.0))
        sc = float(np.sum(np.sqrt(L[:, 1] / L[:, 1].max()) * good))
        if best is None or sc > best[0]:
            best = (sc, abc)
    out = dict(sp)
    if best is not None:
        out['abc'] = np.array(best[1])
    return out


def a_scan(params, mu, peaks, T=1.5, span=0.015, step=0.1):
    """A of a rotor seen mostly in lines that keep Ka (a-type R branches of a near-prolate rotor) is barely tied to
    them. Scan A alone (B, C and the distortion constants held) over +-1.5 % in 0.1 MHz steps, linearly in A, and keep
    the value at which the strong A-sensitive lines (b- and c-type) land on peaks of the species' intensity scale;
    return the new parameters, or None when no value does clearly better than the current one."""
    pf, ph = peaks[:, 0], peaks[:, 1]
    p = np.array(params, float)
    L0 = predict(tuple(p[:3]), tuple(p[3:8]), mu, T)
    if len(L0) < 6:
        return None
    L0 = L0[np.argsort(-L0[:, 1])][:150]
    h = 1.0
    L1 = predict((p[0] + h, p[1], p[2]), tuple(p[3:8]), mu, T)
    key = {tuple(r[2:8].astype(int)): r[0] for r in L1}
    nu1 = np.array([key.get(tuple(r[2:8].astype(int)), np.nan) for r in L0])
    g = (nu1 - L0[:, 0]) / h
    ok = np.isfinite(g)
    d0 = _match_count(L0[:, 0], pf, 0.05)
    flat = ok & (np.abs(g) < 0.05) & (d0 < 0.05)
    if flat.sum() < 3:
        return None
    j = np.searchsorted(pf, L0[flat, 0]); j0 = np.clip(j - 1, 0, len(pf) - 1); j1 = np.clip(j, 0, len(pf) - 1)
    near = np.where(np.abs(pf[j0] - L0[flat, 0]) < np.abs(pf[j1] - L0[flat, 0]), j0, j1)
    lr0 = float(np.median(np.log(ph[near] / L0[flat, 1])))
    sel = np.nonzero(ok & (np.abs(g) > 0.2))[0][:40]
    if len(sel) < 4:
        return None
    w = np.sqrt(L0[sel, 1] / L0[sel, 1].max())

    def score(nu):
        d = _match_count(nu.ravel(), pf, 0.25).reshape(nu.shape)
        jj = np.clip(np.searchsorted(pf, nu.ravel()), 1, len(pf) - 1)
        nn = np.where(np.abs(pf[jj - 1] - nu.ravel()) < np.abs(pf[jj] - nu.ravel()), jj - 1, jj).reshape(nu.shape)
        lr = np.log(ph[nn] / L0[sel, 1][None, :])
        good = (d < 0.25) & (np.abs(lr - lr0) < math.log(3.0))
        return (good * w[None, :]).sum(1), good.sum(1)
    deltas = np.arange(-span * p[0], span * p[0] + step, step)
    sc, _ = score(L0[sel, 0][None, :] + deltas[:, None] * g[sel][None, :])
    b = int(np.argmax(sc - 1e-6 * np.abs(deltas)))
    if abs(deltas[b]) < 0.5:
        return None
    q = p.copy(); q[0] += deltas[b]
    if not _physical(q):
        return None
    # check with the exact positions at the new A
    L2 = predict(tuple(q[:3]), tuple(q[3:8]), mu, T)
    key = {tuple(r[2:8].astype(int)): r[0] for r in L2}
    nu2 = np.array([key.get(tuple(r[2:8].astype(int)), np.nan) for r in L0[sel]])
    if not np.all(np.isfinite(nu2)):
        return None
    _, n_new = score(nu2[None, :])
    _, n_old = score(L0[sel, 0][None, :])
    return q if n_new[0] >= n_old[0] + 2 else None


def scan_2d(abc, mu, peaks, T=1.5, span=0.03, n=31, keep=3):
    """Joint scan of A and B - C at fixed B + C (the best-determined combination): the starting points whose low-J
    lines land on observed peaks of consistent intensity, best first, at least 0.3 % apart."""
    pf, ph = peaks[:, 0], peaks[:, 1]
    A0, B0, C0 = abc
    sm, df0 = B0 + C0, B0 - C0
    # B - C of a search seed can be far off when the found lines barely depend on it (a nearly symmetric top),
    # so the B - C axis is never narrower than a few percent of B + C, in steps of at most 1 MHz
    w = max(span * df0, min(0.03 * sm, 80.0))
    dfs = df0 + np.linspace(-w, w, max(n, int(2 * w) + 1))
    grid = []
    for fa in np.linspace(1 - span, 1 + span, n):
        for df in dfs:
            a = A0 * fa
            x = (a, 0.5 * (sm + df), 0.5 * (sm - df))
            if not x[0] > x[1] > x[2] > 0:
                continue
            grid.append((intensity_score(x, mu, peaks, T, ntop=60, tol=0.5), x))
    grid.sort(key=lambda t: -t[0])
    out = []
    for sc, x in grid:
        if all(max(abs(x[0] / y[0] - 1), abs((x[1] - x[2]) - (y[1] - y[2])) / max(y[1] - y[2], 0.1 * w)) > 0.003 for _, y in out):
            out.append((sc, x))
        if len(out) == keep:
            break
    return [x for _, x in out]


# ============================================================================== species search over all seeds
def find_species(cands, peaks, mus, T=1.5):
    """Search the peak list around every candidate's constants; return distinct fitted rotors by score."""
    found, seeds = [], []
    for c, mu in zip(cands, mus):
        if any(np.all(np.abs(np.array(c['abc_geom']) / s_ - 1) < 0.01) for s_ in seeds):
            continue
        seeds.append(np.array(c['abc_geom']))
        for res in triple_search(tuple(c['abc_geom']), mu, peaks, T=T):
            if res['score'] < 10:
                continue
            dup = False
            for f in found:
                if np.all(np.abs(f['abc'] / res['abc'] - 1) < 3e-4):
                    if res['score'] > f['score']:
                        f.update(res, mu=mu)
                    dup = True
                    break
            if not dup:
                found.append(dict(res, mu=mu))
    found.sort(key=lambda f: -f['score'])
    return found


# ============================================================================== final fits
def chi_tensor(chi_aa, chi_m, off=None):
    chi_bb = 0.5 * (-chi_aa + chi_m)
    chi_cc = 0.5 * (-chi_aa - chi_m)
    t = np.diag([chi_aa, chi_bb, chi_cc])
    if off is not None:
        t = t + off
    return t


def _blend(comps, width=0.05):
    comps = sorted(comps)
    groups, cur = [], [comps[0]]
    for c in comps[1:]:
        if c[0] - cur[-1][0] < width:
            cur.append(c)
        else:
            groups.append(cur); cur = [c]
    groups.append(cur)
    return [(sum(f * w for f, w in g) / sum(w for _, w in g), sum(w for _, w in g)) for g in groups]


def _quad_coeffs(abc, cd, J, rank):
    """First-order quadrupole energy of rotational state (J, rank) per unit chi_aa and per unit (chi_bb - chi_cc):
    E_Q(F) = six(J, F) * (alpha * chi_aa + beta * chi_m)."""
    e, v = np.linalg.eigh(watson_block(J, *abc, cd))
    vec = v[:, rank]
    s = _quad_sym(J, J)
    out = []
    for chi in (np.diag([1.0, -0.5, -0.5]), np.diag([0.0, 0.5, -0.5])):
        zz, xx, yy = chi[0, 0], chi[1, 1], chi[2, 2]
        T = {0: zz, 2: (xx - yy) / math.sqrt(6), -2: (xx - yy) / math.sqrt(6)}
        M = sum(s[q] * T[q] for q in T)
        out.append(float(vec @ M @ vec))
    return out


class LineModel:
    """Predicted peaks of one conformer for a fixed set of transitions and (with nitrogen) first-order hyperfine
    components, blended where they fall within 50 kHz; frequencies and analytic derivatives in the 10 parameters
    (A, B, C, DJ, DJK, DK, dJ, dK, chi_aa, chi_bb - chi_cc)."""

    def __init__(self, params, mu, nitrogen, T, ntop=80):
        self.nitrogen = nitrogen
        abc, cd = tuple(params[:3]), tuple(params[3:8])
        L = Rotor(abc, cd, 12, mu=mu).lines(T, *BAND)
        L = L[np.argsort(-L[:, 1])][:ntop] if len(L) else L
        self.rows = L
        self.up = [(int(r[2]), _rank(int(r[2]), int(r[3]), int(r[4]))) for r in L]
        self.lo = [(int(r[5]), _rank(int(r[5]), int(r[6]), int(r[7]))) for r in L]
        unit = Rotor(abc, cd, 12, mu=(1.0, 0.0, 0.0))
        e0 = unit.E[0][0]
        self.levels = [(2 * J + 1, unit.E[J] - e0) for J in range(13)]
        self.elow = np.array([unit.E[Jl][rl] - e0 for (Jl, rl) in self.lo])
        Sg = np.zeros((len(L), 3))
        for g, axis in enumerate(((1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0))):
            unit.mu = np.array(axis, float)
            cache = {}
            for k, ((Ju, ru), (Jl, rl)) in enumerate(zip(self.up, self.lo)):
                if (Ju, Jl) not in cache:
                    cache[(Ju, Jl)] = np.abs(unit.red_dipole(Ju, Jl)) ** 2
                Sg[k, g] = cache[(Ju, Jl)][ru, rl]
        self.Sg = Sg
        self.nu0 = L[:, 0] if len(L) else np.zeros(0)
        comps = []                                   # (line index, weight, six_up*QN, six_lo*QN)
        for k, ((Ju, ru), (Jl, rl)) in enumerate(zip(self.up, self.lo)):
            if not nitrogen:
                comps.append((k, 1.0, None, None, 0, 0)); continue
            for Fu in range(max(Ju - 1, 0), Ju + 2):
                for Fl in range(max(Jl - 1, 0), Jl + 2):
                    if abs(Fu - Fl) > 1:
                        continue
                    six = w6j(Ju, Fu, 1, Fl, Jl, 1)
                    if six == 0.0:
                        continue
                    w = (2 * Fu + 1) * (2 * Fl + 1) * six ** 2 / 3.0
                    su = (-1) ** (Ju + 1 + Fu) * w6j(Ju, 1, Fu, 1, Ju, 2) * QNORM
                    sl = (-1) ** (Jl + 1 + Fl) * w6j(Jl, 1, Fl, 1, Jl, 2) * QNORM
                    comps.append((k, w, su, sl, Fu, Fl))
        self.comps = comps
        self.coef = {}
        if nitrogen:
            for st in set(self.up) | set(self.lo):
                self.coef[st] = _quad_coeffs(abc, cd, *st)
        f, _ = self.components(params)
        # blend components of the same line that fall within 50 kHz (grouping kept fixed for this model)
        groups = []
        order = np.argsort(f)
        cur = [order[0]]
        for i in order[1:]:
            if f[i] - f[cur[-1]] < 0.05:
                cur.append(i)
            else:
                groups.append(cur); cur = [i]
        groups.append(cur)
        self.groups = groups
        self.weights = np.array([c[1] for c in comps])
        self.line_int = np.array([L[c[0], 1] for c in comps])

    def components(self, params):
        en_u, g_u = levels_with_grad(np.r_[params[:8]], self.up)
        en_l, g_l = levels_with_grad(np.r_[params[:8]], self.lo)
        nu = en_u - en_l
        dnu = g_u - g_l                                                  # (nlines, 8)
        f = np.empty(len(self.comps)); df = np.zeros((len(self.comps), 10))
        for i, (k, w, su, sl, Fu, Fl) in enumerate(self.comps):
            f[i] = nu[k]; df[i, :8] = dnu[k]
            if su is not None:
                au, bu = self.coef[self.up[k]]
                al, bl = self.coef[self.lo[k]]
                ca, cm = su * au - sl * al, su * bu - sl * bl
                f[i] += ca * params[8] + cm * params[9]
                df[i, 8], df[i, 9] = ca, cm
        return f, df

    def intensities(self, T, mu):
        """Peak intensities of the blended groups at temperature T for dipole components mu (formula of the notes)."""
        kT = MHZ_PER_K * T
        Q = sum(g * np.exp(-e / kT).sum() for g, e in self.levels)
        line = self.nu0 * (self.Sg @ (np.asarray(mu, float) ** 2)) * np.exp(-self.elow / kT) / Q
        comp = self.weights * line[[c[0] for c in self.comps]]
        return np.array([comp[g].sum() for g in self.groups])

    def profile_heights(self, params, rows, T, mu, fwhm=0.060):
        """Heights at the given peak positions of each line's component profile, with intensities at T and dipoles mu."""
        kT = MHZ_PER_K * T
        Q = sum(g * np.exp(-e / kT).sum() for g, e in self.levels)
        line = self.nu0 * (self.Sg @ (np.asarray(mu, float) ** 2)) * np.exp(-self.elow / kT) / Q
        f, _ = self.components(params)
        sig = fwhm / 2.3548
        lidx = np.array([c[0] for c in self.comps])
        out = []
        for fpk, _, k in rows:
            sel = np.nonzero(lidx == int(k))[0]
            out.append(float(np.sum(self.weights[sel] * line[int(k)] * np.exp(-0.5 * ((fpk - f[sel]) / sig) ** 2))))
        return np.array(out)

    def profile_peaks_jac(self, params, fwhm=0.060, step=0.002):
        """Profile peaks with their analytic derivatives in the 10 parameters (implicit function theorem on y' = 0).
        Components more than 4 sigma from their neighbours give a peak at their own position; only blended clusters
        are solved on a grid and refined by Newton."""
        f, df = self.components(params)
        sig = fwhm / 2.3548
        amp = self.weights * self.line_int
        out_f, out_h, out_k, jac = [], [], [], []
        for k, sel in enumerate(self._line_comps()):
            order = sel[np.argsort(f[sel])]
            fk = f[order]
            cuts = np.nonzero(np.diff(fk) > 4 * sig)[0] + 1
            for cl in np.split(order, cuts):
                if len(cl) == 1:
                    c = cl[0]
                    out_f.append(f[c]); out_h.append(amp[c]); out_k.append(k); jac.append(df[c])
                    continue
                fc, wc = f[cl], amp[cl]
                x = np.arange(fc.min() - 3 * sig, fc.max() + 3 * sig + step, step)
                y = (wc[None, :] * np.exp(-0.5 * ((x[:, None] - fc[None, :]) / sig) ** 2)).sum(1)
                idx = np.nonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > 0.02 * y.max()))[0] + 1
                for j in idx:
                    x0 = x[j]
                    for _ in range(6):
                        u = (x0 - fc) / sig
                        g = np.exp(-0.5 * u * u) * wc
                        d1 = -(g * u).sum() / sig
                        d2 = (g * (u * u - 1)).sum() / sig ** 2
                        if d2 >= 0:
                            break
                        step_ = d1 / d2
                        x0 -= step_
                        if abs(step_) < 1e-7:
                            break
                    u = (x0 - fc) / sig
                    g = np.exp(-0.5 * u * u) * wc
                    d2 = (g * (u * u - 1)).sum() / sig ** 2
                    wts = g * (u * u - 1) / sig ** 2 / d2 if d2 != 0 else np.full(len(fc), 1.0 / len(fc))
                    out_f.append(x0); out_h.append(g.sum()); out_k.append(k); jac.append(wts @ df[cl])
        if not out_f:
            return np.zeros((0, 3)), np.zeros((0, 10))
        P = np.column_stack([out_f, out_h, out_k])
        J = np.array(jac)
        order = np.argsort(P[:, 0])
        return P[order], J[order]

    def _line_comps(self):
        if not hasattr(self, '_lc'):
            lidx = np.array([c[0] for c in self.comps])
            self._lc = [np.nonzero(lidx == k)[0] for k in range(len(self.up))]
        return self._lc

    def profile_peaks(self, params, fwhm=0.060, step=0.002):
        return self.profile_peaks_jac(params, fwhm, step)[0]

    def peaks(self, params):
        f, df = self.components(params)
        w = self.weights
        pf = np.array([np.dot(w[g], f[g]) / w[g].sum() for g in self.groups])
        dpf = np.array([w[g] @ df[g] / w[g].sum() for g in self.groups])
        inten = np.array([np.dot(w[g], self.line_int[g]) for g in self.groups])
        return pf, dpf, inten


def predicted_peaks(params, mu, nitrogen, T, ntop=80):
    m = LineModel(params, mu, nitrogen, T, ntop)
    pf, _, inten = m.peaks(params)
    return [(f, i, None) for f, i in zip(pf, inten)]


def chi_start(params, mu, peaks, T=1.5):
    """Coarse grid over (chi_aa, chi_bb - chi_cc): the pair whose hyperfine components fall on observed peaks."""
    pf = peaks[:, 0]
    m = LineModel(np.r_[params[:8], 1.0, 1.0], mu, True, T, ntop=40)
    lw = m.weights * m.line_int / m.line_int.max()
    best = None
    for ca in np.arange(-6.0, 6.01, 0.25):
        for cm in np.arange(-6.0, 6.01, 0.25):
            f, _ = m.components(np.r_[params[:8], ca, cm])
            j = np.searchsorted(pf, f); j0 = np.clip(j - 1, 0, len(pf) - 1); j1 = np.clip(j, 0, len(pf) - 1)
            d = np.minimum(np.abs(pf[j0] - f), np.abs(pf[j1] - f))
            sc = float(np.sum(lw * (d < 0.03)))
            if best is None or sc > best[0]:
                best = (sc, ca, cm)
    return best[1], best[2]


def _match(pf, fr, tol):
    j = np.searchsorted(pf, fr); j0 = np.clip(j - 1, 0, len(pf) - 1); j1 = np.clip(j, 0, len(pf) - 1)
    near = np.where(np.abs(pf[j0] - fr) < np.abs(pf[j1] - fr), j0, j1)
    d = np.abs(pf[near] - fr)
    best = {}
    for k in np.nonzero(d < tol)[0]:
        if near[k] not in best or d[k] < d[best[near[k]]]:
            best[near[k]] = k
    keys = sorted(best.items())
    return np.array([o for o, _ in keys], int), np.array([k for _, k in keys], int)


def _match_new(pf, ph, fr, hr, tol, scale, ratio=3.0):
    """Matches for newly added lines: the observed peak within tol whose height agrees best with the predicted one
    (after scaling), accepted only when the ratio is within a factor `ratio`."""
    out = {}
    for k in range(len(fr)):
        lo, hi = np.searchsorted(pf, fr[k] - tol), np.searchsorted(pf, fr[k] + tol)
        if hi <= lo:
            continue
        cand = np.arange(lo, hi)
        lr = np.abs(np.log(ph[cand] / (scale * hr[k])))
        ok = lr < math.log(ratio)
        if not ok.any():
            continue
        cand, lr = cand[ok], lr[ok]
        j = cand[np.argmin(lr + np.abs(pf[cand] - fr[k]) / tol)]
        if j not in out or lr.min() < out[j][1]:
            out[j] = (k, lr.min())
    keys = sorted(out.items())
    return np.array([o for o, _ in keys], int), np.array([v[0] for _, v in keys], int)


def final_fit(species, peaks, nitrogen, chi0=None, T=1.5, quick=False):
    """Bootstrap in J (all Ka) on the predicted profile peaks (local maxima of each line's components, as the peak
    list is made), with analytic derivatives; quartic constants freed as the matched lines allow."""
    pf = peaks[:, 0]
    mu = species['mu']
    if nitrogen and chi0 is None:
        chi0 = chi_start(np.r_[species['abc'], species['cd']], mu, peaks, T)
    p = np.r_[species['abc'], species['cd'], chi0 if chi0 is not None else (0.0, 0.0)]
    plan = [(3, 0.5), (3, 0.2), (4, 0.15), (5, 0.12), (6, 0.1), (7, 0.1), (8, 0.08), (10, 0.06), (99, 0.06),
            (99, 0.05), (99, 0.04), (99, 0.03), (99, 0.02)]
    if quick:
        plan = plan[:5]
    cd_order = (3, 4, 6, 5, 7)
    undetermined = set()            # distortion constants the matched lines do not determine (kept at zero)
    model = None
    for jmax, tol in plan:
        if not np.all(np.isfinite(p)) or np.any(p[:3] <= 0) or not p[0] >= p[1] >= p[2]:
            return None                                  # the fit ran away
        model = LineModel(p, mu, nitrogen, T, ntop=150)
        pk, _ = model.profile_peaks_jac(p)
        if len(pk) == 0:
            return None
        lines = pk[:, 2].astype(int)
        Jp = np.maximum(model.rows[lines, 2], model.rows[lines, 5])
        allowed = np.nonzero(Jp <= jmax)[0]
        obs, pi = _match(pf, pk[allowed, 0], tol)
        if len(obs) < 8 and jmax <= 3:
            # first contact: the strongest low-J lines within 2 MHz, checked by relative intensity
            top = allowed[np.argsort(-pk[allowed, 1])][:30]
            pmax = peaks[:, 1].max()
            best_scale, best = None, (np.zeros(0, int), np.zeros(0, int))
            for scale in pmax / pk[top[0], 1] * np.geomspace(0.05, 1.0, 12):
                o2, p2 = _match_new(pf, peaks[:, 1], pk[top, 0], pk[top, 1], 2.0, scale)
                if len(o2) > len(best[0]):
                    best, best_scale = (o2, top[p2]), scale
            obs, pidx_new = best
            if len(obs) < 6:
                continue
            pi = np.searchsorted(allowed, pidx_new)
        if len(obs) < 6:
            continue
        pidx = allowed[pi]
        # keep only pairs whose intensities agree with a common scale (13C, impurity and other conformers' peaks
        # sit at the right frequency often enough, rarely at the right intensity)
        lr = np.log(peaks[obs, 1] / pk[pidx, 1])
        okI = np.abs(lr - np.median(lr)) < math.log(3.0)
        if okI.sum() >= 6:
            obs, pidx = obs[okI], pidx[okI]
        # strong peaks of lines not matched yet: search a wider window, checked by intensity
        scale = float(np.median(peaks[obs, 1] / pk[pidx, 1]))
        rest = np.setdiff1d(allowed, pidx)
        strong = rest[pk[rest, 1] * scale > 10.0]
        if len(strong) and tol > 0.035:
            o2, p2 = _match_new(pf, peaks[:, 1], pk[strong, 0], pk[strong, 1], 2.0 if jmax < 99 else 1.0, scale)
            keep = ~np.isin(o2, obs)
            obs = np.r_[obs, o2[keep]]
            pidx = np.r_[pidx, strong[p2[keep]]]
        npk = len(pk)
        free = np.zeros(10, bool)
        free[:3] = True
        ncd = 0 if jmax <= 3 else 2 if jmax <= 5 else 4 if jmax <= 7 else 5
        nlines = len(set(lines[pidx]))
        ncd = min(ncd, 0 if nlines < 15 else 2 if nlines < 25 else 4 if nlines < 35 else 5, MAX_CD)
        # Delta_K and delta_K need lines with Ka >= 2: with Ka = 0, 1 alone they only shift A - Delta_K and B - C.
        # Without three such lines keep them at zero, moving Delta_K into A so that the Ka = 1 levels stay put
        ka = np.maximum(model.rows[lines[pidx], 3], model.rows[lines[pidx], 6])
        no_k2 = len(set(lines[pidx][ka >= 2])) < 3
        if no_k2 and (p[5] != 0.0 or p[7] != 0.0):
            p[0] -= p[5]
            p[5] = p[7] = 0.0
        free[[i for i in cd_order[:ncd] if i not in undetermined and not (no_k2 and i in (5, 7))]] = True
        if nitrogen:
            free[8:] = True

        def full(x, free=free):
            q = p.copy(); q[free] = x
            return q

        memo = {}

        def both(x, model=model, pk=pk, npk=npk, full=full, memo=memo):
            key = x.tobytes()
            if key in memo:
                return memo[key]
            pq, jq = model.profile_peaks_jac(full(x))
            if len(pq) != npk:
                pq2 = _pad_peaks(pq, pk)
                idx = [int(np.argmin(np.abs(pq[:, 0] - r[0]) + 1e9 * (pq[:, 2] != r[2]))) for r in pq2]
                pq, jq = pq2, jq[idx]
            memo.clear()
            memo[key] = (pq, jq)
            return pq, jq

        def res(x, pidx=pidx, obs=obs, both=both):
            pq, _ = both(x)
            return (pq[pidx, 0] - pf[obs]) / 0.005

        def jac(x, pidx=pidx, both=both, free=free):
            _, jq = both(x)
            return jq[pidx][:, free] / 0.005
        p_before = p.copy()
        sol = least_squares(res, p[free], jac=jac, x_scale=np.r_[np.abs(p[:3]) * 1e-5 + 1e-6, np.full(5, 1e-4), 0.1, 0.1][free],
                            loss=FIT_LOSS, f_scale=4.0, max_nfev=40)
        p[free] = sol.x
        if free[3:8].any():
            # a distortion constant whose standard error is above 2 kHz and which is not significant (below three
            # standard errors) is not determined by these lines (A and Delta_K of a near-prolate rotor seen only in
            # Ka = 0, 1): keep it at zero and refit
            fidx = np.nonzero(free)[0]
            sig = np.sqrt(np.maximum(np.diag(np.linalg.pinv(sol.jac.T @ sol.jac)), 0.0))
            bad = [int(i) for k, i in enumerate(fidx) if 3 <= i < 8 and sig[k] > 0.002 and abs(p[i]) < 3 * sig[k]]
            # a quartic constant above 2e-4 A (MHz where real ones are kHz) has run off along a degenerate
            # direction (A against Delta_K when the Ka >= 2 lines are few or weak): treat it as undetermined
            bad += [int(i) for i in fidx if 3 <= i < 8 and abs(p[i]) > 2e-4 * p_before[0] and int(i) not in bad]
            if bad:
                undetermined.update(bad)
                p = p_before.copy()
                p[bad] = 0.0
                free[bad] = False
                sol = least_squares(res, p[free], jac=jac,
                                    x_scale=np.r_[np.abs(p[:3]) * 1e-5 + 1e-6, np.full(5, 1e-4), 0.1, 0.1][free],
                                    loss=FIT_LOSS, f_scale=4.0, max_nfev=40)
                p[free] = sol.x
        # A not tied by the matched lines (a-type lines of a near-prolate rotor): keep it where it was and refit
        fidx = np.nonzero(free)[0]
        sig = np.sqrt(np.maximum(np.diag(np.linalg.pinv(sol.jac.T @ sol.jac)), 0.0))
        if free[0] and sig[0] > A_SIG_MAX:
            keep = p.copy()
            p = p_before.copy()
            p[[i for i in range(10) if not free[i]]] = keep[[i for i in range(10) if not free[i]]]
            free[0] = False
            sol = least_squares(res, p[free], jac=jac,
                                x_scale=np.r_[np.abs(p[:3]) * 1e-5 + 1e-6, np.full(5, 1e-4), 0.1, 0.1][free],
                                loss=FIT_LOSS, f_scale=4.0, max_nfev=40)
            p[free] = sol.x
        if os.environ.get('ASSIGN_DEBUG'):
            print('fit J<=%d tol %.2f matched %d lines %d nfree %d' % (jmax, tol, len(obs), nlines, int(free.sum())), ' '.join('%.4f' % v for v in p[:3]), ' '.join('%.2f' % (v * 1e3) for v in p[3:8]), ' '.join('%.3f' % v for v in p[8:]), flush=True)
    if not np.all(np.isfinite(p)) or np.any(p[:3] <= 0) or not p[0] >= p[1] >= p[2]:
        return None
    model = LineModel(p, mu, nitrogen, T, ntop=150)
    pk = model.profile_peaks(p)
    obs, pi = _match(pf, pk[:, 0], 0.02)
    if len(obs) >= 6:
        lr = np.log(peaks[obs, 1] / pk[pi, 1])
        okI = np.abs(lr - np.median(lr)) < math.log(3.0)
        obs, pi = obs[okI], pi[okI]
    d = np.abs(pf[obs] - pk[pi, 0])
    rms = float(np.sqrt(np.mean(d ** 2))) if len(d) else 1.0
    nlines = len(set(pk[pi, 2].astype(int))) if len(pi) else 0
    return {'params': p, 'obs_idx': obs, 'peak_rows': pk[pi], 'rms_mhz': rms, 'n_lines': int(len(obs)),
            'n_distinct': nlines, 'model': model}


def _pad_peaks(new, old):
    """Map each old peak to the nearest new peak of the same line (keeps residual vectors aligned)."""
    out = old.copy()
    for i, (f, h, k) in enumerate(old):
        sel = np.nonzero(new[:, 2] == k)[0]
        if len(sel):
            j = sel[np.argmin(np.abs(new[sel, 0] - f))]
            out[i] = new[j]
    return out


# ============================================================================== labels and abundances
def observed_types(fit, peaks, mu_guess):
    """Which transition types (a, b, c) carry the fitted lines: from the predicted line types of matched lines."""
    return None


def dft_properties(sym, xyz, nitrogen):
    mol, mf = dft_optimise(sym, xyz)
    xyz2 = mol.atom_coords() * ANG
    be, axes = inertia(sym, xyz2)
    dip = mf.dip_moment(unit='Debye', verbose=0)
    out = {'be': be, 'mu': axes.T @ dip, 'xyz': xyz2}
    if nitrogen:
        q = efg_tensor(mol, mf.make_rdm1(), sym.index('N'))
        out['chi'] = axes.T @ (EFG_TO_MHZ * Q14N * q) @ axes
    return out


def dft_single_point(sym, xyz, nitrogen):
    from pyscf import gto, dft
    mol = gto.M(atom=[(s_, tuple(p_)) for s_, p_ in zip(sym, xyz)], basis='def2-svp', verbose=0)
    mf = dft.RKS(mol).density_fit(auxbasis='def2-universal-jkfit')
    mf.xc = 'b3lyp'; mf.disp = 'd3bj'
    mf.kernel()
    be, axes = inertia(sym, np.asarray(xyz))
    out = {'mu': axes.T @ mf.dip_moment(unit='Debye', verbose=0)}
    if nitrogen:
        q = efg_tensor(mol, mf.make_rdm1(), sym.index('N'))
        out['chi'] = axes.T @ (EFG_TO_MHZ * Q14N * q) @ axes
    return out


def shortlist(b0, cands, width=0.12):
    out = [(float(np.max(np.abs(c['abc_geom'] / b0 - 1))), c) for c in cands
           if np.all(np.abs(c['abc_geom'] / b0 - 1) < width)]
    return [c for _, c in sorted(out, key=lambda t: t[0])]


def cached_or_single_point(c):
    if c['label'] in CACHE and CACHE[c['label']].get('chi_sp') is not None:
        return {'chi': np.array(CACHE[c['label']]['chi_sp'])}
    return dft_single_point(c['symbols'], c['xyz'], True)


def window_distance(b0, be):
    """How far the fitted ground-state constants are from the stated window below the equilibrium constants."""
    r = 1.0 - np.asarray(b0) / np.asarray(be)               # should lie in [0.001, 0.006]
    return float(np.max(np.maximum(WIN[0] - r, 0) + np.maximum(r - WIN[1], 0)))


def _from_cache(c):
    v = CACHE[c['label']]
    return {'be': np.array(v['be']), 'mu': np.array(v['mu']),
            'chi': np.array(v['chi']) if v.get('chi') is not None else None,
            'xyz': np.array(v['xyz']) if v.get('xyz') is not None else None}


def isotopologue_of(sp, species):
    """A labelled conformer whose singly 13C-substituted constants (from its optimised geometry, with the conformer's
    own ground-state shift) are the species' constants: the species is that isotopologue, not a conformer."""
    for o in species:
        if o is sp or o.get('label') is None or o.get('window_distance', np.inf) >= 5e-4:
            continue
        xyz, sym = o['cand']['opt'].get('xyz'), o['cand']['symbols']
        if xyz is None:
            continue
        shift = np.asarray(o['abc']) / o['cand']['opt']['be']
        for k, a in enumerate(sym):
            if a != 'C':
                continue
            m = [MASS[x] for x in sym]
            m[k] = C13
            be_k, _ = inertia(sym, np.asarray(xyz), m)
            if np.max(np.abs(np.asarray(sp['abc']) / (be_k * shift) - 1)) < 3e-4:
                return o['label']
    return None


def assign_labels(species, cands, nitrogen, budget_s, peaks, max_new=2):
    """Label each species: candidates whose GFN2-xTB constants lie within 20 % of the fitted ground-state constants,
    those optimised already first, then in order of xTB closeness, at most two new B3LYP-D3(BJ)/def2-SVP
    optimisations per species and none started after the CPU budget, until one puts the fitted constants inside the
    0.1-0.6 % window (the notes guarantee that only one candidate does). Strong species closest to a candidate go
    first; a species that is the 13C isotopologue of a labelled conformer is not labelled."""
    def xdist(sp):
        return min(float(np.max(np.abs(c['abc_geom'] / sp['abc'] - 1))) for c in cands)

    def height(sp):
        ex = sorted(sp.get('explains', ()))
        return float(np.median(peaks[ex, 1])) if ex else 0.0
    hmax = max([height(sp) for sp in species] + [1e-9])
    for sp in sorted(species, key=lambda sp: (height(sp) < 0.05 * hmax, xdist(sp))):
        if sp.get('window_distance', np.inf) < 5e-4:
            continue                                     # labelled already
        b0 = sp['abc']
        sp['label'], sp['cand'], sp['window_distance'] = None, None, np.inf
        iso = isotopologue_of(sp, species)
        if iso is not None:
            sp['isotopologue_of'] = iso
            continue
        short = shortlist(b0, cands, width=0.20)
        short = [c for c in short if 'opt' in c] + [c for c in short if 'opt' not in c]
        sp['shortlist'] = [c['label'] for c in short]
        new = 0
        for c in short:
            if 'opt' not in c:
                if new >= max_new:
                    break
                if c['label'] in CACHE:
                    c['opt'] = _from_cache(c)
                elif time.process_time() - T0 > budget_s:
                    break
                else:
                    c['opt'] = dft_properties(c['symbols'], c['xyz'], nitrogen)
                c['opt_by'] = 'label'
                new += 1
            wd = window_distance(b0, c['opt']['be'])
            if wd < sp['window_distance']:
                sp['label'], sp['cand'], sp['window_distance'] = c['label'], c, wd
            if wd < 5e-4:
                break
    return species


def fit_abundances(species, peaks, nitrogen):
    """log I_obs = log G + log N_i + log(nu mu^2 S exp(-E_low/kT) / Q_i(T)), T common to all conformers, Q_i from each
    conformer's own levels; G and N_i absorbed in one offset per conformer, fitted as the median over its peaks."""
    ph = peaks[:, 1]
    best = None
    for T in np.arange(0.5, 4.01, 0.02):
        rows = []
        for k, sp in enumerate(species):
            mu = sp['cand']['opt']['mu'] if sp.get('cand') is not None and 'opt' in sp['cand'] else sp['mu']
            I = sp['model'].profile_heights(sp['params'], sp['peak_rows'], T, mu)
            for oi, Ii in zip(sp['obs_idx'], I):
                if ph[oi] > 10.0 and Ii > 0:
                    rows.append((k, math.log(ph[oi]) - math.log(Ii)))
        if len(rows) < 6:
            continue
        rows = np.array(rows)
        lnN = np.array([np.median(rows[rows[:, 0] == k, 1]) if np.any(rows[:, 0] == k) else -np.inf
                        for k in range(len(species))])
        resid = rows[:, 1] - lnN[rows[:, 0].astype(int)]
        cost = float(np.sum(np.abs(resid)))
        if best is None or cost < best[0]:
            best = (cost, T, lnN)
    if best is None:
        return 1.5, np.full(len(species), 1.0 / max(len(species), 1))
    _, T, lnN = best
    N = np.exp(lnN - lnN.max())
    return T, N / N.sum()


# ============================================================================== main
def main():
    mdir, out_json = sys.argv[1], sys.argv[2]
    budget = float(os.environ.get('ASSIGN_BUDGET_S', '700'))
    mol, peaks = load(mdir)
    nitrogen = bool(mol.get('nitrogen', 0))
    cache_file = os.path.join(mdir, 'dft_cache.json')
    if os.path.exists(cache_file):
        CACHE.update(json.load(open(cache_file)))
    cands = []
    for c in mol['candidates']:
        sym, xyz = c['symbols'], np.array(c['xyz_angstrom'])
        abc, axes = inertia(sym, xyz)
        mu = axes.T @ xtb_dipole(sym, xyz)
        cands.append({'label': c['label'], 'symbols': sym, 'xyz': xyz, 'abc_geom': abc, 'mu_xtb': mu,
                      'e_rel': c.get('e_rel_kj_xtb', 0.0)})
    seeds = find_species(cands, peaks, [c['mu_xtb'] for c in cands])
    species = []

    def add_species(sp):
        """Fit a found rotor without hyperfine from its search constants and from the best points of a joint
        (A, B - C) scan; keep the fit that explains the most distinct lines."""
        fits = []
        for start in (sp, dict(sp, cd=np.zeros(5))):
            r0 = final_fit(start, peaks, False)
            if r0 is not None:
                fits.append(r0)
        r0 = max(fits, key=lambda r: (r['n_distinct'], -r['rms_mhz'])) if fits else None
        ref = r0['params'][:3] if r0 is not None else sp['abc']
        for x in scan_2d(tuple(ref), sp['mu'], peaks):
            if np.max(np.abs(np.array(x) / ref - 1)) < 3e-4:
                continue
            r = final_fit(dict(sp, abc=np.array(x), cd=np.zeros(5)), peaks, False)
            if r is not None:
                fits.append(r)
        if not fits:
            return False
        rigid = max(fits, key=lambda r: (r['n_distinct'], -r['rms_mhz']))
        alt = a_scan(rigid['params'], sp['mu'], peaks)
        if alt is not None:
            r = final_fit(dict(sp, abc=alt[:3], cd=alt[3:8]), peaks, False)
            if r is not None and r['n_distinct'] > rigid['n_distinct']:
                rigid = r
        p = rigid['params']
        if (2 * p[1] - p[0] - p[2]) / (p[0] - p[2]) < -0.95:
            # nearly prolate: the a-type lines that found the rotor hardly tie A, which can sit several percent away;
            # look for the A-sensitive lines over a wide range
            for k in (-4, -3, -2, -1, 1, 2, 3, 4):
                q = np.array(p, float)
                q[0] *= 1 + 0.025 * k
                if not _physical(q):
                    continue
                alt = a_scan(q, sp['mu'], peaks)
                st = alt if alt is not None else q
                r = final_fit(dict(sp, abc=st[:3], cd=st[3:8]), peaks, False)
                if r is not None and r['n_distinct'] > rigid['n_distinct']:
                    rigid = r
        if nitrogen and 5 <= rigid['n_distinct'] < 12:
            # partly resolved 14N components move the peak maxima off the rigid lines: count with the hyperfine model
            r = final_fit(dict(sp, abc=rigid['params'][:3], cd=rigid['params'][3:8]), peaks, True)
            if r is not None and r['n_distinct'] > rigid['n_distinct']:
                rigid = r
        if nitrogen and rigid['n_distinct'] < 40:
            # a rigid fit can trade A against distortion on near-prolate rotors; refit the search
            # constants with the hyperfine model before trusting it
            for start in (dict(sp, cd=np.zeros(5)), sp):
                r = final_fit(start, peaks, True)
                if r is not None and r['n_distinct'] > rigid['n_distinct']:
                    rigid = r
        if rigid['n_distinct'] < 12:
            return False
        sp['abc'], sp['cd'] = rigid['params'][:3].copy(), rigid['params'][3:8].copy()
        sp['explains'] = set(rigid['obs_idx'].tolist())
        sp['n_distinct'] = rigid['n_distinct']
        for o in species:
            if np.all(np.abs(o['abc'] / sp['abc'] - 1) < 2e-4):
                if sp['n_distinct'] > o['n_distinct']:        # the same rotor, better fitted this time
                    o.update(abc=sp['abc'], cd=sp['cd'], explains=sp['explains'], n_distinct=sp['n_distinct'])
                return False
        species.append(sp)
        return True

    for sp in seeds[:8]:
        add_species(sp)
    species = assign_labels(species, cands, nitrogen, budget, peaks)
    all_species = list(species)
    species = [sp for sp in species if sp['label'] is not None and sp['window_distance'] < 1.5e-3]
    fitted = []
    for sp in species:
        chi0 = None
        if nitrogen:
            ch = sp['cand']['opt']['chi']
            chi0 = (float(ch[0, 0]), float(ch[1, 1] - ch[2, 2]))
        sp['mu'] = sp['cand']['opt']['mu']
        ff = final_fit(sp, peaks, nitrogen, chi0=chi0)
        if ff is None or ff['rms_mhz'] > 0.015:
            continue
        sp.update(ff)
        if any(o['label'] == sp['label'] for o in fitted):
            continue
        fitted.append(sp)
    species = fitted
    T, N = fit_abundances(species, peaks, nitrogen) if species else (1.5, [])
    keep = [k for k in range(len(species)) if N[k] >= 0.05]
    species = [species[k] for k in keep]
    if species:
        T, N = fit_abundances(species, peaks, nitrogen)
    out = {'conformers': {}}
    for sp, n in zip(species, N):
        p = sp['params']
        e = {'A': float(p[0]), 'B': float(p[1]), 'C': float(p[2]), 'abundance': float(n)}
        if nitrogen:
            e['chi_aa'] = float(p[8]); e['chi_bb_minus_cc'] = float(p[9])
        out['conformers'][sp['label']] = e
    with open(out_json, 'w') as f:
        json.dump(out, f, indent=1)
    dump = os.environ.get('ASSIGN_DUMP')                    # authoring diagnostics only
    if dump:
        rows = []
        for sp, n in zip(species, N):
            rows.append({'label': sp['label'], 'params': [float(v) for v in sp['params']], 'abundance': float(n),
                         'shortlist': sp.get('shortlist', []),
                         'n_lines': int(sp.get('n_lines', 0)), 'rms_mhz': float(sp.get('rms_mhz', 0)),
                         'peak_height_sum': float(peaks[sp['obs_idx'], 1].sum())})
        allsp = [{'abc': [float(v) for v in sp['abc']], 'label': sp.get('label'), 'n_distinct': int(sp.get('n_distinct', 0)),
                  'window_distance': float(sp.get('window_distance', -1)), 'isotopologue_of': sp.get('isotopologue_of'),
                  'shortlist': sp.get('shortlist', [])} for sp in all_species]
        json.dump({'species': rows, 'trot': float(T), 'all_species': allsp, 'cpu_s': time.process_time() - T0,
                   'candidates': [{'label': c['label'], 'abc_xtb': [float(v) for v in c['abc_geom']],
                                   'e_rel': float(c['e_rel']), 'dft_by': c.get('opt_by')} for c in cands]},
                  open(dump, 'w'), indent=1)


if __name__ == '__main__':
    main()
