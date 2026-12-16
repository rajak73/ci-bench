"""Line lists of one rotor (with or without 14N hyperfine) and their intensities.

intensity = nu * S * exp(-E_low / kT) / Q(T), S = |<upper||mu||lower>|^2 (Debye^2, includes mu_g^2)
Energies are measured from the lowest level.
"""
import numpy as np
from rot import Rotor, w6j, ka_kc, MHZ_PER_K

I_N = 1


def rot_lines(abc, cd, mu, T, Jmax=12, fmin=2000.0, fmax=8000.0, chi=None, smin=1e-6):
    r = Rotor(abc, cd, Jmax, chi=chi, mu=mu)
    kT = MHZ_PER_K * T
    if chi is None:
        return _plain(r, kT, Jmax, fmin, fmax, smin)
    return _hyperfine(r, kT, Jmax, fmin, fmax, smin)


def _plain(r, kT, Jmax, fmin, fmax, smin):
    e0 = r.E[0][0]
    Q = sum((2 * J + 1) * np.exp(-(r.E[J] - e0) / kT).sum() for J in range(Jmax + 1))
    out = []
    for J in range(Jmax + 1):
        for J2 in (J, J + 1):
            if J2 > Jmax:
                continue
            D = r.red_dipole(J2, J)
            for t2 in range(2 * J2 + 1):
                for t in range(2 * J + 1):
                    if J2 == J and t2 <= t:
                        continue
                    S = abs(D[t2, t]) ** 2
                    if S < smin:
                        continue
                    e_a, e_b = r.E[J][t] - e0, r.E[J2][t2] - e0
                    lo, hi = (e_a, e_b) if e_a < e_b else (e_b, e_a)
                    nu = hi - lo
                    if fmin <= nu <= fmax:
                        qa, qb = (J, t), (J2, t2)
                        if e_a > e_b:
                            qa, qb = qb, qa
                        out.append((nu, nu * S * np.exp(-lo / kT) / Q, qb[0], *ka_kc(*qb), qa[0], *ka_kc(*qa), -1, -1))
    return np.array(sorted(out))


def _hyperfine(r, kT, Jmax, fmin, fmax, smin):
    blocks = {}
    for F in range(0, Jmax + 2):
        Jlist = [J for J in (F - 1, F, F + 1) if 0 <= J <= Jmax + 1]
        if not Jlist:
            continue
        e, v, basis = r.F_block(F, Jlist)
        dom = [basis[int(np.argmax(np.abs(v[:, k]) ** 2))] for k in range(len(e))]
        blocks[F] = (e, v, basis, dom)
    e0 = min(b[0].min() for b in blocks.values())
    Q = sum((2 * F + 1) * np.exp(-(b[0] - e0) / kT).sum() for F, b in blocks.items()
            if True)
    out = []
    Fs = sorted(blocks)
    cache = {}
    for F1 in Fs:
        for F2 in (F1, F1 + 1):
            if F2 not in blocks:
                continue
            e1, v1, b1, d1 = blocks[F1]
            e2, v2, b2, d2 = blocks[F2]
            # coupled reduced dipole in the product (J, t) bases
            D = np.zeros((len(b2), len(b1)), complex)
            idx1 = {}
            for k, (J, t) in enumerate(b1):
                idx1.setdefault(J, []).append(k)
            idx2 = {}
            for k, (J, t) in enumerate(b2):
                idx2.setdefault(J, []).append(k)
            for J2, k2s in idx2.items():
                for J1, k1s in idx1.items():
                    if abs(J2 - J1) > 1 or (J1 == 0 and J2 == 0):
                        continue
                    six = w6j(J2, F2, I_N, F1, J1, 1)
                    if six == 0.0:
                        continue
                    key = (J2, J1)
                    if key not in cache:
                        cache[key] = r.red_dipole(J2, J1)
                    fac = (-1) ** (J2 + I_N + F1 + 1) * np.sqrt((2 * F1 + 1) * (2 * F2 + 1)) * six
                    D[np.ix_(k2s, k1s)] = fac * cache[key]
            M = v2.conj().T @ D @ v1
            S = np.abs(M) ** 2
            for i2 in range(len(e2)):
                for i1 in range(len(e1)):
                    if S[i2, i1] < smin:
                        continue
                    if F1 == F2 and i2 <= i1:
                        continue
                    a, b = e1[i1] - e0, e2[i2] - e0
                    lo, hi = (a, b) if a < b else (b, a)
                    nu = hi - lo
                    if not (fmin <= nu <= fmax):
                        continue
                    (Ja, ta), (Jb, tb) = d1[i1], d2[i2]
                    Fa, Fb = F1, F2
                    if a > b:
                        (Ja, ta), (Jb, tb), Fa, Fb = (Jb, tb), (Ja, ta), F2, F1
                    if abs(Ja - Jb) > 1:
                        continue
                    out.append((nu, nu * S[i2, i1] * np.exp(-lo / kT) / Q, Jb, *ka_kc(Jb, tb), Ja, *ka_kc(Ja, ta), Fb, Fa))
    return np.array(sorted(out))
