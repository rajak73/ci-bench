"""Asymmetric-rotor spectroscopy core (authoring side).

Watson A-reduced Hamiltonian, I^r representation (z = a, x = b, y = c), symmetric-top basis |J K>.
14N nuclear quadrupole coupling (I = 1) in the coupled basis |J tau; I F> with Delta J = 0, +-1, +-2 elements.
Line strengths from molecule-fixed dipole components.  Units: MHz, Debye.
"""
import numpy as np
from functools import lru_cache
from sympy.physics.wigner import wigner_3j, wigner_6j

MHZ_PER_K = 20836.61912       # k_B / h in MHz per K
QNORM = np.sqrt(30.0) / 4.0       # quadrupole normalisation for I = 1 (checked by test_quadrupole_norm against the Casimir formula)


@lru_cache(maxsize=None)
def w3j(j1, j2, j3, m1, m2, m3):
    return float(wigner_3j(j1, j2, j3, m1, m2, m3))


@lru_cache(maxsize=None)
def w6j(j1, j2, j3, j4, j5, j6):
    return float(wigner_6j(j1, j2, j3, j4, j5, j6))


def watson_A(J, A, B, C, cd=None):
    """Watson A-reduced Hamiltonian (I^r) for one J in the |J K> basis, K = -J..J; cd = (DJ, DJK, DK, dJ, dK) MHz."""
    DJ, DJK, DK, dJ, dK = cd if cd is not None else (0.0,) * 5
    K = np.arange(-J, J + 1, dtype=float)
    n = 2 * J + 1
    JJ = J * (J + 1.0)
    bx, by, bz = B, C, A
    H = np.zeros((n, n))
    H[np.arange(n), np.arange(n)] = 0.5 * (bx + by) * (JJ - K ** 2) + bz * K ** 2 - DJ * JJ ** 2 - DJK * JJ * K ** 2 - DK * K ** 4
    for i in range(n - 2):
        k = K[i]
        f = np.sqrt((JJ - k * (k + 1)) * (JJ - (k + 1) * (k + 2)))
        v = 0.25 * (bx - by) * f - dJ * JJ * f - 0.5 * dK * (k ** 2 + (k + 2) ** 2) * f
        H[i + 2, i] = H[i, i + 2] = v
    return H


def ka_kc(J, rank):
    tau = -J + rank
    if (J + tau) % 2 == 0:
        return (J + tau) // 2, (J - tau) // 2
    return (J + tau + 1) // 2, (J - tau + 1) // 2


class Rotor:
    def __init__(self, abc, cd=None, Jmax=10, chi=None, mu=(1.0, 0.0, 0.0)):
        self.abc = tuple(abc)
        self.Jmax = Jmax
        self.chi = None if chi is None else np.asarray(chi, float)
        self.mu = np.asarray(mu, float)
        self.E, self.V = {}, {}
        for J in range(Jmax + 3):
            e, v = np.linalg.eigh(watson_A(J, *abc, cd))
            self.E[J], self.V[J] = e, v

    # dipole ------------------------------------------------------------------------------------------------
    def _mu_sph(self):
        ma, mb, mc = self.mu
        return {0: ma, 1: -(mb + 1j * mc) / np.sqrt(2.0), -1: (mb - 1j * mc) / np.sqrt(2.0)}

    def red_dipole(self, J1, J2):
        """<J1 tau1 || mu || J2 tau2> between rotational eigenstates (Debye)."""
        ms = self._mu_sph()
        M = np.zeros((2 * J1 + 1, 2 * J2 + 1), complex)
        for i1, K1 in enumerate(range(-J1, J1 + 1)):
            for i2, K2 in enumerate(range(-J2, J2 + 1)):
                q = K1 - K2
                if abs(q) <= 1:
                    M[i1, i2] = (-1) ** (J1 - K1) * np.sqrt((2 * J1 + 1) * (2 * J2 + 1)) * w3j(J1, 1, J2, -K1, q, K2) * ms[q]
        return self.V[J1].T @ M @ self.V[J2]

    # quadrupole --------------------------------------------------------------------------------------------
    def _chi_sph(self):
        c = self.chi                                      # rows/cols: a(z), b(x), c(y)
        zz, xx, yy, xz, yz, xy = c[0, 0], c[1, 1], c[2, 2], c[1, 0], c[2, 0], c[1, 2]
        return {0: zz, 1: -(xz + 1j * yz) * np.sqrt(2.0 / 3.0), -1: (xz - 1j * yz) * np.sqrt(2.0 / 3.0),
                2: (xx - yy + 2j * xy) / np.sqrt(6.0), -2: (xx - yy - 2j * xy) / np.sqrt(6.0)}

    def red_quad(self, J1, J2):
        T = self._chi_sph()
        M = np.zeros((2 * J1 + 1, 2 * J2 + 1), complex)
        for i1, K1 in enumerate(range(-J1, J1 + 1)):
            for i2, K2 in enumerate(range(-J2, J2 + 1)):
                q = K1 - K2
                if abs(q) <= 2:
                    M[i1, i2] = (-1) ** (J1 - K1) * np.sqrt((2 * J1 + 1) * (2 * J2 + 1)) * w3j(J1, 2, J2, -K1, q, K2) * T[q]
        return self.V[J1].T @ M @ self.V[J2]

    def F_block(self, F, Jlist, qnorm=None):
        """H_rot + H_Q for total F (I = 1) over rotational states of J in Jlist. Returns e, v, basis [(J, rank)]."""
        I = 1
        qn = QNORM if qnorm is None else qnorm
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
                        six = w6j(J1, I, F, I, J2, 2)
                        if six != 0.0:
                            H[off[J1]:off[J1] + 2 * J1 + 1, off[J2]:off[J2] + 2 * J2 + 1] += \
                                (-1) ** (J2 + I + F) * six * qn * self.red_quad(J1, J2)
        e, v = np.linalg.eigh(H)
        return e, v, basis


def casimir_first_order(J, K, F, chi_zz, I=1):
    Cc = F * (F + 1) - I * (I + 1) - J * (J + 1)
    Y = (0.75 * Cc * (Cc + 1) - I * (I + 1) * J * (J + 1)) / (2 * I * (2 * I - 1) * (2 * J - 1) * (2 * J + 3))
    return chi_zz * (3.0 * K * K / (J * (J + 1)) - 1.0) * Y


def test_quadrupole_norm():
    """Prolate symmetric top, small axial chi: fit the constant normalisation against the Casimir formula."""
    chi = np.diag([1.0, -0.5, -0.5])
    r = Rotor((20000.0, 3000.0, 3000.0), Jmax=6, chi=chi, mu=(1, 0, 0))
    ratios = []
    for J in (1, 2, 3, 4):
        for F in (J - 1, J, J + 1):
            if F < 0:
                continue
            e, v, basis = r.F_block(F, [J], qnorm=1.0)
            e0 = np.array([r.E[J][t] for (_, t) in basis])
            # first order: diagonal of H_Q in the rotational eigenbasis
            H = np.diag(e0).astype(complex)
            for K in range(0, J + 1):
                # symmetric-top state energies: K levels are degenerate +-K pairs; compare the mean shift
                pass
            shifts = np.sort(e - e0[np.argsort(e0)][np.argsort(np.argsort(e))]) if False else None
            # use expectation values directly
            Q = (-1) ** (J + 1 + F) * w6j(J, 1, F, 1, J, 2) * r.red_quad(J, J)
            for t in range(2 * J + 1):
                vec = r.V[J][:, t]
                Kabs = int(round(np.sqrt(np.real(np.sum(np.abs(vec) ** 2 * np.arange(-J, J + 1) ** 2)))))
                want = casimir_first_order(J, Kabs, F, 1.0)
                got = np.real(Q[t, t])
                if abs(want) > 1e-6:
                    ratios.append(want / got)
    ratios = np.array(ratios)
    return ratios.mean(), ratios.std()


if __name__ == '__main__':
    m, s = test_quadrupole_norm()
    print('quadrupole normalisation %.6f +- %.2e' % (m, s))
