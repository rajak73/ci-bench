"""B3LYP-D3(BJ)/def2-SVP (density fitting) optimisation of one library conformer, with rotational constants, dipole
components and 14N quadrupole coupling in its principal inertial frame.

python3 dft.py LIBDIR NAME LABEL   -> LIBDIR/NAME/dft_LABEL.json
"""
import json, os, sys, time
sys.stdout.reconfigure(line_buffering=True)
import numpy as np

ANG = 0.529177210903
DEBYE = 2.541746473
MASS = {'H': 1.00782503207, 'C': 12.0, 'N': 14.0030740048, 'O': 15.99491461956}
C_ROT = 505379.0091
Q14N = 0.02044                  # barn
EFG_TO_MHZ = 234.9647           # chi (MHz) = 234.9647 * Q (barn) * q (a.u.)


def inertia_frame(sym, xyz):
    m = np.array([MASS[s] for s in sym])
    com = (m[:, None] * xyz).sum(0) / m.sum()
    r = xyz - com
    I = (m[:, None, None] * ((r * r).sum(1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])).sum(0)
    w, v = np.linalg.eigh(I)       # ascending moments: a, b, c
    if np.linalg.det(v) < 0:
        v[:, 2] = -v[:, 2]
    return C_ROT / w, v, com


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


def main():
    libdir, name, label = sys.argv[1:4]
    lib = json.load(open(os.path.join(libdir, name, 'lib.json')))
    c = next(x for x in lib['lib'] if x['label'] == label)
    sym, xyz = c['symbols'], np.array(c['xyz'])
    from pyscf import gto, dft
    from pyscf.geomopt.geometric_solver import optimize
    t0 = time.process_time()
    mol = gto.M(atom=[(s, tuple(p)) for s, p in zip(sym, xyz)], basis='def2-svp', verbose=0)
    mf = dft.RKS(mol); mf.xc = 'b3lyp'; mf.disp = 'd3bj'
    mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mol_opt = optimize(mf, maxsteps=150)              # geomeTRIC default (GAU) convergence
    mf = dft.RKS(mol_opt); mf.xc = 'b3lyp'; mf.disp = 'd3bj'
    mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    e = mf.kernel()
    dm = mf.make_rdm1()
    xyz_opt = mol_opt.atom_coords() * ANG
    abc, axes, com = inertia_frame(sym, xyz_opt)
    dip = mf.dip_moment(unit='Debye', verbose=0)                      # lab frame, Debye
    mu_abc = axes.T @ dip
    out = {'name': name, 'label': label, 'symbols': sym, 'xyz_dft': np.round(xyz_opt, 6).tolist(),
           'e_dft': float(e), 'abc_dft': abc.round(4).tolist(), 'mu_abc_debye': mu_abc.round(4).tolist(),
           'cpu_opt_s': time.process_time() - t0}
    if 'N' in sym:
        n = sym.index('N')
        q = efg_tensor(mol_opt, dm, n)
        chi = axes.T @ (EFG_TO_MHZ * Q14N * q) @ axes
        out['chi_abc_mhz'] = chi.round(5).tolist()
    json.dump(out, open(os.path.join(libdir, name, f'dft_{label}.json'), 'w'), indent=1)
    print(name, label, 'abc', abc.round(2), 'mu', mu_abc.round(2), 'cpu %.0f' % out['cpu_opt_s'])


if __name__ == '__main__':
    main()
