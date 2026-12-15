"""One optimisation with given settings; constants, dipoles vs the default-settings library values."""
import json, sys, time
import numpy as np
from pyscf import gto, dft
from pyscf.geomopt.geometric_solver import optimize

C_ROT = 505379.0091
MASS = {'H': 1.00782503207, 'C': 12.0, 'N': 14.0030740048, 'O': 15.99491461956}


def frame(sym, xyz):
    m = np.array([MASS[s] for s in sym]); r = xyz - (m[:, None] * xyz).sum(0) / m.sum()
    I = (m[:, None, None] * ((r * r).sum(1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])).sum(0)
    w, v = np.linalg.eigh(I)
    return C_ROT / w, v


key, variant = sys.argv[1], sys.argv[2]
g = json.load(open('geoms.json'))[key]; sym = g['symbols']
mol = gto.M(atom=[(s, tuple(p)) for s, p in zip(sym, g['xyz'])], basis='def2-svp', verbose=0)
mf = dft.RKS(mol); mf.xc = 'b3lyp'; mf.disp = 'd3bj'
mf = mf.density_fit(auxbasis='def2-universal-jkfit')
if 'grid2' in variant:
    mf.grids.level = 2
if 'tol7' in variant:
    mf.conv_tol = 1e-7
t0 = time.process_time()
mo = optimize(mf, maxsteps=100)
t_opt = time.process_time() - t0
abc, ax = frame(sym, mo.atom_coords() * 0.529177210903)
t1 = time.process_time()
m2 = dft.RKS(mo); m2.xc = 'b3lyp'; m2.disp = 'd3bj'; m2 = m2.density_fit(auxbasis='def2-universal-jkfit')
m2.kernel()
mu = ax.T @ m2.dip_moment(unit='Debye', verbose=0)
t_sp = time.process_time() - t1
ref = np.array(g['abc_ref'])
print('RESULT %-26s %-12s opt %6.1f s  final-sp %5.1f s  rel %s  mu %s vs %s' % (key, variant, t_opt, t_sp,
      np.array2string((abc - ref) / ref * 1e4, precision=2), np.array2string(np.abs(mu), precision=2),
      np.array2string(np.abs(np.array(g['mu_ref'])), precision=2)), flush=True)
