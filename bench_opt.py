"""Timing of one B3LYP-D3(BJ)/def2-SVP (DF) geometry optimisation on one core, with a few cheaper settings."""
import json, sys, time
import numpy as np
from pyscf import gto, dft
from pyscf.geomopt.geometric_solver import optimize

C_ROT = 505379.0091
MASS = {'H': 1.00782503207, 'C': 12.0, 'N': 14.0030740048, 'O': 15.99491461956}


def abc(sym, xyz):
    m = np.array([MASS[s] for s in sym]); r = xyz - (m[:, None] * xyz).sum(0) / m.sum()
    I = (m[:, None, None] * ((r * r).sum(1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])).sum(0)
    return C_ROT / np.linalg.eigvalsh(I)


t = time.process_time(); a = np.random.rand(600, 600)
for _ in range(20):
    a @ a
print('matmul cpu %.2f s' % (time.process_time() - t), flush=True)
g = json.load(open(sys.argv[1])); sym = g['symbols']
variant = sys.argv[2]
mol = gto.M(atom=[(s, tuple(p)) for s, p in zip(sym, g['xyz'])], basis='def2-svp', verbose=0)
mf = dft.RKS(mol); mf.xc = 'b3lyp'; mf.disp = 'd3bj'
mf = mf.density_fit(auxbasis='def2-universal-jkfit')
kw = {}
if variant in ('grid1', 'grid1_loose'):
    mf.grids.level = 1
if variant in ('loose', 'grid1_loose'):
    kw = dict(convergence_set='GAU_LOOSE')
t0 = time.process_time(); w0 = time.time()
e0 = mf.kernel()
print('first scf cpu %.1f' % (time.process_time() - t0), flush=True)
t1 = time.process_time(); mf.nuc_grad_method().kernel(); print('grad cpu %.1f' % (time.process_time() - t1), flush=True)
t0 = time.process_time(); w0 = time.time()
mo = optimize(mf, maxsteps=100, **kw)
cpu = time.process_time() - t0
print('RESULT %s opt cpu %.1f wall %.1f abc %s' % (variant, cpu, time.time() - w0,
      np.array2string(abc(sym, mo.atom_coords() * 0.529177210903), precision=3)), flush=True)
