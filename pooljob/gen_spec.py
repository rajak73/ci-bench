"""Generate one molecule folder: sheet (candidate library), peak list, truth.

python3 gen_spec.py --name NAME --seed S --present LABEL:POP,LABEL:POP --outdir DIR [--trot 1.2] [--example]
Ground-state constants: B3LYP-D3(BJ)/def2-SVP equilibrium constants times (1 - eps), eps in [0.001, 0.006] per constant.
"""
import argparse, json, os, string
import numpy as np
from lines import rot_lines
from dft import inertia_frame, MASS

BAND = (2000.0, 18000.0)
FWHM = 0.060          # MHz
STEP = 0.005          # MHz grid
C13 = 13.00335483507
P13 = 0.0107


def code(rng):
    al = string.ascii_uppercase + string.digits
    return ''.join(rng.choice(list(al), 2)) + '-' + ''.join(rng.choice(list(al), 4))


def iso_constants(sym, xyz, masses):
    m = np.array(masses)
    com = (m[:, None] * xyz).sum(0) / m.sum()
    r = xyz - com
    I = (m[:, None, None] * ((r * r).sum(1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])).sum(0)
    w, v = np.linalg.eigh(I)
    if np.linalg.det(v) < 0:
        v[:, 2] = -v[:, 2]
    return 505379.0091 / w, v


def random_cd(rng, abc):
    s = (abc[1] / 3000.0) ** 2
    return (rng.uniform(0.2e-3, 1.5e-3) * s, rng.uniform(-10e-3, 10e-3) * s, rng.uniform(10e-3, 60e-3) * s,
            rng.uniform(0.03e-3, 0.4e-3) * s, rng.uniform(-3e-3, 10e-3) * s)


def synth(lines_all, rng, top_snr):
    """Gaussian lines on a grid, unit RMS noise, peak picking above 4.5 sigma (parabolic interpolation)."""
    f = np.arange(BAND[0], BAND[1] + STEP, STEP)
    y = np.zeros_like(f)
    sig = FWHM / 2.3548
    for nu, amp in lines_all:
        i0 = int(round((nu - BAND[0]) / STEP))
        w = int(5 * sig / STEP) + 1
        lo, hi = max(i0 - w, 0), min(i0 + w + 1, len(f))
        y[lo:hi] += amp * np.exp(-0.5 * ((f[lo:hi] - nu) / sig) ** 2)
    y += rng.normal(0, 1.0, len(y))
    pk = np.nonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > 4.5))[0] + 1
    out = []
    for i in pk:
        a, b, c = y[i - 1], y[i], y[i + 1]
        den = a - 2 * b + c
        d = 0.5 * (a - c) / den if den != 0 else 0.0
        out.append((f[i] + d * STEP, b - 0.25 * (a - c) * d))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--present', required=True); ap.add_argument('--outdir', required=True)
    ap.add_argument('--trot', type=float, default=None); ap.add_argument('--libdir', default='lib')
    ap.add_argument('--ncand', type=int, default=None)
    ap.add_argument('--example', action='store_true')
    ap.add_argument('--noise-seed', type=int, default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    lib = json.load(open(f'{a.libdir}/{a.name}/lib.json'))
    cands = lib['lib'][:a.ncand] if a.ncand else lib['lib']
    present = {p.split(':')[0]: float(p.split(':')[1]) for p in a.present.split(',')}
    tot = sum(present.values())
    present = {k: v / tot for k, v in present.items()}
    T = a.trot if a.trot else rng.uniform(0.8, 2.5)
    sym = cands[0]['symbols']
    has_n = 'N' in sym
    # relabel candidates in random order
    perm = rng.permutation(len(cands))
    newlab = {cands[j]['label']: f'c{i + 1:02d}' for i, j in enumerate(perm)}
    truth_conf, lines_all, unblend, ka2 = {}, [], {}, {}
    species = []
    for lab, pop in present.items():
        d = json.load(open(f'{a.libdir}/{a.name}/dft_{lab}.json'))
        be = np.array(d['abc_dft'])
        eps = rng.uniform(0.0015, 0.0055, 3)
        b0 = be * (1 - eps)
        cd = random_cd(rng, b0)
        chi = None
        if has_n:
            cd_ = np.array(d['chi_abc_mhz'])
            f1, f2, f3 = (1 + rng.choice([-1, 1]) * rng.uniform(0.04, 0.10) for _ in range(3))
            aa = cd_[0, 0] * f1
            m_ = (cd_[1, 1] - cd_[2, 2]) * f2
            chi = np.diag([aa, 0.5 * (-aa + m_), 0.5 * (-aa - m_)])
            off = cd_ - np.diag(np.diag(cd_))
            chi = chi + off * f3
        species.append(dict(kind='conformer', label=lab, b0=b0, cd=cd, mu=d['mu_abc_debye'], chi=chi, pop=pop, eps=eps))
        t = {'A': float(b0[0]), 'B': float(b0[1]), 'C': float(b0[2]), 'abundance': pop}
        if has_n:
            t['chi_aa'] = float(chi[0, 0]); t['chi_bb_minus_cc'] = float(chi[1, 1] - chi[2, 2])
        truth_conf[newlab[lab]] = t
    # 13C isotopologues of the most abundant conformer
    main = max(species, key=lambda s: s['pop'])
    d = json.load(open(f'{a.libdir}/{a.name}/dft_{main["label"]}.json'))
    xyz = np.array(d['xyz_dft'])
    be_par, ax_par = iso_constants(sym, xyz, [MASS[s] for s in sym])
    for k, s in enumerate(sym):
        if s != 'C':
            continue
        masses = [MASS[x] for x in sym]; masses[k] = C13
        be_iso, ax_iso = iso_constants(sym, xyz, masses)
        rot = ax_iso.T @ ax_par            # parent-frame tensors into the isotopologue frame
        mu_iso = rot @ np.array(main['mu'])
        chi_iso = rot @ main['chi'] @ rot.T if has_n else None
        species.append(dict(kind='13C', label=f'{main["label"]}-13C{k}', b0=be_iso * (1 - main['eps']), cd=main['cd'],
                            mu=mu_iso.tolist(), chi=chi_iso, pop=main['pop'] * P13))
    # an unrelated species and stray lines
    imp_b = rng.uniform(1500, 4000)
    imp = dict(kind='impurity', label='impurity', b0=np.array([rng.uniform(5000, 12000), imp_b, imp_b * rng.uniform(0.8, 0.97)]),
               cd=(0,) * 5, mu=rng.uniform(0.3, 2.0, 3).tolist(), chi=None, pop=rng.uniform(0.1, 0.4))
    species.append(imp)
    raw = []
    for sp in species:
        L = rot_lines(tuple(sp['b0']), sp['cd'], sp['mu'], T, Jmax=14, fmin=BAND[0], fmax=BAND[1], chi=sp['chi'])
        sp['lines'] = L
        for row in L:
            raw.append((row[0], sp['pop'] * row[1], sp['label']))
    raw = np.array([(r[0], r[1]) for r in raw]) if raw else np.zeros((0, 2))
    scale = rng.uniform(1500, 4000) / max(sp['pop'] * sp['lines'][:, 1].max() for sp in species if sp['kind'] == 'conformer')
    code_rng = np.random.default_rng(rng.integers(1 << 62))
    if a.noise_seed is not None:                       # same molecule and parameters, a fresh noise realisation
        rng = np.random.default_rng(a.noise_seed)
    amps = [(nu, amp * scale * rng.uniform(0.85, 1.15)) for nu, amp in raw]
    for _ in range(int(rng.integers(20, 60))):
        amps.append((rng.uniform(*BAND), rng.uniform(4, 60)))
    peaks = synth(amps, rng, None)
    # presence floor: every present conformer has >= 15 unblended lines above 5 sigma
    allnu = np.array([n for n, _ in amps])
    for sp in species:
        if sp['kind'] != 'conformer':
            continue
        strong = [r[0] for r in sp['lines'] if sp['pop'] * r[1] * scale > 5.0]
        ub = [nu for nu in strong if np.sum(np.abs(allnu - nu) < 2 * FWHM) == 1]
        unblend[newlab[sp['label']]] = len(ub)
        # rotational transitions touching a Ka >= 2 level with a component above 5 sigma (these separate A from Delta_K)
        ka2[newlab[sp['label']]] = len({tuple(int(x) for x in r[2:8]) for r in sp['lines']
                                        if sp['pop'] * r[1] * scale > 5.0 and max(r[3], r[6]) >= 2})
    os.makedirs(a.outdir, exist_ok=True)
    cd_ = code(code_rng)
    formula = {}
    for s in sym:
        formula[s] = formula.get(s, 0) + 1
    ftxt = ''.join(f'{e}{formula[e] if formula[e] > 1 else ""}' for e in ('C', 'H', 'N', 'O') if e in formula)
    sheet = {'code': cd_, 'formula': ftxt, 'nitrogen': int(has_n), 'band_mhz': list(BAND),
             'candidates': [{'label': newlab[cands[j]['label']], 'symbols': sym, 'xyz_angstrom': cands[j]['xyz'],
                             'e_rel_kj_xtb': round(cands[j]['de_kj'], 2)} for j in perm]}
    sheet['candidates'].sort(key=lambda c: c['label'])
    json.dump(sheet, open(os.path.join(a.outdir, 'molecule.json'), 'w'), indent=1)
    with open(os.path.join(a.outdir, 'peaks.csv'), 'w') as f:
        f.write('frequency_mhz,intensity_snr\n')
        for nu, h in peaks:
            f.write(f'{nu:.4f},{h:.2f}\n')
    truth = {'code': cd_, 'name': a.name, 'seed': a.seed, 'trot': T, 'nitrogen': int(has_n), 'conformers': truth_conf,
             'library_label_map': newlab, 'unblended_5sigma': unblend, 'ka2_lines': ka2, 'n_peaks': len(peaks),
             'eps': {newlab[s['label']]: s['eps'].tolist() for s in species if s['kind'] == 'conformer'},
             'cd': {newlab[s['label']]: list(s['cd']) for s in species if s['kind'] == 'conformer'}}
    json.dump(truth, open(os.path.join(a.outdir, 'truth.json'), 'w'), indent=1)
    print(cd_, a.name, 'T %.2f' % T, 'peaks', len(peaks), 'unblended', unblend)


if __name__ == '__main__':
    main()
