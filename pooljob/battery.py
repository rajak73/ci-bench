"""Refit battery: run the reference with one treatment changed (authoring; DFT from the molecule's dft_cache.json).

python3 battery.py VARIANT MOLECULE_DIR OUT_JSON
Shortcuts (the treatment of the shipped program or a quick textbook one):
  no_hyperfine   lines fitted as single lines at the peak maxima (no 14N model); chi reported from B3LYP-D3(BJ)
  no_cd          rigid rotor: no quartic centrifugal distortion constants
  no_partition   abundances without the partition functions Q_i(T)
  xtb_dipoles    abundances with the GFN2-xTB dipole components of the candidate geometry
Sound variants (for the spread that sets the bands):
  linear_loss    plain least squares instead of the soft-L1 loss in the final fit
  reference      the reference itself
"""
import os, sys
import numpy as np

sys.path.insert(0, os.environ.get('SOLDIR', '/w/sol'))
import assign as S

variant, mdir, out_json = sys.argv[1:4]

if variant == 'no_cd':
    S.MAX_CD = 0
elif variant == 'linear_loss':
    S.FIT_LOSS = 'linear'
elif variant == 'no_hyperfine':
    orig_ff = S.final_fit

    def final_fit(species, peaks, nitrogen, chi0=None, T=1.5, quick=False):
        r = orig_ff(species, peaks, False, chi0=None, T=T, quick=quick)
        if r is not None and nitrogen:
            r['params'][8:10] = chi0 if chi0 is not None else (0.0, 0.0)
        return r
    S.final_fit = final_fit
elif variant == 'no_partition':
    orig_ph = S.LineModel.profile_heights

    def profile_heights(self, params, rows, T, mu, fwhm=0.060):
        kT = S.MHZ_PER_K * T
        Q = sum(g * np.exp(-e / kT).sum() for g, e in self.levels)
        return orig_ph(self, params, rows, T, mu, fwhm) * Q
    S.LineModel.profile_heights = profile_heights
elif variant == 'xtb_dipoles':
    orig_fa = S.fit_abundances

    def fit_abundances(species, peaks, nitrogen):
        saved = []
        for sp in species:
            c = sp.get('cand')
            if c is not None and 'opt' in c:
                saved.append((c, c['opt']['mu']))
                c['opt'] = dict(c['opt'], mu=c['mu_xtb'])
        try:
            return orig_fa(species, peaks, nitrogen)
        finally:
            for c, mu in saved:
                c['opt'] = dict(c['opt'], mu=mu)
    S.fit_abundances = fit_abundances
elif variant != 'reference':
    raise SystemExit('unknown variant ' + variant)

sys.argv = ['assign.py', mdir, out_json]
S.main()
