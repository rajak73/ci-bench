"""Shortcuts derived from one reference run (no refit), graded with the verifier's bands.

python3 battery_post.py TRUTH_JSON REF_OUT_JSON DUMP_JSON LIBDIR
Shortcuts:
  xtb_only        label each fitted conformer with the candidate whose GFN2-xTB constants are closest
  dft_chi         report the B3LYP-D3(BJ)/def2-SVP quadrupole coupling of the label instead of the fitted one
  raw_abundance   abundances as shares of the matched peak heights
  energy_presence report the lowest-energy xTB candidates (as many as conformers found)
"""
import json, os, sys
import numpy as np

ROT, CHI, AB = 0.05, 0.15, 0.25
truth = json.load(open(sys.argv[1])); ref = json.load(open(sys.argv[2])); dump = json.load(open(sys.argv[3]))
libdir = sys.argv[4]
inv = {v: k for k, v in truth['library_label_map'].items()}
cands = {c['label']: c for c in dump['candidates']}


def grade(out):
    t, g = truth['conformers'], out['conformers']
    if set(t) != set(g):
        return 'FAIL(set)', None
    worst = 0.0
    for lab in t:
        for q in ('A', 'B', 'C'):
            worst = max(worst, abs(g[lab][q] - t[lab][q]) / ROT)
        if truth['nitrogen']:
            for q in ('chi_aa', 'chi_bb_minus_cc'):
                worst = max(worst, abs(g[lab][q] - t[lab][q]) / CHI)
        worst = max(worst, abs(g[lab]['abundance'] - t[lab]['abundance']) / (AB * t[lab]['abundance']))
    return ('PASS' if worst <= 1 else 'FAIL'), round(worst, 2)


res = {'reference': grade(ref)}
# xtb_only
out = {'conformers': {}}
for lab, e in ref['conformers'].items():
    b0 = np.array([e['A'], e['B'], e['C']])
    best = min(cands, key=lambda c: float(np.max(np.abs(np.array(cands[c]['abc_xtb']) / b0 - 1))))
    out['conformers'][best] = e
res['xtb_only'] = grade(out)
# dft_chi
if truth['nitrogen']:
    out = {'conformers': {}}
    for lab, e in ref['conformers'].items():
        d = json.load(open(os.path.join(libdir, truth['name'], f'dft_{inv[lab]}.json')))
        ch = np.array(d['chi_abc_mhz'])
        out['conformers'][lab] = dict(e, chi_aa=float(ch[0, 0]), chi_bb_minus_cc=float(ch[1, 1] - ch[2, 2]))
    res['dft_chi'] = grade(out)
# raw_abundance
w = {s['label']: s['peak_height_sum'] for s in dump['species']}
tot = sum(w.values())
out = {'conformers': {lab: dict(e, abundance=w.get(lab, 0) / tot) for lab, e in ref['conformers'].items()}}
res['raw_abundance'] = grade(out)
# energy_presence
low = sorted(cands, key=lambda c: cands[c]['e_rel'])[:len(ref['conformers'])]
out = {'conformers': {l: e for l, (_, e) in zip(low, sorted(ref['conformers'].items(), key=lambda kv: -kv[1]['abundance']))}}
res['energy_presence'] = grade(out)
print(json.dumps({'code': truth['code'], 'name': truth['name'], **{k: v for k, v in res.items()}}))
