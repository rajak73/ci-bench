"""Grade one output against a truth file with the verifier's bands; print errors in band units."""
import json, sys
truth, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
ROT, CHI, AB = 0.05, 0.15, 0.25
t, g = truth['conformers'], out.get('conformers', {})
ok = set(t) == set(g)
worst = {}
for lab in sorted(set(t) & set(g)):
    for q in ('A', 'B', 'C'):
        worst[f'{lab}:{q}'] = round(abs(g[lab][q] - t[lab][q]) / ROT, 2)
    if truth['nitrogen']:
        for q in ('chi_aa', 'chi_bb_minus_cc'):
            worst[f'{lab}:{q}'] = round(abs(g[lab].get(q, 1e9) - t[lab][q]) / CHI, 2)
    worst[f'{lab}:ab'] = round(abs(g[lab]['abundance'] - t[lab]['abundance']) / (AB * t[lab]['abundance']), 2)
passed = ok and all(v <= 1 for v in worst.values())
print('PASS' if passed else 'FAIL', 'labels', sorted(g), 'truth', sorted(t), 'max band %.2f' % (max(worst.values()) if worst else -1), worst)
