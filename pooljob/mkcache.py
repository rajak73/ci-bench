import json, os, sys
mdir, truth_path, libdir = sys.argv[1:4]
t = json.load(open(truth_path)); inv = {v: k for k, v in t['library_label_map'].items()}
cache = {}
for new, old in inv.items():
    f = os.path.join(libdir, t['name'], f'dft_{old}.json')
    if os.path.exists(f):
        d = json.load(open(f))
        cache[new] = {'be': d['abc_dft'], 'mu': d['mu_abc_debye'], 'chi': d.get('chi_abc_mhz'), 'xyz': d['xyz_dft']}
json.dump(cache, open(os.path.join(mdir, 'dft_cache.json'), 'w'))
print('cached', sorted(cache))
