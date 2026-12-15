#!/bin/sh
# inside python:3.12-slim (verifier-like): pinned packages, one core, no DFT cache
set -e
apt-get update -qq && apt-get install -y -qq --no-install-recommends libgomp1 libgfortran5 >/dev/null
pip install -q --no-cache-dir numpy==2.5.5 scipy==1.18.1 h5py==3.16.0 pyscf==2.15.1 pyscf-dispersion==1.7.0 \
    geometric==1.1.1 networkx==3.7 six==1.17.0 cffi==2.1.1 pycparser==3.12 tblite==0.8.0
cd /w/refjob
mkdir -p out
python -c "
import time, subprocess, resource, sys
t = time.time()
r = subprocess.run(['python', 'assign.py', 'cases/$1', 'out/$1.out.json'], stderr=open('out/$1.err', 'w'))
u = resource.getrusage(resource.RUSAGE_CHILDREN)
print('MODEL', open('/proc/cpuinfo').read().split('model name')[1].split(chr(10))[0]); print('REFTIME $1 cpu %.0f s wall %.0f s rc %d' % (u.ru_utime + u.ru_stime, time.time() - t, r.returncode))
" | tee out/$1.time
python grade.py cases/$1/truth.json out/$1.out.json | tee out/$1.grade
