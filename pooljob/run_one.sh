#!/bin/sh
# one pool scenario inside python:3.12-slim: generate, cache, reference (cache only), shortcuts, refit battery, noise rerun
# args: ID NAME PRESENT NCAND SEED
set -e
id=$1; name=$2; present=$3; ncand=$4; seed=$5
apt-get update -qq && apt-get install -y -qq --no-install-recommends libgomp1 libgfortran5 >/dev/null
pip install -q --no-cache-dir numpy==2.5.5 scipy==1.18.1 h5py==3.16.0 pyscf==2.15.1 pyscf-dispersion==1.7.0 \
    geometric==1.1.1 networkx==3.7 six==1.17.0 cffi==2.1.1 pycparser==3.12 tblite==0.8.0 sympy
cd /w/pooljob
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ASSIGN_BUDGET_S=0 SOLDIR=/w/pooljob
o=out/$id; mkdir -p $o pool
ref() {  # dir out dump
  python -c "
import subprocess, resource, time
t = time.time(); subprocess.run(['python', 'assign.py', '$1', '$2'], env=dict(__import__('os').environ, ASSIGN_DUMP='$3'), stderr=open('$2.err', 'w'))
u = resource.getrusage(resource.RUSAGE_CHILDREN); print('cpu %.0f s wall %.0f s' % (u.ru_utime + u.ru_stime, time.time() - t))"
}
python gen_spec.py --name $name --seed $seed --present $present --outdir pool/$id --ncand $ncand > $o/gen.log 2>&1
python mkcache.py pool/$id pool/$id/truth.json lib >> $o/gen.log 2>&1
cp pool/$id/truth.json $o/truth.json
ref pool/$id $o/out.json $o/dump.json > $o/ref.time
echo "$id $name $present $(cat $o/ref.time) $(python grade.py pool/$id/truth.json $o/out.json 2>&1 | cut -c1-200)" > $o/result.txt
python battery_post.py pool/$id/truth.json $o/out.json $o/dump.json lib > $o/bat.json 2> $o/bat.err || true
for v in no_cd linear_loss no_hyperfine no_partition xtb_dipoles; do echo $v; done | xargs -P 2 -I V sh -c \
  "python battery.py V pool/$id $o/v_V.json > $o/v_V.log 2>&1; echo \"$id V \$(python grade.py pool/$id/truth.json $o/v_V.json 2>&1 | cut -c1-200)\" >> $o/battery.txt"
python gen_spec.py --name $name --seed $seed --present $present --outdir pool/${id}n1 --ncand $ncand --noise-seed $((seed + 1)) > $o/gen_n1.log 2>&1
python mkcache.py pool/${id}n1 pool/${id}n1/truth.json lib >> $o/gen_n1.log 2>&1
ref pool/${id}n1 $o/out_n1.json $o/dump_n1.json > $o/ref_n1.time
echo "${id}n1 $(cat $o/ref_n1.time) $(python grade.py pool/${id}n1/truth.json $o/out_n1.json 2>&1 | cut -c1-200)" >> $o/result.txt
cat $o/result.txt $o/battery.txt
