#!/usr/bin/env bash
# Sweep eddy-box sizes x decompositions; writes the RESULT lines as CSV.
# Usage: ./run_sweep.sh <binary> <out.csv>     (settings below can be overridden from the env)
set -u
BIN=${1:?binary, e.g. ./eddy_gather_mpi_cuda}
OUT=${2:-sweep.csv}
LAUNCH=${LAUNCH:-"mpirun -np"}          # e.g. LAUNCH="srun -n" on a cluster
GRID=${GRID:-"256 128 64"}
NITER=${NITER:-50}
EXTRA=${EXTRA:-""}                      # e.g. EXTRA="-noconsume"
# eddy box shapes; "N 1 1" is oSEM's layout, keep N <= grid nx (see README)
EBOXES=${EBOXES:-"256,1,1 256,128,1 256,128,8 256,128,32 256,128,64"}
# decompositions px,py,pz
DECOMPS=${DECOMPS:-"1,1,1 4,1,1 1,4,1 1,1,4 2,2,1 1,2,2 2,1,2"}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
echo "tag,nranks,nx,ny,nz,ex,ey,ez,neddies,bytes_per_gather,timed_iters,convect_s,gather_s,gather_min_s,gather_max_s,consume_s,verify" > "$OUT"
mkdir -p logs
for E in $EBOXES; do
  IFS=, read -r ex ey ez <<< "$E"
  for D in $DECOMPS; do
    IFS=, read -r px py pz <<< "$D"
    np=$((px * py * pz))
    tag="d${px}x${py}x${pz}_e${ex}x${ey}x${ez}"
    log="logs/${tag}.log"
    $LAUNCH $np "$BIN" -ngrid $GRID -ebox $ex $ey $ez -niter $NITER -tag $tag $EXTRA \
      OPS_FORCE_DECOMP_X=$px OPS_FORCE_DECOMP_Y=$py OPS_FORCE_DECOMP_Z=$pz > "$log" 2>&1
    rc=$?
    line=$(grep '^RESULT,' "$log" | sed 's/^RESULT,//')
    if [ -n "$line" ]; then echo "$line" >> "$OUT"; else echo "$tag,FAILED rc=$rc" >> "$OUT"; fi
    echo "$tag rc=$rc $(grep -o '[0-9]* mismatched.*' "$log")"
  done
done
