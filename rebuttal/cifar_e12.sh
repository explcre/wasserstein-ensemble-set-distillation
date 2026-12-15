#!/bin/bash
# E12/E14 image-bed pool distillation and pool re-scoring (inputs staged by cifar_stage.sh, verified again here).
# usage: cifar_e12.sh smoke            -- pool re-score (must reproduce Table 4) + 1-epoch B and C
#        cifar_e12.sh train <A|B|C> <seed>
#        cifar_e12.sh pack "<arm>:<seed> <arm>:<seed>"   (two runs, one GPU)
#        cifar_e12.sh pooleval <name> "<arm>:<seed> ..."  (pool those students; each must re-score to its log)
# Students land in $SCD_REB_OUT/cifar_e12/<arm>_s<seed>/ (worklog.txt, student_latest, train.log); the campaign's
# worklogs and pool_*.json ship in rebuttal/cifar_e12/ for comparison.
set -uo pipefail
MODE=$1; ARM=${2:-}; SEED=${3:-}
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
L=${SCD_CIFAR_E12:?set SCD_CIFAR_E12 in config.env (staged by rebuttal/cifar_stage.sh)}; R=$SCD_REPO; PY=$SCD_PYTHON
E12=$SCD_REB_OUT/cifar_e12; mkdir -p $E12
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
(cd $L && sha256sum --quiet -c manifest.sha256) || { echo "INPUTS FAIL VERIFICATION"; exit 1; }
cd $L/repos/WKD && ln -sfn $L/data data && ln -sfn $L/download_ckpts download_ckpts
export WKD_ROOT=$L/repos/WKD SCD_REPO=$L WKDPOOL_GLOB="$L/members/*/student_latest"
run () {   # run <arm> <seed> <out> [extra opts...]
  local A=$1 S=$2 O=$3; shift 3
  case $A in
    A) E=$R/runners/wkd_official_entry.py; C=configs/cifar100/wkd_f/res32x4_res8x4.yaml ;;
    B) E=$R/runners/wkd_official_entry.py; C=configs/cifar100/wkd_lf/res32x4_res8x4.yaml ;;
    C) E=$R/rebuttal/wkd_pool_entry.py;          C=configs/cifar100/wkd_lf/res32x4_res8x4.yaml ;;
  esac
  $PY $E --cfg $C EXPERIMENT.SEED $S LOG.PREFIX $O "$@"
}
if [ "$MODE" = pooleval ]; then   # pooleval <name> "<arm>:<seed> ...": members from $E12/<arm>_s<seed>
  NAME=$2; G=(); X=()
  for spec in $3; do d=$E12/${spec%%:*}_s${spec##*:}; G+=("$d/student_latest")
    X+=("$(grep -o -E 'test_acc[^a-z_]*[0-9.]+' $d/worklog.txt | tail -1 | grep -o -E '[0-9.]+$')"); done
  mkdir -p $L/pool_$NAME && for i in "${!G[@]}"; do mkdir -p $L/pool_$NAME/m$i && cp "${G[$i]}" $L/pool_$NAME/m$i/; done
  EX=$(IFS=,; echo "${X[*]}"); echo "members ${G[*]}; logged final acc $EX"
  (cd $WKD_ROOT && WKDPOOL_GLOB="$L/pool_$NAME/m*/student_latest" EXPECT_MEMBERS=$EX $PY $R/rebuttal/cifar_pool_eval.py) \
    > $E12/pool_$NAME.json; pe=$?; cat $E12/pool_$NAME.json; exit $pe
fi
if [ "$MODE" = smoke ]; then
  (cd $WKD_ROOT && $PY $R/rebuttal/cifar_pool_eval.py) > $E12/pool_eval.json; pe=$?
  cat $E12/pool_eval.json
  [ $pe = 0 ] || { echo "POOL EVAL FAILED: members/data do not reproduce Table 4"; exit 1; }
  st=0
  for A in B C; do run $A 100 $L/smoke_$A SOLVER.EPOCHS 1 > $L/smoke_$A.log 2>&1; rc=$?; st=$((st|rc)); echo "== smoke $A rc=$rc"; grep -h -E "pool\]|test_acc|Traceback|Error" $L/smoke_$A.log | tail -6; done
  [ $st = 0 ] && touch $E12/SMOKE_OK
  exit $st
fi
[ -f $E12/SMOKE_OK ] || { echo "smoke has not passed; refusing"; exit 1; }
one () {   # one <arm> <seed>: train, then copy worklog + student_latest + log back to NFS; returns the trainer rc
  local A=$1 S=$2; local O=$L/out_${A}_s$S; local D=$E12/${A}_s$S
  run $A $S $O > $O.log 2>&1; local rc=$?; mkdir -p $D
  find $O -name worklog.txt -exec cp {} $D/ \; ; find $O -name student_latest -exec cp {} $D/ \; ; cp $O.log $D/train.log
  echo "[$A s$S] rc=$rc final: $(grep -o -E 'test_acc[^a-z_]*[0-9.]+' $D/worklog.txt | tail -1)"; return $rc
}
if [ "$MODE" = pack ]; then   # pack "<arm>:<seed> <arm>:<seed>": independent processes sharing this job's one GPU
  pids=(); for spec in $ARM; do one ${spec%%:*} ${spec##*:} & pids+=($!); sleep 10; done
  st=0; for p in "${pids[@]}"; do wait $p || st=1; done; exit $st
fi
O=$L/out_${ARM}_s$SEED
run $ARM $SEED $O > $O.log 2>&1; rc=$?
D=$E12/${ARM}_s$SEED; mkdir -p $D
find $O -name worklog.txt -exec cp {} $D/ \; ; find $O -name student_latest -exec cp {} $D/ \; ; cp $O.log $D/train.log
echo "[$ARM s$SEED] rc=$rc final: $(grep -o -E 'test_acc[^a-z_]*[0-9.]+' $D/worklog.txt | tail -1)"
exit $rc
