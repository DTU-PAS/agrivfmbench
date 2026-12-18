#!/usr/bin/env bash
# On the Jetson: builds a TensorRT engine for every <JETSON_ROOT>/trt/*_e2e.onnx, then times each engine in two sessions
# (results/e2e_a and results/e2e_b). JETSON_ENV is a script that activates the Python environment (torch with CUDA).
# ONLY=<text> keeps the engines whose name contains <text>.
source "${JETSON_ENV:-$HOME/jetson/env.sh}"
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
R=${JETSON_ROOT:-$HOME/jetson/e2e}
TX=/usr/src/tensorrt/bin/trtexec
cd $R
export JETSON_ROOT=$R
echo "=== $(date +%T) engines"
EJ=trt/engines${ONLY:+_$ONLY}.json
echo "{" > $EJ.tmp
first=1
for onnx in trt/*${ONLY:-}*_e2e.onnx; do
  base=$(basename $onnx .onnx)
  label=${base%%_*}; rest=${base#*_}; size=$(echo $rest | sed -E 's/.*_([0-9]+)_e2e$/\1/'); task=${rest%_${size}_e2e}
  if [ -f trt_fixed/$base.spec ]; then
    v=fixfp32; SPEC=$(cat trt_fixed/$base.spec)
    flags=(--onnx=trt_fixed/$base.onnx --fp16 --noTF32 --precisionConstraints=obey --layerPrecisions="$SPEC" --layerOutputTypes="$SPEC")
  else
    v=fp16; flags=(--onnx=$onnx --fp16)
  fi
  plan=trt/$base.$v.plan
  if [ ! -f $plan ]; then
    $TX "${flags[@]}" --saveEngine=$plan --memPoolSize=workspace:4096 --warmUp=500 --duration=5 --iterations=50 \
        --noDataTransfers --useSpinWait > trt/$base.$v.trtexec.log 2>&1 || { echo "FAILED build $base"; rm -f $plan; continue; }
  fi
  echo "$base $v $(grep -E 'GPU Compute Time: min' trt/$base.$v.trtexec.log | sed 's/.*\[I\] //' | cut -c1-90 | head -n 1)"
  [ $first = 1 ] || echo "," >> $EJ.tmp; first=0
  printf '"%s|%s": {"plan": "%s", "inputs": "inputs/%s_%s.pt"}' $task $label $plan $task $size >> $EJ.tmp
done
echo "}" >> $EJ.tmp; mv $EJ.tmp $EJ
for s in a b; do
  echo "=== $(date +%T) session $s"
  for lab in $(python -c "import json; print(' '.join(sorted({k.split('|')[1] for k in json.load(open('$EJ'))})))"); do
    python "$HERE/jetson_trt_time.py" --engines $EJ --tag e2e_$s --models $lab 2>&1 | grep -v -i warn | tail -2 | cut -c1-200
  done
done
echo "=== $(date +%T) E2EDONE"
