#!/bin/bash
# usage: queue.sh SCRIPT JOBFILE WORKERS ; each line: NAME ARGS...   finished jobs are skipped
cd "$(dirname "$0")"
export SCRIPT="$1"
cat "$2" | xargs -P "$3" -I{} bash -c 'set -- {}; n=$1; shift; [ -s runs/$n.json ] || python3 -W ignore $SCRIPT "$@" --out runs/$n.json > logs/$n.log 2>&1 || echo FAILED $n'
echo QUEUE DONE "$2"
