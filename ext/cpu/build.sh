#!/bin/sh
set -e
gcc -O3 -march=native -ffp-contract=off -Wall -fPIC -shared kern_row.c -o libvec.so -lmvec -lm
gcc -O2 -funroll-loops -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off -Wall -DSCALAR -fPIC -shared kern_row.c -o libsc.so -lm
