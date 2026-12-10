#!/usr/bin/env bash

# Options: videomme, egoschema, longvideobench, mlvu, mvbench
DATASET="videomme"
# Valid range: (0, 1]. Values used in the paper: 0.20, 0.15, 0.10, 0.05, 0.02
RETENTION_RATIO="0.10"

if (( $# == 0 )); then
    set -- "$DATASET" "$RETENTION_RATIO"
fi
exec python "$(dirname "${BASH_SOURCE[0]}")/../tools/evaluate.py" llava_onevision "$@"
