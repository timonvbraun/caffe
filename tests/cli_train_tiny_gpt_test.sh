#!/usr/bin/env bash
set -eu
binary=$1
set +e
output=$($binary train tiny-gpt --corpus /does/not/exist --checkpoint /tmp/unused \
  --updates 1 --backend cpu 2>&1)
status=$?
set -e
[ "$status" -eq 1 ]
printf '%s\n' "$output" | grep -q '^caffe train tiny-gpt: Could not open Tiny GPT corpus:'
