#!/bin/sh
set -eu

backend="$3"
actual="$("$1" run "$2" --backend "$backend" \
  --input left=1,2,3 --input right=0.5,1.5,-1)"
expected='total f32 [3] = 1.5 3.5 2'

if [ "$actual" != "$expected" ]; then
  printf 'unexpected run output:\n%s\n' "$actual" >&2
  exit 1
fi