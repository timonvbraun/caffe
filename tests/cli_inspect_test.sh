#!/bin/sh
set -eu

actual="$("$1" inspect "$2")"
expected='net cli_sum
inputs left right
layer sum_values Add left right -> total
outputs total'

if [ "$actual" != "$expected" ]; then
  printf 'unexpected inspect output:\n%s\n' "$actual" >&2
  exit 1
fi
