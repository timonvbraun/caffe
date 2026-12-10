#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  printf 'usage: %s <cuda-probe>\n' "$0" >&2
  exit 2
fi

probe=$1
if [[ ! -x "$probe" ]]; then
  printf 'CUDA probe is not executable: %s\n' "$probe" >&2
  exit 1
fi

output=$("$probe")
printf '%s\n' "$output"

require_line() {
  local expected=$1
  if ! grep -Fxq "$expected" <<<"$output"; then
    printf 'missing probe result: %s\n' "$expected" >&2
    exit 1
  fi
}

require_line 'cpu_check=PASS'
require_line 'cuda_allocation=PASS'
require_line 'cuda_kernel=PASS'
require_line 'cublas_fp32=PASS'
require_line 'cublas_bf16=PASS'
require_line 'probe_status=PASS'

grep -Eq '^device=[^[:space:]].*$' <<<"$output"
grep -Eq '^compute_capability=[0-9]+\.[0-9]+$' <<<"$output"
grep -Eq '^cuda_runtime=[0-9]+\.[0-9]+$' <<<"$output"
grep -Eq '^cublas_version=[0-9]+$' <<<"$output"
