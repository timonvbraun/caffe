#!/usr/bin/env sh
set -eu

cli=${1:?usage: cli_version_test.sh /path/to/caffe}
expected=${2:?usage: cli_version_test.sh /path/to/caffe expected-version}

tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/caffe-cli-version.XXXXXX")
trap 'rm -rf "$tmpdir"' 0
actual_file=$tmpdir/actual
expected_file=$tmpdir/expected

"$cli" --version >"$actual_file"
printf 'caffe %s\n' "$expected" >"$expected_file"

if ! cmp -s "$expected_file" "$actual_file"; then
  printf 'expected byte-exact "caffe %s\\n" output\n' "$expected" >&2
  exit 1
fi
