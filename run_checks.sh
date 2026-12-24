#!/usr/bin/env bash
# Every check CI runs, each in its own process. Test files use separate databases.
set -u
bin=.venv/bin; [ -d .venv/Scripts ] && bin=.venv/Scripts
out=$(mktemp -d); pids=()
start() { name=$1; shift; ("$@" >"$out/$name" 2>&1; echo $? >"$out/$name.code") & pids+=($!); }
start ruff "$bin/ruff" check .
start format "$bin/ruff" format --check .
start mypy "$bin/mypy"
for file in tests/test_*.py; do
  start "$(basename "$file" .py)" "$bin/python" -m pytest -q --tb=short --durations=3 "$file"
done
wait "${pids[@]}"
status=0
for code in "$out"/*.code; do
  name=$(basename "$code" .code)
  if [ "$(cat "$code")" = 0 ]; then echo "ok    $name  $(tail -1 "$out/$name")"
  else echo "FAIL  $name"; tail -40 "$out/$name"; status=1; fi
done
exit $status
