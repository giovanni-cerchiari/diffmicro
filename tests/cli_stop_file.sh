#!/bin/sh
# diffmicro --stop-file <path> (the stop request of programs that cannot send signals: diffmicro-gui on Windows).
# usage: cli_stop_file.sh <diffmicro> <testdata> <work folder>
# - stop file created during a FIFO CPU run (after the first correlation progress line): exit code 3, @done stopped,
#   the earlier results in the output folder unchanged, no temporary file left
# - stop file present before the start: exit code 3 before anything is written
# - stop file never created: the run completes (exit code 0) with the reference outputs
# - --stop-file without a name: exit code 1
BIN=$1; DATA=$2; W=$3
fail() { echo "FAIL: $*"; exit 1; }
rm -rf "$W"; mkdir -p "$W/out" || exit 1
unset DISPLAY WAYLAND_DISPLAY
cfg() { sed "s#^path_output.*#path_output	$W/out/#" "$DATA/cfg_$1.txt" > "$W/$1.txt"; }
cfg fifo_cpu; cfg tc_cpu
cp "$DATA"/conv_after/fifo_cpu/* "$W/out/"
before=$(cd "$W/out" && md5sum * | md5sum)

# 1. during the run
"$BIN" --progress --stop-file "$W/stop" "$W/fifo_cpu.txt" > "$W/run1.out" 2> "$W/run1.err" &
pid=$!
i=0
until grep -q '^@progress stage=correlation done=[1-9]' "$W/run1.out" 2>/dev/null; do
  i=$((i+1)); [ $i -gt 600 ] && { kill $pid; fail "no correlation progress after 60 s"; }
  sleep 0.1
done
touch "$W/stop"
wait $pid; rc=$?
[ $rc -eq 3 ] || fail "run 1: exit code $rc (expected 3)"
[ "$(tail -n 1 "$W/run1.out")" = "@done status=stopped" ] || fail "run 1: last line $(tail -n 1 "$W/run1.out")"
[ "$(cd "$W/out" && md5sum * | md5sum)" = "$before" ] || fail "run 1: output folder changed"
ls "$W/out" | grep -q '\.part$\|_partial\.tmp$' && fail "run 1: temporary files left"
[ -f "$W/stop" ] || fail "run 1: the stop file was removed"
echo "stop during the run: exit 3, folder unchanged"

# 2. present before the start
"$BIN" --progress --stop-file="$W/stop" "$W/tc_cpu.txt" > "$W/run2.out" 2> "$W/run2.err"; rc=$?
[ $rc -eq 3 ] || fail "run 2: exit code $rc (expected 3)"
grep -q '^@progress' "$W/run2.out" && fail "run 2: the run started"
[ "$(cd "$W/out" && md5sum * | md5sum)" = "$before" ] || fail "run 2: output folder changed"
echo "stop file before the start: exit 3, nothing done"

# 3. never created
rm -f "$W/stop"; rm -rf "$W/out"; mkdir -p "$W/out"
"$BIN" --progress --stop-file "$W/stop" "$W/tc_cpu.txt" > "$W/run3.out" 2> "$W/run3.err"; rc=$?
[ $rc -eq 0 ] || fail "run 3: exit code $rc"
for f in "$DATA"/conv_after/tc_cpu/*; do
  b=$(basename "$f")
  case "$b" in *_log.txt|*_time_sequence.txt) continue;; esac
  cmp -s "$f" "$W/out/$b" || fail "run 3: $b differs"
done
echo "stop file never created: complete run, outputs identical"

# 4. usage
"$BIN" --stop-file > /dev/null 2> "$W/run4.err"; rc=$?
[ $rc -eq 1 ] || fail "run 4: exit code $rc (expected 1)"
grep -q 'error : --stop-file needs a file name' "$W/run4.err" || fail "run 4: message"
echo "--stop-file without a name: exit 1"
rm -rf "$W"
exit 0
