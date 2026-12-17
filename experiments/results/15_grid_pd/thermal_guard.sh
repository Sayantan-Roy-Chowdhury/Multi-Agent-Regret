#!/bin/bash
# Thermal guard for a background sweep. The machine went down without a log line at 18:21 on 2026-12-16 under a
# full sweep; its ACPI zone (thermal_zone0) has a critical trip at 97 C and sits near 92 C with four workers busy.
# Pauses the sweep's processes (SIGSTOP) when the zone reaches PAUSE_AT and resumes them (SIGCONT) at RESUME_AT.
# Usage: thermal_guard.sh <anchored pgrep -f pattern for the sweep's processes> <log file>
PATTERN="$1"; LOG="$2"
PAUSE_AT=${PAUSE_AT:-95000}; RESUME_AT=${RESUME_AT:-88000}
zone() { cat /sys/class/thermal/thermal_zone0/temp; }
note() { echo "$(date +%H:%M:%S) $*" >> "$LOG"; sync "$LOG"; }
paused=0; n=0
note "guard start: pause at $PAUSE_AT, resume at $RESUME_AT, pattern '$PATTERN'"
while pgrep -f "$PATTERN" > /dev/null; do
  t=$(zone)
  if [ "$paused" -eq 0 ] && [ "$t" -ge "$PAUSE_AT" ]; then
    pkill -STOP -f "$PATTERN"; paused=1; note "PAUSE acpitz=$t"
  elif [ "$paused" -eq 1 ] && [ "$t" -le "$RESUME_AT" ]; then
    pkill -CONT -f "$PATTERN"; paused=0; note "RESUME acpitz=$t"
  fi
  n=$((n + 1))
  if [ $((n % 12)) -eq 0 ]; then
    note "acpitz=$t pkg=$(cat /sys/class/thermal/thermal_zone8/temp) load=$(cut -d' ' -f1 /proc/loadavg) paused=$paused"
  fi
  sleep 5
done
pkill -CONT -f "$PATTERN" 2>/dev/null
note "guard end: no matching process"
