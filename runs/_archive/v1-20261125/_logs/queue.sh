#!/usr/bin/env bash
# Protocol-3 paper queue (25 Nov): options off, min 20 / patience 10 / max 150 epochs.
cd /root/mffer/mffer-exp
step() {   # step <label> <./run args...>
    local label="$1"; shift
    echo "$(date '+%F %H:%M') start $label"
    if ./run "$@" > "runs/_logs/queue-$label.out" 2>&1; then echo "$(date '+%F %H:%M') done  $label"
    else echo "$(date '+%F %H:%M') FAILED $label (exit $?; see runs/_logs/queue-$label.out)"; fi
}
step f2-s0-resume resume runs/f2_actor-s0-20261124-1847
conda run -n mffer python scripts/render_results.py > /dev/null 2>&1
step u1 u1
step u2 u2
step c1 c1
step c2 c2
step f2-s1-s2 f2 1 2
step l1 l1
step f1 f1
for e in d1 d2 d3 d4 f3 f4; do step "$e" "$e"; done
echo "$(date '+%F %H:%M') queue finished"
