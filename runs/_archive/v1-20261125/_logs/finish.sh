#!/usr/bin/env bash
# After queue.sh: resume protocol-3 federated runs that a Ray OOM kill left without test.json (exact resume).
cd /root/mffer/mffer-exp
while pgrep -f runs/_logs/queue.sh >/dev/null; do sleep 60; done
for attempt in 1 2 3; do
  for d in runs/f[1-4]_*-s[012]-2026112[45]-*/; do
    d=${d%/}; [[ -f $d/test.json ]] && continue
    grep -q '^protocol: 3' "$d/config.yaml" 2>/dev/null || continue
    echo "$(date '+%F %H:%M') resume $d (attempt $attempt)"
    ./run resume "$d" > "runs/_logs/finish-$(basename "$d")-$attempt.out" 2>&1 \
      && echo "$(date '+%F %H:%M') done  $d" || echo "$(date '+%F %H:%M') FAILED $d (attempt $attempt)"
  done
done
conda run -n mffer python scripts/render_results.py > /dev/null 2>&1
echo "$(date '+%F %H:%M') finish finished"
