#!/usr/bin/env bash
# Live rehearsal at the demo's real settings: collector 30 s, main 30 s, config_demo.yaml,
# Locust spike as in DEMO_GUIDE.md. Live data goes to results/recovery/e2e_live_run/.
set -u
cd /d/proximascale
OUT=results/recovery/e2e_live_run; mkdir -p "$OUT"
export PROXIMASCALE_LIVE_METRICS_PATH="$OUT/metrics_live.csv"
export PYTHONUNBUFFERED=1
docker rm -f proximascale-app >/dev/null 2>&1
docker run -d --name proximascale-app --restart unless-stopped -p 5000:5000 proximascale-app:latest > "$OUT/app_container_id.txt"
for i in $(seq 1 30); do curl -s http://localhost:5000/health >/dev/null && break; sleep 1; done
echo "$(date -Iseconds) app up" | tee "$OUT/timeline.txt"
venv/Scripts/python.exe -m monitoring.collector > "$OUT/collector.log" 2>&1 &
COL=$!
venv/Scripts/python.exe main.py --config config_demo.yaml --interval 30 > "$OUT/main.log" 2>&1 &
MAIN=$!
echo "$(date -Iseconds) collector pid $COL, main pid $MAIN; idle warm-up 16 min" | tee -a "$OUT/timeline.txt"
sleep 960
echo "$(date -Iseconds) spike: locust 20 users, 150 s" | tee -a "$OUT/timeline.txt"
venv/Scripts/locust.exe -f data/locust_scenarios/spike_load.py --headless -u 20 -r 5 -t 150s \
  --host http://localhost:5000 --only-summary > "$OUT/locust.log" 2>&1
echo "$(date -Iseconds) spike over; idle 6 min" | tee -a "$OUT/timeline.txt"
sleep 360
kill $MAIN $COL 2>/dev/null; sleep 2; kill -9 $MAIN $COL 2>/dev/null
echo "$(date -Iseconds) stopped main + collector" | tee -a "$OUT/timeline.txt"
docker ps -a --filter "label=proximascale.managed=true" --format "{{.Names}} {{.Status}}" > "$OUT/workers_at_end.txt"
docker rm -f $(docker ps -aq --filter "label=proximascale.managed=true") >/dev/null 2>&1
docker stop proximascale-app >/dev/null 2>&1
cp logs/events.csv "$OUT/events.csv" 2>/dev/null
echo "$(date -Iseconds) done" | tee -a "$OUT/timeline.txt"
