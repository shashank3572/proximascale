#!/usr/bin/env bash
# Second live rehearsal (worker image tagged as documented): config_demo.yaml, 30 s polls,
# 6 min warm-up (decisions start at 10 readings, legacy model), Locust spike as in DEMO_GUIDE.md,
# 5 min cool-down. Samples the managed workers every 15 s. Output: results/recovery/e2e_live_run2/.
set -u
cd /d/proximascale
OUT=results/recovery/e2e_live_run2; mkdir -p "$OUT"
export PROXIMASCALE_LIVE_METRICS_PATH="$OUT/metrics_live.csv"
export PYTHONUNBUFFERED=1
docker rm -f proximascale-app >/dev/null 2>&1
docker images --format '{{.Repository}}:{{.Tag}} {{.ID}}' | grep proximascale > "$OUT/images.txt"
docker run -d --name proximascale-app --restart unless-stopped -p 5000:5000 proximascale-app:latest > "$OUT/app_container_id.txt"
for i in $(seq 1 30); do curl -s http://localhost:5000/health >/dev/null && break; sleep 1; done
echo "$(date -Iseconds) app up" | tee "$OUT/timeline.txt"
venv/Scripts/python.exe -m monitoring.collector > "$OUT/collector.log" 2>&1 &
COL=$!
venv/Scripts/python.exe main.py --config config_demo.yaml --interval 30 > "$OUT/main.log" 2>&1 &
MAIN=$!
( while true; do echo "$(date +%H:%M:%S) $(docker ps -a --filter label=proximascale.managed=true --format '{{.Names}}:{{.Status}}' 2>&1 | tr '\n' ' ')"; sleep 15; done ) > "$OUT/workers_timeline.txt" 2>&1 &
SAMPLER=$!
echo "$(date -Iseconds) collector pid $COL, main pid $MAIN, sampler $SAMPLER; warm-up 6 min" | tee -a "$OUT/timeline.txt"
sleep 360
echo "$(date -Iseconds) spike: locust 20 users, 150 s" | tee -a "$OUT/timeline.txt"
venv/Scripts/locust.exe -f data/locust_scenarios/spike_load.py --headless -u 20 -r 5 -t 150s \
  --host http://localhost:5000 --only-summary > "$OUT/locust.log" 2>&1
echo "$(date -Iseconds) spike over; cool-down 5 min" | tee -a "$OUT/timeline.txt"
sleep 300
kill $MAIN $COL 2>/dev/null; sleep 2; kill -9 $MAIN $COL 2>/dev/null
echo "$(date -Iseconds) stopped main + collector" | tee -a "$OUT/timeline.txt"
sleep 16; kill $SAMPLER 2>/dev/null
docker ps -a --filter "label=proximascale.managed=true" --format "{{.Names}} {{.Status}}" > "$OUT/workers_at_end.txt" 2>&1
echo "exit=$?" >> "$OUT/workers_at_end.txt"
docker rm -f $(docker ps -aq --filter "label=proximascale.managed=true") >/dev/null 2>&1
docker stop proximascale-app >/dev/null 2>&1
docker ps -a --format "{{.Names}} {{.Status}}" > "$OUT/containers_after_cleanup.txt" 2>&1
cp logs/events.csv "$OUT/events.csv" 2>/dev/null
echo "$(date -Iseconds) done" | tee -a "$OUT/timeline.txt"
