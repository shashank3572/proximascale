"""Recovery check: REAL Docker end-to-end verification of the actuator.

Not mocked. Uses the real Docker SDK and daemon, the proximascale-app image,
and its own container prefix (proximascale-e2e-*), so it never touches the
demo's proximascale-app / proximascale-worker-* containers. Everything it
creates is removed at the end, also on failure.

    docker build -f app/Dockerfile -t proximascale-app -t proximascale-worker:latest .
    venv\\Scripts\\python.exe docs\\recovery\\scripts\\docker_e2e.py [--json out.json]

Checks
  A  scale_up creates a labelled worker that becomes healthy; scale_down removes it
  B  max_containers is enforced (False without an error, engine says max_reached)
  C  a real Docker failure (missing image) is reported as an error, nothing left behind
  D  ROUTING: requests sent to the app never reach a worker (pool mode, no load balancer)
  E  DecisionEngine + real actuator: forecast high -> a real container; low -> removed;
     current CPU high -> no scale-down (guard)
Exit code 0 only if every check passed.
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import docker                                        # noqa: E402  (the REAL SDK)

from actuator.docker_scaler import DockerActuator    # noqa: E402
from decision.engine import DecisionEngine           # noqa: E402

IMAGE = "proximascale-app:latest"
PREFIX = "proximascale-e2e"
APP_NAME = "proximascale-e2etest-app"   # must NOT contain "proximascale-e2e-": the actuator adopts such names as workers
APP_PORT = 5099
results = []


def check(name, ok, **detail):
    results.append({"check": name, "passed": bool(ok), **detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {json.dumps(detail, default=str)}", flush=True)
    return ok


def actuator(**cfg):
    base = {"image": IMAGE, "container_prefix": PREFIX, "min_containers": 0,
            "max_containers": 2, "readiness_timeout_seconds": 45,
            "restart_policy": "no", "worker_health_check": True}
    return DockerActuator({**base, **cfg})


def cleanup(client):
    for c in client.containers.list(all=True, filters={"label": f"proximascale.prefix={PREFIX}"}):
        c.remove(force=True)
    for c in client.containers.list(all=True, filters={"name": APP_NAME}):
        c.remove(force=True)


def http_json(url, data=None):
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode())


def worker_request_count(container):
    code, out = container.exec_run(
        ["python", "-c", "import urllib.request;print(urllib.request.urlopen("
         "'http://127.0.0.1:5000/request-rate',timeout=5).read().decode())"])
    if code != 0:
        raise RuntimeError(out.decode(errors="replace"))
    return json.loads(out.decode().strip())["request_count"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    client = docker.from_env()
    client.ping()
    client.images.get(IMAGE)                         # fails loudly if not built
    cleanup(client)
    try:
        # A ----------------------------------------------------------------
        act = actuator()
        t0 = time.time()
        up = act.scale_up()
        ready_s = time.time() - t0
        status = act.worker_status()
        labels = status and client.containers.get(status[0]["id"]).labels
        check("A1 scale_up creates one worker", up and act.replica_count() == 1,
              returned=up, replicas=act.replica_count())
        check("A2 worker becomes healthy (Docker healthcheck)", act.last_ready is True,
              last_ready=act.last_ready, seconds_to_ready=round(ready_s, 1),
              health=[s["healthy"] for s in status])
        check("A3 worker is labelled and not reported as serving traffic",
              bool(labels) and labels.get("proximascale.managed") == "true"
              and all(s["traffic_serving"] is False for s in status),
              labels=labels, traffic_serving=[s["traffic_serving"] for s in status])
        t0 = time.time()
        down = act.scale_down()
        check("A4 scale_down removes it", down and act.replica_count() == 0,
              returned=down, replicas=act.replica_count(), seconds=round(time.time() - t0, 1))

        # B ----------------------------------------------------------------
        act = actuator(max_containers=1, readiness_timeout_seconds=0)
        first, second = act.scale_up(), act.scale_up()
        engine = DecisionEngine(config={"cooldown_seconds": 0, "adaptive_min_samples": 10 ** 9,
                                        "use_anomaly_bypass": False, "use_upper_bound_risk": False},
                                actuator=act)
        signal = engine.evaluate(95.0)
        check("B max_containers enforced, reported as max_reached (not error)",
              first and not second and act.last_error is None and signal == "hold"
              and engine.last_reason == "max_reached" and act.replica_count() == 1,
              first=first, second=second, reason=engine.last_reason, replicas=act.replica_count())
        act.scale_down()

        # C ----------------------------------------------------------------
        bad = actuator(image="proximascale-does-not-exist:never")
        engine = DecisionEngine(config={"cooldown_seconds": 180, "adaptive_min_samples": 10 ** 9,
                                        "use_anomaly_bypass": False, "use_upper_bound_risk": False},
                                actuator=bad)
        signal = engine.evaluate(95.0)
        left = client.containers.list(all=True, filters={"label": f"proximascale.prefix={PREFIX}"})
        check("C Docker failure reported as an error, no cooldown armed, nothing left behind",
              signal == "hold" and engine.last_reason == "cpu_high_error"
              and bool(bad.last_error) and not engine.hysteresis.is_cooling_down() and not left,
              reason=engine.last_reason, error=(bad.last_error or "")[:160], leftovers=len(left))

        # D ----------------------------------------------------------------
        client.containers.run(IMAGE, name=APP_NAME, detach=True, ports={"5000/tcp": APP_PORT})
        deadline = time.time() + 30
        while True:
            try:
                http_json(f"http://127.0.0.1:{APP_PORT}/health")
                break
            except Exception:
                if time.time() > deadline:
                    raise
                time.sleep(0.5)
        act = actuator(readiness_timeout_seconds=45)
        act.scale_up()
        worker = client.containers.get(act.worker_status()[0]["id"])
        http_json(f"http://127.0.0.1:{APP_PORT}/request-rate/reset", data=b"")
        before_worker = worker_request_count(worker)
        n = 40
        for _ in range(n):
            urllib.request.urlopen(f"http://127.0.0.1:{APP_PORT}/work/light", timeout=10).read()
        app_count = http_json(f"http://127.0.0.1:{APP_PORT}/request-rate")["request_count"]
        after_worker = worker_request_count(worker)
        check("D ROUTING: all requests reach the app container, none reach the worker",
              app_count >= n and after_worker == before_worker == 0,
              requests_sent=n, app_counted=app_count, worker_counted=after_worker,
              conclusion="workers are a resource pool; traffic is NOT distributed")
        act.scale_down()

        # E ----------------------------------------------------------------
        act = actuator(readiness_timeout_seconds=45)
        engine = DecisionEngine(config={"cooldown_seconds": 0, "adaptive_min_samples": 10 ** 9,
                                        "use_anomaly_bypass": False, "use_upper_bound_risk": False,
                                        "scale_down_max_current_cpu": 75.0, "min_containers": 0},
                                actuator=act)
        s_up = engine.evaluate(95.0, current_cpu=80.0)
        r_up = engine.last_reason
        n_up = act.replica_count()
        s_guard = engine.evaluate(5.0, current_cpu=95.0)
        r_guard = engine.last_reason
        n_guard = act.replica_count()
        s_down = engine.evaluate(5.0, current_cpu=10.0)
        check("E engine + real actuator: up, guarded hold, down",
              (s_up, r_up, n_up) == ("scale_up", "cpu_high", 1)
              and (s_guard, r_guard, n_guard) == ("hold", "scale_down_guard", 1)
              and s_down == "scale_down" and act.replica_count() == 0,
              up=(s_up, r_up, n_up), guard=(s_guard, r_guard, n_guard),
              down=(s_down, engine.last_reason, act.replica_count()))
    finally:
        cleanup(client)
    passed = all(r["passed"] for r in results)
    summary = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "docker_server": client.version()["Version"],
               "image": IMAGE, "image_id": client.images.get(IMAGE).short_id, "passed": passed,
               "checks": results, "type": "real Docker end-to-end (not mocked)"}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("ALL PASSED" if passed else "SOME CHECKS FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
