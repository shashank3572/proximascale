"""REAL Docker end-to-end checks (not mocked), run in a subprocess.

tests/conftest.py stubs the docker SDK for the whole suite on purpose, so the
real checks run in their own interpreter: docs/recovery/scripts/docker_e2e.py
(actuator lifecycle, max_containers, a real Docker failure, traffic routing,
engine + real actuator). Skipped -- reported as BLOCKED -- when no Docker
daemon answers or the proximascale-app image is not built.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "docs" / "recovery" / "scripts" / "docker_e2e.py"


def _docker_ready():
    if shutil.which("docker") is None:
        return "BLOCKED: docker CLI not installed"
    try:
        server = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"],
                                capture_output=True, text=True, timeout=20)
        if server.returncode != 0 or not server.stdout.strip():
            return "BLOCKED: Docker daemon not reachable (start Docker Desktop)"
        image = subprocess.run(["docker", "image", "inspect", "proximascale-app:latest"],
                               capture_output=True, text=True, timeout=20)
        if image.returncode != 0:
            return ("BLOCKED: image proximascale-app:latest not built (docker build -f app/Dockerfile "
                    "-t proximascale-app -t proximascale-worker:latest .)")
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"BLOCKED: {e}"
    return ""


_BLOCKED = _docker_ready() if os.environ.get("PROXIMASCALE_SKIP_DOCKER_E2E") is None else \
    "skipped: PROXIMASCALE_SKIP_DOCKER_E2E is set"


@pytest.mark.skipif(bool(_BLOCKED), reason=_BLOCKED or "docker ready")
def test_real_docker_end_to_end(tmp_path):
    out = tmp_path / "docker_e2e.json"
    run = subprocess.run([sys.executable, str(SCRIPT), "--json", str(out)], cwd=ROOT,
                         capture_output=True, text=True, timeout=600)
    assert out.exists(), run.stdout + run.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    failed = [c for c in report["checks"] if not c["passed"]]
    assert not failed and run.returncode == 0, json.dumps(failed, indent=2) + run.stderr[-2000:]
    names = {c["check"].split()[0] for c in report["checks"]}
    assert {"A1", "A2", "A3", "A4", "B", "C", "D", "E"} <= names
