"""Start Flask, wait for /health core_ready, and open the local login page."""

import json
import socket
import subprocess
import time
import urllib.request
import webbrowser
from pathlib import Path


HOST = "127.0.0.1"
PORT = 5000
URL = f"http://{HOST}:{PORT}/"
HEALTH_URL = f"http://{HOST}:{PORT}/health"
PROJECT_ROOT = Path(__file__).resolve().parent
PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"


def port_is_ready():
    with socket.socket() as connection:
        connection.settimeout(0.5)
        return connection.connect_ex((HOST, PORT)) == 0


def _is_health_ready() -> bool:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return bool(data.get("core_ready"))
    except Exception:
        return False


def wait_for_health_ready(timeout_seconds: float = 120.0) -> bool:
    """Poll /health until core_ready (spaCy and embedding models) is True."""
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if _is_health_ready():
            return True
        time.sleep(0.5)
    return False


def main():
    if not PYTHON.is_file():
        raise RuntimeError(
            f"Project virtual-environment Python was not found: {PYTHON}"
        )

    if port_is_ready():
        print(f"Port {PORT} is already in use. Open {URL} in your browser.")
        webbrowser.open(URL)
        return

    process = subprocess.Popen(
        [str(PYTHON), str(PROJECT_ROOT / "app.py")],
        cwd=PROJECT_ROOT,
    )
    try:
        for _ in range(240):
            if process.poll() is not None:
                raise RuntimeError("Flask stopped before the browser could be opened.")
            if _is_health_ready():
                print(f"Flask is ready at {URL} (core_ready=True)")
                webbrowser.open(URL)
                process.wait()
                return
            time.sleep(0.5)
        process.terminate()
        raise RuntimeError("Flask did not report core_ready on /health within timeout.")
    except KeyboardInterrupt:
        process.terminate()


if __name__ == "__main__":
    main()
