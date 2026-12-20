"""Production server entrypoint for ReqVerify using Waitress WSGI server."""

import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.request
import webbrowser

os.environ.setdefault("REQVERIFY_SKIP_WARMUP", "1")
from app import app, compute_code_hash, free_port
from database import init_db
from nlp_loader import warmup_models


def _find_app_browser() -> str | None:
    """Find Chrome or Edge executable in standard Windows locations."""
    candidates = [
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    return None


def _open_browser_app_mode(url: str) -> None:
    exe = _find_app_browser()
    if exe:
        subprocess.Popen([exe, f"--app={url}"])
    else:
        webbrowser.open(url)


def _poll_health_and_open(host: str, port: int, timeout_seconds: float = 180.0) -> None:
    """Poll /health until core_ready is True, print Ready + elapsed to console, then open browser."""
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    health_url = f"http://{connect_host}:{port}/health"
    app_url = f"http://{connect_host}:{port}/login"
    t0 = time.perf_counter()
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("core_ready"):
                    elapsed = time.perf_counter() - t0
                    print(f"Ready. ({elapsed:.1f}s)", flush=True)
                    _open_browser_app_mode(app_url)
                    return
        except Exception:
            pass
        time.sleep(0.5)
    print("Timed out waiting for core readiness.", flush=True)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("reqverify.production")

    parser = argparse.ArgumentParser(description="Run ReqVerify production server.")
    parser.add_argument("--host", default=os.environ.get("REQVERIFY_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("REQVERIFY_PORT", "5000")))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("REQVERIFY_THREADS", "4")))
    parser.add_argument("--open-browser", action="store_true", help="Open browser once /health core_ready is True")
    args = parser.parse_args()

    free_port(args.port)

    code_hash, file_count = compute_code_hash()
    print("Starting. Please wait.", flush=True)
    print(f"Code version hash: {code_hash} ({file_count} files)", flush=True)

    logger.info("Initializing database schema...")
    with app.app_context():
        init_db()

    try:
        from waitress import serve
    except ImportError:
        serve = None

    threading.Thread(target=warmup_models, daemon=True, name="reqverify_warmup").start()

    if args.open_browser:
        threading.Thread(
            target=_poll_health_and_open,
            args=(args.host, args.port, 180.0),
            daemon=True,
        ).start()

    if serve is not None:
        logger.info(
            "Starting ReqVerify production server on http://%s:%d (threads=%d)...",
            args.host,
            args.port,
            args.threads,
        )
        serve(app, host=args.host, port=args.port, threads=args.threads)
    else:
        logger.warning("Waitress not found. Falling back to built-in Flask server.")
        app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
