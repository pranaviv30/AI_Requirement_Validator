"""Start Flask and open the local login page once."""

import socket
import subprocess
import time
import webbrowser
from pathlib import Path


HOST = "127.0.0.1"
PORT = 5000
URL = f"http://{HOST}:{PORT}/"
PROJECT_ROOT = Path(__file__).resolve().parent
PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"


def port_is_ready():
    with socket.socket() as connection:
        connection.settimeout(0.5)
        return connection.connect_ex((HOST, PORT)) == 0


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
        for _ in range(40):
            if process.poll() is not None:
                raise RuntimeError("Flask stopped before the browser could be opened.")
            if port_is_ready():
                print(f"Flask is running at {URL}")
                webbrowser.open(URL)
                process.wait()
                return
            time.sleep(0.25)
        process.terminate()
        raise RuntimeError("Flask did not start on the expected local port.")
    except KeyboardInterrupt:
        process.terminate()


if __name__ == "__main__":
    main()
