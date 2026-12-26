"""Shows a run in the browser while it is being replayed.

A Rerun relay passes the replay on to a web page. The browser is used because the
native Rerun window does not start under WSL2, whose graphics driver lacks features.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import time
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

import rerun_cli

from amari_testbench.errors import InputError

RELAY_PORT, PAGE_PORT = 9876, 9090
START_TIMEOUT_S = 20.0
PAGE_LOAD_S = 5.0  # Lets the page appear before the first frame.


class Viewer:
    """A running relay with its web page."""

    def __init__(self, process: subprocess.Popen, relay: str, page: str) -> None:
        self.process, self.relay, self.page = process, relay, page

    def wait(self) -> None:
        """Keep the page available until Ctrl+C."""
        try:
            self.process.wait()
        except KeyboardInterrupt:
            pass


@contextmanager
def open_viewer(browser: bool = True) -> Iterator[Viewer]:
    """Start the relay, open its page, and stop the relay at the end."""
    relay_port, page_port = _free_port(RELAY_PORT), _free_port(PAGE_PORT)
    # The program itself: stopping the "rerun" script would leave this one running.
    program = Path(rerun_cli.__file__).with_name("rerun.exe" if sys.platform == "win32" else "rerun")
    command = [str(program), "--serve-web", "--port", str(relay_port), "--web-viewer-port", str(page_port)]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    try:
        for port in (relay_port, page_port):
            _wait_for(process, port)

        address = quote(f"rerun+http://localhost:{relay_port}/relay", safe="")
        viewer = Viewer(
            process, f"rerun+http://127.0.0.1:{relay_port}/relay", f"http://localhost:{page_port}/?url={address}"
        )

        if browser:
            _open_page(viewer.page)
            time.sleep(PAGE_LOAD_S)

        yield viewer
    finally:
        process.terminate()
        process.wait()


def _free_port(preferred: int) -> int:
    """The preferred port, or any free one if it is taken."""
    for port in (preferred, 0):
        with socket.socket() as probe:
            if sys.platform != "win32":  # Where a port counts as taken for a minute after use.
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return probe.getsockname()[1]

    raise InputError("no free port for the viewer")


def _wait_for(process: subprocess.Popen, port: int) -> None:
    deadline = time.monotonic() + START_TIMEOUT_S

    while time.monotonic() < deadline and process.poll() is None:
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)

    raise InputError("the Rerun viewer did not start; use --no-view to run without it")


def _open_page(page: str) -> None:
    """Open the default browser. From WSL that is the one on Windows."""
    windows = shutil.which("rundll32.exe") if sys.platform == "linux" else None

    try:
        if windows:
            # Through /init, because with systemd WSL often cannot start .exe files directly.
            subprocess.run(["/init", windows, "url.dll,FileProtocolHandler", page], check=False, timeout=15)
        else:
            webbrowser.open(page)
    except (OSError, subprocess.TimeoutExpired):
        pass  # The address is printed as well.
