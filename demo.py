# /// script
# requires-python = ">=3.10"
# dependencies = ["rerun-sdk==0.47.0"]
# ///
"""Play the finished SLAM run. No GPU, dataset, training or setup needed.

    uv run demo.py
"""

from __future__ import annotations

import platform
import socket
import sys
from pathlib import Path

import rerun as rr
import rerun_cli

RECORDING = Path(__file__).resolve().parent / "demo" / "freiburg1_desk.rrd"


def main() -> int:
    if "microsoft" in platform.release().lower():
        print("error: the Rerun window does not start under WSL2; run this in PowerShell instead", file=sys.stderr)
        return 1

    with socket.socket() as probe:  # A new window, even if another viewer is open.
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    program = Path(rerun_cli.__file__).with_name("rerun.exe" if sys.platform == "win32" else "rerun")
    # Detached: the window stays open when this script ends.
    viewer = rr.Viewer.spawn(port=port, executable_path=str(program), hide_welcome_screen=True, detach_process=True)
    viewer.open(str(RECORDING))
    # Rerun would start at the end otherwise.
    viewer.set_time("time", duration=0, play_state="playing")
    print("The run is playing in the Rerun window. Close the window to end it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
