"""Turn a Rerun recording into the video and the GIF of the README.

    python scripts/record_video.py recording.rrd docs/media/amari_slam

Plays the recording in hidden Rerun viewers and takes one screenshot per video
frame. The MP4 runs at camera speed, the GIF at twice that. Needs a GPU or a
software renderer, and `pip install imageio-ffmpeg`.
"""

from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import rerun as rr
from PIL import Image

FPS = 15
GIF_STEP, GIF_FPS = 3, 10  # Every third frame at 10 fps: twice the speed.
GIF_WIDTH, GIF_COLORS = 900, 128
SIZE = (1600, 900)
TOP_BAR = 38  # Pixels of the viewer's own menu, cut off.
LOAD_S, SETTLE_S = 8.0, 0.35  # Time to read the file, and to draw after a jump.


def capture(recording: Path, folder: Path, times: list[tuple[int, float]], end: float, port: int) -> None:
    """Save one screenshot per (index, seconds) pair."""
    # Next to Python, so that the environment does not have to be activated.
    program = shutil.which("rerun", path=str(Path(sys.executable).parent))
    window = ["--window-size", f"{SIZE[0]}x{SIZE[1]}"]

    with rr.Viewer.spawn(headless=True, port=port, executable_path=program, extra_args=window) as viewer:
        viewer.open(str(recording.resolve()))
        time.sleep(LOAD_S)
        # The end first: the 3D views choose their camera from the complete scene.
        viewer.set_time("time", duration=end, play_state="paused")
        time.sleep(3.0)

        for index, seconds in times:
            viewer.set_time("time", duration=seconds, play_state="paused")
            time.sleep(SETTLE_S)
            image = Image.open(io.BytesIO(viewer.take_screenshot())).convert("RGB")
            image.crop((0, TOP_BAR, image.width, image.height)).save(folder / f"{index:05d}.png")


def encode(folder: Path, output: Path) -> None:
    """Write output.mp4 and output.gif from the numbered screenshots."""
    source = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(FPS)]
    source += ["-i", str(folder / "%05d.png")]
    video = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "24", "-preset", "slow"]
    video += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output.with_suffix(".mp4"))]
    # One palette for the whole GIF and no dithering: small, and free of flicker.
    gif = (
        f"select=not(mod(n\\,{GIF_STEP})),setpts=N/{GIF_FPS}/TB,scale={GIF_WIDTH}:-1:flags=lanczos,split[a][b];"
        f"[a]palettegen=max_colors={GIF_COLORS}[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
    )
    subprocess.run([*source, *video], check=True)
    subprocess.run([*source, "-vf", gif, "-r", str(GIF_FPS), str(output.with_suffix(".gif"))], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path, help="path without extension")
    parser.add_argument("--seconds", type=float, default=20.4, help="length of the recording")
    parser.add_argument("--workers", type=int, default=2, help="viewers that share the work, 1 GB of memory each or more")
    parser.add_argument("--port", type=int, default=9890, help="first of the ports that the viewers use")
    options = parser.parse_args()

    if not options.recording.is_file():
        parser.error(f"no such recording: {options.recording}")

    times = [(index, index / FPS) for index in range(int(options.seconds * FPS) + 1)]
    options.output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as name, ThreadPoolExecutor(options.workers) as pool:
        jobs = [
            pool.submit(
                capture, options.recording, Path(name), times[worker :: options.workers], options.seconds,
                options.port + worker,
            )
            for worker in range(options.workers)
        ]  # fmt: skip

        for job in jobs:
            job.result()

        encode(Path(name), options.output)

    for suffix in (".mp4", ".gif"):
        path = options.output.with_suffix(suffix)
        print(f"{path}: {path.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
