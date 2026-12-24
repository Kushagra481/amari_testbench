"""Command line of the SLAM pipeline.

    python run_slam.py run                      both passes, evaluation, recording
    python run_slam.py run --set dataset.max_frames=100
    python run_slam.py suite mapping            baseline experiments
    python run_slam.py report                   write docs/RESULTS.md from the suites
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from amari_testbench.errors import TestbenchError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "suite", "report"))
    parser.add_argument("name", nargs="?", help="suite: frontend, mapping or planning")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "amari.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one setting")
    parser.add_argument("--export", type=Path, metavar="DIR", help="run: also export for run_evaluation.py")
    parser.add_argument("--force", action="store_true", help="repeat runs that already exist")
    options = parser.parse_args()

    try:
        if options.command == "suite":
            return _suite(options)
        if options.command == "report":
            return _report(options)
        return _run(options)
    except TestbenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _run(options: argparse.Namespace) -> int:
    from amari.backend.pipeline import run_backend
    from amari.config import load_amari_config
    from amari.evaluation import evaluate_backend, evaluate_frontend
    from amari.frontend.pipeline import run_frontend
    from amari.viewer import write_recording

    config = load_amari_config(options.config, options.set)
    frontend = run_frontend(config, options.force)
    backend = run_backend(config, frontend, force=options.force)
    print(json.dumps(evaluate_frontend(frontend), indent=1))
    print(json.dumps(evaluate_backend(backend, frontend), indent=1))

    if options.export:
        from amari.export import export_run

        print(f"exported to {export_run(frontend, backend, options.export)}")

    recording = write_recording(frontend, backend, backend / "recording.rrd")
    print(f"recording: {recording}\nopen it with: rerun {recording}")
    return 0


def _suite(options: argparse.Namespace) -> int:
    from amari.experiments import SUITES, run_suite

    if options.name not in SUITES:
        print(f"error: choose a suite: {', '.join(SUITES)}", file=sys.stderr)
        return 1

    table = run_suite(options.config, options.name, options.set, options.force)
    print(table.T.to_string())
    return 0


def _report(options: argparse.Namespace) -> int:
    from amari.config import load_amari_config
    from amari.report import write_report

    runs = Path(load_amari_config(options.config, options.set).runs_dir).expanduser()
    print(write_report(runs / "reports", ROOT / "docs" / "RESULTS.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
