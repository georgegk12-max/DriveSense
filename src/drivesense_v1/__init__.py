"""Command-line launcher for a DriveSense source checkout."""
from pathlib import Path
import subprocess
import sys


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    if not (root / "server.py").is_file():
        raise SystemExit("Run uv run python server.py from a DriveSense checkout.")
    raise SystemExit(subprocess.call([sys.executable, str(root / "server.py")], cwd=root))
