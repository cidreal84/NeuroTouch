"""Small loader used by tests for numbered experiment scripts."""
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]


def load_experiment(name):
    return runpy.run_path(str(ROOT / "experiments" / name))
