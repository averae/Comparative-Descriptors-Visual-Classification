"""Run few-shot filtered comparative descriptor classification."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiment import run_from_cli


if __name__ == "__main__":
    run_from_cli("filtering")
