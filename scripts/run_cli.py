#!/usr/bin/env python
import sys
from pathlib import Path

# Add <project>/src to sys.path so "chess_engine" can be imported
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chess_engine.play.cli import play_game as play_cli

if __name__ == "__main__":
    play_cli()