#!/usr/bin/env python3
import sys
from pathlib import Path
import chess

# make src/ importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chess_engine.policy.alpha_beta_bot import alpha_beta_bot  # or better_bot

DEFAULT_DEPTH = 3

def uci_loop():
    board = chess.Board()
    depth = DEFAULT_DEPTH

    def uci_ok():
        print("id name YourEngine")
        print("id author You")
        print("option name Depth type spin default 3 min 1 max 10")
        print("uciok", flush=True)

    def is_ready():
        print("readyok", flush=True)

    def new_game():
        nonlocal board
        board = chess.Board()

    def set_option(line: str):
        # setoption name Depth value N
        parts = line.split()
        if "Depth" in parts and "value" in parts:
            try:
                v = int(parts[parts.index("value")+1])
                nonlocal depth
                depth = max(1, min(10, v))
            except: pass

    def position(line: str):
        nonlocal board
        parts = line.split()
        if "startpos" in parts:
            board = chess.Board()
            if "moves" in parts:
                i = parts.index("moves")+1
                for u in parts[i:]:
                    board.push_uci(u)
        elif "fen" in parts:
            i = parts.index("fen")+1
            fen = " ".join(parts[i:i+6])
            board = chess.Board(fen)
            if "moves" in parts:
                j = parts.index("moves")+1
                for u in parts[j:]:
                    board.push_uci(u)

    def go(line: str):
        parts = line.split()
        d = depth
        if "depth" in parts:
            try: d = int(parts[parts.index("depth")+1])
            except: pass
        mv = alpha_beta_bot(board, depth=d)
        if not mv or mv not in board.legal_moves:
            print("bestmove 0000", flush=True)
        else:
            print(f"bestmove {mv.uci()}", flush=True)

    for raw in sys.stdin:
        cmd = raw.strip()
        if not cmd: continue
        if cmd == "uci": uci_ok()
        elif cmd == "isready": is_ready()
        elif cmd.startswith("ucinewgame"): new_game()
        elif cmd.startswith("setoption"): set_option(cmd)
        elif cmd.startswith("position"): position(cmd)
        elif cmd.startswith("go"): go(cmd)
        elif cmd in ("quit","stop"): break

if __name__ == "__main__":
    uci_loop()