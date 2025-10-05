#!/usr/bin/env python3
# scripts/uci_rl_engine.py
# A minimal UCI engine wrapper that uses your PV (policy+value) model + MCTS.

import sys, sys
import sys as _sys
import pathlib
import time
import re
import chess
import numpy as np
import tensorflow as tf
from keras.models import load_model


# --- Ensure we can import your package (adds .../chess-engine/src to sys.path)
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(SRC_DIR))

from chess_engine.RL.model import PVConfig, make_policy_value_net
from chess_engine.RL.mcts import MCTS


# ---------------------------
# Engine state / configuration
# ---------------------------
class RLUCIEngine:
    def __init__(self):
        # UCI options (you can tweak defaults)
        self.name = "YourRLBot"
        self.author = "You"

        # Load trained model 
        model_path = PROJECT_ROOT / "src" / "chess_engine" / "RL" / "checkpoints" / "pv_latest.keras"
        print(f"[RLUCIEngine] Loading model from {model_path}")
        self.model = load_model(model_path)


        self.sims = 200              # number of MCTS simulations per move
        self.temperature = 0.0       # 0 = pick argmax visits (deterministic)
        self.think_overhead_ms = 0   # artificial delay if you want

        # Chess state
        self.board = chess.Board()

        # Build a PV model (untrained for now) and MCTS
        cfg = PVConfig()
        self.model = make_policy_value_net(cfg)  # builds + compiles
        self.mcts = MCTS(self.model, n_simulations=self.sims, c_puct=1.0)
    # ------------ UCI protocol handlers ------------
    def cmd_uci(self):
        print(f"id name {self.name}")
        print(f"id author {self.author}")
        # Expose a couple of adjustable options
        print("option name Sims type spin default 200 min 10 max 5000")
        print("option name Temperature type spin default 0 min 0 max 2")
        print("uciok")
        _sys.stdout.flush()

    def cmd_isready(self):
        print("readyok")
        _sys.stdout.flush()

    def cmd_ucinewgame(self):
        self.board = chess.Board()
        # re-instantiate MCTS with current sims (so changes via setoption apply)
        self.mcts = MCTS(self.model, n_simulations=self.sims, c_puct=1.0)

    def cmd_setoption(self, line: str):
        """
        Example lines:
          setoption name Sims value 400
          setoption name Temperature value 1
        """
        # Very lightweight parser
        m = re.search(r"name\s+(\S+)\s+value\s+(.+)$", line)
        if not m:
            return
        name = m.group(1)
        value = m.group(2).strip()
        if name.lower() == "sims":
            try:
                self.sims = int(value)
                # re-create MCTS so new sims value is used
                self.mcts = MCTS(self.model, n_simulations=self.sims, c_puct=1.0)
            except ValueError:
                pass
        elif name.lower() == "temperature":
            try:
                self.temperature = float(value)
            except ValueError:
                pass

    def cmd_position(self, line: str):
        """
        Supports:
          position startpos
          position startpos moves e2e4 e7e5 ...
          position fen <FEN ...> [moves ...]
        """
        tokens = line.strip().split()
        if len(tokens) < 2:
            return
        # reset board
        if tokens[1] == "startpos":
            self.board = chess.Board()
            moves_start = 2
        elif tokens[1] == "fen":
            # tokens: position fen <fen 6 or so tokens> [moves ...]
            try:
                fen_parts = []
                i = 2
                # FEN has 6 fields; grab them
                for _ in range(6):
                    fen_parts.append(tokens[i])
                    i += 1
                fen = " ".join(fen_parts)
                self.board = chess.Board(fen)
                moves_start = i
            except Exception:
                # fallback to startpos on bad FEN
                self.board = chess.Board()
                moves_start = len(tokens)
        else:
            # unknown -> ignore
            return

        # apply moves if present
        if moves_start < len(tokens) and tokens[moves_start] == "moves":
            for uci in tokens[moves_start + 1:]:
                try:
                    move = chess.Move.from_uci(uci)
                    if move in self.board.legal_moves:
                        self.board.push(move)
                    else:
                        # ignore illegal to be safe
                        pass
                except Exception:
                    pass

    def cmd_go(self, line: str):
        """
        Handles:
          go
          go depth N
          go movetime T
          go wtime 12345 btime 67890 winc 0 binc 0
        For simplicity we use self.sims simulations regardless, but you could
        wire movetime into a time manager if you want.
        """
        # optional: parse depth/movetime, but we'll just run self.sims simulations
        # You could map movetime to sims here if desired.
        # Run MCTS
        if self.think_overhead_ms > 0:
            time.sleep(self.think_overhead_ms / 1000.0)

        # Run the search
        try:
            pi, move = self.run_mcts(self.board, self.temperature)
        except Exception:
            # As a failsafe, if MCTS fails, play a random legal move
            move = next(iter(self.board.legal_moves), None)

        if move is None:
            print("bestmove 0000")
        else:
            print(f"bestmove {move.uci()}")
        _sys.stdout.flush()

    def run_mcts(self, board: chess.Board, temperature: float = 0.0):
        """
        Returns (pi, best_move). pi is not used by UCI, but handy for training.
        """
        # Ensure the MCTS has the current sims value
        if self.mcts.n_simulations != self.sims:
            self.mcts = MCTS(self.model, n_simulations=self.sims, c_puct=1.0)

        # The MCTS.run should return (pi, move) or (move_visits, move)
        # In your implementation it's (best_move, move_visits) OR (pi, move).
        # We'll handle both possibilities robustly.
        result = self.mcts.run(board, temperature=temperature)  # adjust if your signature differs
        # Try to unpack by type:
        if isinstance(result, tuple) and len(result) == 2:
            a, b = result
            # Heuristic: if 'a' looks like a numpy array or list of floats (policy), treat it as (pi, move)
            if hasattr(a, "__len__") and not isinstance(a, chess.Move):
                pi, move = a, b
            else:
                # treat as (move, move_visits)
                move, _visits = a, b
                pi = None
        else:
            # Unexpected: return just a move
            pi, move = None, result
        return pi, move


def main():
    eng = RLUCIEngine()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        if line == "uci":
            eng.cmd_uci()
        elif line == "isready":
            eng.cmd_isready()
        elif line.startswith("setoption"):
            eng.cmd_setoption(line)
        elif line == "ucinewgame":
            eng.cmd_ucinewgame()
        elif line.startswith("position"):
            eng.cmd_position(line)
        elif line.startswith("go"):
            eng.cmd_go(line)

        elif line == "quit":
            break
        # ignore: stop, ponderhit, etc.

if __name__ == "__main__":
    main()