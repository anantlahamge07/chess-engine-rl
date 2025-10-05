import sys, pathlib, time, random
from typing import Tuple

import chess
import numpy as np
import tensorflow as tf

# make <project>/src importable if you run this file directly
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# ---- your modules ----
from chess_engine.RL.mcts import MCTS
from chess_engine.RL.model import PVConfig, make_policy_value_net

# --- simple opening seeds to reduce mirror draws (optional) ---
OPENING_BOOK = [
    ["e2e4", "e7e5"],
    ["d2d4", "d7d5"],
    ["c2c4", "e7e5"],
    ["g1f3", "d7d5"],
]

def temperature_for_ply(ply: int, temp_moves: int = 10) -> float:
    """High temperature for first few plies (explore), then 0 (argmax)."""
    return 1.0 if ply < temp_moves else 0.0

def mcts_move(model, board: chess.Board, sims: int, temp_moves: int = 10):
    """Call your MCTS to get a move from a model."""
    mcts = MCTS(model, n_simulations=sims, c_puct=1.0)   # use same settings for both sides
    pi, move = mcts.run(board, temperature=temperature_for_ply(board.fullmove_number*2 
                                                               - (0 if board.turn else 1), 
                                                               temp_moves))
    # fallbacks just in case
    if move is None or move not in board.legal_moves:
        move = next(iter(board.legal_moves), None)
    return move

def apply_small_opening(board: chess.Board):
    """Play 2 half-moves (white then black) to diversify starts."""
    pair = random.choice(OPENING_BOOK)
    for uci in pair:
        if board.is_game_over():
            break
        mv = chess.Move.from_uci(uci)
        if mv in board.legal_moves:
            board.push(mv)

def play_one_game(model_white, model_black, sims: int = 50, max_plies: int = 300) -> str:
    """Return '1-0', '0-1', or '1/2-1/2'."""
    board = chess.Board()
    apply_small_opening(board)

    ply = 0
    while not board.is_game_over() and ply < max_plies:
        if board.turn == chess.WHITE:
            mv = mcts_move(model_white, board, sims)
        else:
            mv = mcts_move(model_black, board, sims)
        if mv is None or mv not in board.legal_moves:
            # illegal/none -> resign for side to move
            return "0-1" if board.turn == chess.WHITE else "1-0"
        board.push(mv)
        ply += 1

    outcome = board.outcome()
    return outcome.result() if outcome else "1/2-1/2"

def arena(new_model, best_model, games: int = 40, sims: int = 50) -> Tuple[int,int,int,float]:
    """Play many games alternating colors. Returns (W,D,L,score_pct) from NEW's perspective."""
    wins = draws = losses = 0
    for i in range(games):
        if i % 2 == 0:
            # new as White, best as Black
            result = play_one_game(new_model, best_model, sims=sims)
            if result == "1-0": wins += 1
            elif result == "0-1": losses += 1
            else: draws += 1
        else:
            # new as Black, best as White
            result = play_one_game(best_model, new_model, sims=sims)
            if result == "1-0": losses += 1
            elif result == "0-1": wins += 1
            else: draws += 1

        print(f"Game {i+1}/{games}: {result}  (NEW {'White' if i%2==0 else 'Black'})")

    points = wins + 0.5 * draws          # 1 for win, 0.5 for draw
    score_pct = 100.0 * points / games
    print(f"\n=== Arena result (NEW vs BEST) ===")
    print(f"W:{wins}  D:{draws}  L:{losses}  →  {score_pct:.1f}%")
    return wins, draws, losses, score_pct

def load_model_or_init(path: pathlib.Path):
    """Try to load a saved Keras model; if missing, make a fresh one."""
    if path.exists():
        print(f"Loading model: {path}")
        return tf.keras.models.load_model(path)
    print("No saved model found; initializing a fresh PV net.")
    return make_policy_value_net(PVConfig())

def main():
    # paths you used in train.py (adjust to match your project)
    CKPT_DIR = PROJECT_ROOT / "src" / "chess_engine" / "RL" / "checkpoints"
    BEST = CKPT_DIR / "pv_best"
    NEW  = CKPT_DIR / "pv_latest"

    best_model = load_model_or_init(BEST)
    new_model  = load_model_or_init(NEW)

    # run arena
    GAMES = 40          # start with 20–40 for speed; raise later
    SIMS  = 50          # keep small for quick matches
    _, _, _, score_pct = arena(new_model, best_model, games=GAMES, sims=SIMS)

    THRESHOLD = 55.0    # promote if new scores ≥ 55%
    if score_pct >= THRESHOLD:
        print(f"\nPROMOTED: NEW ({score_pct:.1f}%) ≥ {THRESHOLD}% → replacing BEST")
        BEST.parent.mkdir(parents=True, exist_ok=True)
        # overwrite pv_best with pv_latest
        tf.keras.models.save_model(new_model, BEST)
    else:
        print(f"\nNOT promoted: NEW scored {score_pct:.1f}% (< {THRESHOLD}%). Keep current BEST.")

if __name__ == "__main__":
    main()