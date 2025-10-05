#!/usr/bin/env python
import sys, time, random
from pathlib import Path

# make src/ importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))

import chess
import chess.pgn

# --- import your bots (adjust paths if needed) ---
from chess_engine.policy.better_bot import better_bot          # your minimax/alphabeta wrapper
from chess_engine.policy.greedy_bot import greedy_bot           # 1-ply material greedy
from chess_engine.policy.random_bot import random_bot           # random legal move
from chess_engine.policy.alpha_beta_bot import alpha_beta_bot # if you added it
from chess_engine.policy.rl_bot import rl_bot                 # placeholder for your RL bot

# registry: name -> function(board)->move
BOTS = {
    "BetterBot": lambda b: better_bot(b, depth=2),   # change depth as you iterate
    "Greedy":    greedy_bot,
    "Random":    random_bot,
    "AlphaBeta": lambda b: alpha_beta_bot(b, depth=3),
    "RLBot":    rl_bot,  # placeholder for your RL bot if you add it
}

NUM_GAMES_PER_PAIR = 10   # each pair plays this many games (colors alternate)
MAX_MOVES = 100                # avoid infinite games
SAVE_PGN = PROJECT_ROOT / "data" / "matches" / "local_bots.pgn"

def play_game(white_name, black_name):
    white_bot = BOTS[white_name]
    black_bot = BOTS[black_name]
    board = chess.Board()
    game = chess.pgn.Game()
    node = game
    game.headers["Event"] = "Local Bot Match"
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    game.headers["Date"]  = time.strftime("%Y.%m.%d")

    for _ply in range(MAX_MOVES):
        if board.is_game_over(): break
        move = (white_bot if board.turn else black_bot)(board)
        if (move is None) or (move not in board.legal_moves):
            # illegal/None move = immediate loss for side to move
            game.headers["Result"] = "0-1" if board.turn else "1-0"
            return game
        board.push(move)
        node = node.add_variation(move)

    outcome = board.outcome()
    game.headers["Result"] = outcome.result() if outcome else "1/2-1/2"
    return game

def score_of(result, side_is_white):
    # returns 1/0.5/0 from perspective of the given side
    if result == "1-0": return 1.0 if side_is_white else 0.0
    if result == "0-1": return 0.0 if side_is_white else 1.0
    return 0.5

def main():
    SAVE_PGN.parent.mkdir(parents=True, exist_ok=True)
    names = list(BOTS.keys())
    standings = {n: {"W":0, "L":0, "D":0, "Pts":0.0} for n in names}
    games_out = []

    for i in range(len(names)):
        for j in range(i+1, len(names)):
            A, B = names[i], names[j]
            for k in range(NUM_GAMES_PER_PAIR):
                white, black = (A, B) if k % 2 == 0 else (B, A)
                g = play_game(white, black)
                games_out.append(g)
                res = g.headers["Result"]
                # update standings
                standings[white]["Pts"] += score_of(res, True)
                standings[black]["Pts"] += score_of(res, False)
                if res == "1-0":
                    standings[white]["W"] += 1; standings[black]["L"] += 1
                elif res == "0-1":
                    standings[black]["W"] += 1; standings[white]["L"] += 1
                else:
                    standings[white]["D"] += 1; standings[black]["D"] += 1
                print(f"{white} vs {black}: {res}")

    # save PGN
    with open(SAVE_PGN, "w", encoding="utf-8") as f:
        for g in games_out:
            print(g, file=f, end="\n\n")

    # print standings
    print("\n=== Standings ===")
    rows = sorted(
        ((n, s["W"], s["D"], s["L"], s["Pts"]) for n, s in standings.items()),
        key=lambda r: r[4], reverse=True
    )
    for n, W, D, L, P in rows:
        print(f"{n:10s}  W:{W:3d} D:{D:3d} L:{L:3d}  Pts:{P:.1f}")

    print(f"\nSaved PGN → {SAVE_PGN}")

if __name__ == "__main__":
    main()