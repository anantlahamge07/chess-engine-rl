#!/usr/bin/env python
"""
BetterBot (minimax) vs Stockfish (weakened)
- Alternates colors each game
- Tiny random opening book to avoid identical games
- Saves PGN and prints a robust summary
"""

import sys
import time
import random
from pathlib import Path

# Make <project>/src importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import chess
import chess.pgn
import chess.engine


# ===================== CONFIG =====================
# Path to Stockfish (macOS Homebrew default). Change if needed.
STOCKFISH_PATH = "/opt/homebrew/bin/stockfish"

# Import your bot
#from chess_engine.policy.better_bot import better_bot
from chess_engine.policy.alpha_beta_bot import alpha_beta_bot

MY_BOT_DEPTH = 2  # raise later after alpha-beta or eval upgrades

# Stockfish weakness knobs (use any/all)
SF_SKILL = 1      # 0..20 (lower = weaker)
SF_LIMIT_ELO = 700    # if UCI_LimitStrength is supported
#SF_DEPTH = 1          # tiny depth; or use movetime instead

# Match params
NUM_GAMES = 10
OPENING_BOOK = [
    ["e2e4", "e7e5"],
    ["d2d4", "d7d5"],
    ["c2c4", "e7e5"],
    ["g1f3", "d7d5"],
]
SAVE_PGN_TO = PROJECT_ROOT / "data" / "matches" / f"betterbot_vs_sf_skill0_elo600_time3ms.pgn"# ==================================================


def stockfish_move(engine, board: chess.Board) -> chess.Move:
    # Configure weakness (some builds ignore parts; safe to try)
    try:
        engine.configure({
            "Skill Level": 1,          # weakest
            "UCI_LimitStrength": True,
            "UCI_Elo": 700             # very weak
        })
    except Exception:
        pass

    # IMPORTANT: Use a tiny time limit and DO NOT pass depth.
    # This is respected across Stockfish builds.
    result = engine.play(board, limit=chess.engine.Limit(time=0.003))  # ~3ms per move
    return result.move


def yourbot_move(board: chess.Board) -> chess.Move:
    # remove this after confirming once
    if not hasattr(yourbot_move, "_printed"):
        print(f"[BetterBot] Using depth={MY_BOT_DEPTH}")
        yourbot_move._printed = True
    return alpha_beta_bot(board, depth=3)


def apply_small_opening(board: chess.Board, node, ply_pair: list[str]):
    """Play 2 half-moves (White then Black) if legal and also record them into PGN."""
    for uci in ply_pair:
        if board.is_game_over():
            return node
        try:
            mv = chess.Move.from_uci(uci)
            if mv in board.legal_moves:
                board.push(mv)
                node = node.add_variation(mv)  # keep PGN tree in sync
            else:
                return node
        except Exception:
            return node
    return node


def play_one(engine, game_index: int) -> chess.pgn.Game:
    board = chess.Board()
    game = chess.pgn.Game()
    node = game

    your_bot_is_white = (game_index % 2 == 0)

    game.headers["Event"] = "BetterBot vs Stockfish (weak)"
    game.headers["Round"] = str(game_index + 1)
    game.headers["Date"] = time.strftime("%Y.%m.%d")
    game.headers["White"] = "BetterBot" if your_bot_is_white else "Stockfish"
    game.headers["Black"] = "Stockfish" if your_bot_is_white else "BetterBot"
    game._your_bot_is_white = your_bot_is_white  # internal flag for tally

    # Opening randomization
    #pair = random.choice(OPENING_BOOK)
    #node = apply_small_opening(board, node, pair)

    while not board.is_game_over():
        if board.turn == chess.WHITE:
            move = yourbot_move(board) if your_bot_is_white else stockfish_move(engine, board)
        else:
            move = stockfish_move(engine, board) if your_bot_is_white else yourbot_move(board)

        if move is None or move not in board.legal_moves:
            game.headers["Result"] = "0-1" if board.turn == chess.WHITE else "1-0"
            return game

        board.push(move)
        node = node.add_variation(move)

    outcome = board.outcome()
    game.headers["Result"] = outcome.result() if outcome else "*"
    return game


def main():
    SAVE_PGN_TO.parent.mkdir(parents=True, exist_ok=True)

    games = []
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
        print(f"Using Stockfish at: {STOCKFISH_PATH}")
        for i in range(NUM_GAMES):
            g = play_one(engine, i)
            games.append(g)
            print(f"Game {i+1}/{NUM_GAMES} result: {g.headers.get('Result','*')}  "
                  f"(BetterBot={'White' if g._your_bot_is_white else 'Black'})")

    # Save PGN
    with open(SAVE_PGN_TO, "w", encoding="utf-8") as f:
        for g in games:
            try:
                print(g, file=f, end="\n\n")
            except AssertionError as e:
                print(f"; Export error: {e}", file=f)
                last = g.end()
                if last:
                    print(f"; Last FEN: {last.board().fen()}\n", file=f)

    print(f"\nSaved PGN → {SAVE_PGN_TO}")

    # Tally
    wins = losses = draws = 0
    for g in games:
        res = g.headers.get("Result", "*")
        your_white = bool(getattr(g, "_your_bot_is_white", False))
        if res == "1-0":      # White won
            if your_white: wins += 1
            else: losses += 1
        elif res == "0-1":    # Black won
            if your_white: losses += 1
            else: wins += 1
        else:
            draws += 1

    print("\n=== Match Summary ===")
    print(f"Games:  {len(games)}")
    print(f"Wins:   {wins}")
    print(f"Losses: {losses}")
    print(f"Draws:  {draws}")


if __name__ == "__main__":
    main()