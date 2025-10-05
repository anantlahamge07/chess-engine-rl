import chess
from chess_engine.search.alphabeta import alphabeta

def alpha_beta_bot(board: chess.Board, depth: int = 3) -> chess.Move | None:
    _, best_move = alphabeta(board, depth, -float("inf"), float("inf"), board.turn)
    return best_move