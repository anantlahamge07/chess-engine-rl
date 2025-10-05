import chess
from chess_engine.search.minimax import minimax

def better_bot(board, depth=2):
    _, best_move = minimax(board, depth, board.turn)
    return best_move

