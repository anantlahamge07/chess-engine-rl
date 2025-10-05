import chess
from chess_engine.eval.material import score_material

def greedy_bot(board):
    best_move = None
    best_value = -float('inf')
    mover_is_white = board.turn  # True if white to move, False if black

    for move in board.legal_moves:
        board.push(move)
        board_value = score_material(board)
        board.pop()

        # If it's black's turn, we want to minimize the score
        board_value = board_value if mover_is_white else -board_value

        if board_value > best_value:
            best_value = board_value
            best_move = move

    return best_move        



