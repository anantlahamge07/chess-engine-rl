import chess
from chess_engine.eval.material import score_material

def minimax(board: chess.Board, depth: int, is_maximizing: bool) -> tuple[int, chess.Move | None]:
    

    mate_val = 99999
    if board.is_checkmate():
        return (-mate_val if is_maximizing else mate_val), None
    
    if board.is_stalemate() or board.is_insufficient_material():
        return 0, None
    
    if depth == 0 or board.is_game_over():
        return score_material(board), None
    
    if is_maximizing:
        best_value = -float("inf")
        best_move = None
        for move in board.legal_moves:
            board.push(move)
            val, _ = minimax(board, depth - 1, False) # it's blacks's turn
            board.pop()
            if val > best_value:
                best_value = val
                best_move = move
        return best_value, best_move
    else:

        best_value = float("inf")
        best_move = None
        for move in board.legal_moves:
            board.push(move)
            val, _ = minimax(board, depth - 1, True) # it's White's turn
            board.pop()

            if val < best_value:
                best_value = val
                best_move = move
        return best_value, best_move
    

