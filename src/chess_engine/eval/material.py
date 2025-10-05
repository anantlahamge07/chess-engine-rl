import chess

def score_material(board):
    piece_values = {
        chess.PAWN: 1,
        chess.KNIGHT: 3,
        chess.BISHOP: 3,
        chess.ROOK: 5,
        chess.QUEEN: 9,
        chess.KING: 0  # King is invaluable, but we set it to 0 for scoring purposes
    }
    
    score = 0
    for p, v in piece_values.items():
        score += v*len(board.pieces(p, chess.WHITE)) 
        score -= v*len(board.pieces(p, chess.BLACK)) 
    
    return score
# Positive score means White is ahead, negative means Black is ahead

