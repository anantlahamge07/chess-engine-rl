import numpy as np
import chess

def encode_board(board: chess.Board) -> np.ndarray:
    """
    Encode a chess board into a 12x8x8 numpy array.
    12 planes = 6 piece types × 2 colors
    """
    tensor = np.zeros((12, 8, 8), dtype=np.float32)

    piece_to_plane = {
        chess.PAWN: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
        chess.KING: 5,
    }

    for square, piece in board.piece_map().items():
        rank = square // 8
        row = 7 - rank  # flip rank so White is at bottom
        col = square % 8

        plane = piece_to_plane[piece.piece_type]
        if piece.color == chess.BLACK:
            plane += 6
        tensor[plane, row, col] = 1.0

    return tensor


def move_to_index(move: chess.Move) -> int:
    """Map a move to a unique index 0..4095."""
    return move.from_square * 64 + move.to_square


def index_to_move(index: int) -> chess.Move:
    """Recover a chess.Move from an index 0..4095."""
    from_sq, to_sq = divmod(index, 64)
    return chess.Move(from_sq, to_sq)