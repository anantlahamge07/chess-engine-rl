# src/chess_engine/sl/moves.py
import chess
from typing import List, Tuple

# ===== Public API =====

def move_to_id(move: chess.Move) -> int:
    """
    Map a chess.Move to an integer class id in [0, 4095] using from–to indexing.
    id = from_square * 64 + to_square

    Note: v1 ignores promotion type (you can extend later).
    """
    return move.from_square * 64 + move.to_square


def id_to_move_squares(idx: int) -> Tuple[int, int]:
    """
    Inverse of move_to_id: return (from_square, to_square), each in [0..63].
    """
    if not (0 <= idx < 4096):
        raise ValueError(f"idx must be in [0, 4095], got {idx}")
    return idx // 64, idx % 64


def id_to_uci(idx: int) -> str:
    """
    Convert a class id back to a UCI string like 'e2e4'.
    (No promotion handling in v1.)
    """
    from_sq, to_sq = id_to_move_squares(idx)
    m = chess.Move(from_sq, to_sq)
    return m.uci()


def legal_id_mask(board: chess.Board) -> List[int]:
    """
    Return the list of legal move IDs (to mask logits during inference).
    """
    return [move_to_id(m) for m in board.legal_moves]

# ===== Optional helpers you might want later =====
# - is_promotion(move: chess.Move) -> bool
# - encode_promotion(move) / decode_promotion(...)
# For v1 we keep it intentionally simple.