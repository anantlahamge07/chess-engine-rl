# src/chess_engine/sl/dataset.py
from __future__ import annotations
from pathlib import Path
from typing import Iterable, Iterator, Tuple, List, Optional
import io
import random

import chess
import chess.pgn
import numpy as np

from .encoding import encode_board
from .moves import move_to_id

Sample = Tuple[np.ndarray, int]  # (X: (12,8,8) tensor, y: class id)

# ===== PGN reading =====

def iter_pgn_games(pgn_path: Path) -> Iterator[chess.pgn.Game]:
    """
    Stream games from a .pgn text file.

    Usage:
        for g in iter_pgn_games(Path("data/pgns/somefile.pgn")):
            ...
    """
    with open(pgn_path, "r", encoding="utf-8") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            yield game


# ===== Single-game → samples =====

def samples_from_game(
    game: chess.pgn.Game,
    subsample_every: int = 1,
    max_plies: Optional[int] = None,
    min_plies: int = 0,
) -> Iterator[Sample]:
    """
    Convert a single PGN game's mainline into (X, y) samples.

    - X = encode_board(position BEFORE the move)  -> (12,8,8)
    - y = move_to_id(move that was played)        -> int in [0, 4095]

    Args:
        subsample_every: keep every k-th ply (1 keeps all moves)
        max_plies:       cap the number of plies processed from the start
        min_plies:       skip the entire game if its total plies < min_plies
    """
    total_plies = sum(1 for _ in game.mainline_moves())
    if total_plies < min_plies:
        return  # nothing yielded

    board = chess.Board()
    for ply_idx, move in enumerate(game.mainline_moves()):
        if max_plies is not None and ply_idx >= max_plies:
            break
        if board.is_game_over():
            break

        if ply_idx % subsample_every == 0:
            # Position BEFORE the move is the input
            if move in board.legal_moves:
                X = encode_board(board)           # (12,8,8)
                y = move_to_id(move)              # [0..4095]
                yield (X, y)
            else:
                # Malformed PGN or weird variation — skip safely
                pass

        board.push(move)  # advance position


# ===== Multiple PGN files → streaming samples =====

def build_samples(
    pgn_paths: Iterable[Path],
    max_games: Optional[int] = None,
    subsample_every: int = 1,
    max_plies_per_game: Optional[int] = None,
    min_plies_per_game: int = 0,
) -> Iterator[Sample]:
    """
    Stream (X, y) samples from one or more PGN files.

    This is a generator: it yields samples without loading everything into RAM.
    """
    seen = 0
    for p in pgn_paths:
        for game in iter_pgn_games(p):
            if max_games is not None and seen >= max_games:
                return
            yield from samples_from_game(
                game,
                subsample_every=subsample_every,
                max_plies=max_plies_per_game,
                min_plies=min_plies_per_game,
            )
            seen += 1


# ===== Simple in-memory split (if you materialize samples) =====

def split_train_val(
    samples: List[Sample],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[List[Sample], List[Sample]]:
    """
    Deterministic train/val split on an in-memory list of samples.
    """
    rng = random.Random(seed)
    idxs = list(range(len(samples)))
    rng.shuffle(idxs)
    k = int(len(samples) * (1.0 - val_ratio))
    train_idx, val_idx = idxs[:k], idxs[k:]
    train = [samples[i] for i in train_idx]
    val   = [samples[i] for i in val_idx]
    return train, val


# ===== Optional: in-memory Dataset wrapper =====

class PgnSampleDataset:
    """
    Minimal in-memory dataset wrapper.

    Usage:
        data = list(build_samples([Path("data/pgns/small.pgn")], max_games=200))
        ds = PgnSampleDataset(data)
        X, y = ds[0]
    """
    def __init__(self, samples: List[Sample]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        return self.samples[idx]