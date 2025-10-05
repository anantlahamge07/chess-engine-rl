# src/chess_engine/RL/selfplay.py
import chess
import numpy as np

from .mcts import MCTS
from .encoding import encode_board, move_to_index
from .config import TrainConfig


def _visits_to_policy_4096(move_visits: dict[chess.Move, int]) -> np.ndarray:
    """Convert visit counts at root into a 4096-dim policy vector."""
    pi = np.zeros((4096,), dtype=np.float32)
    if not move_visits:
        return pi
    total = float(sum(move_visits.values()))
    if total <= 0:
        return pi
    for mv, N in move_visits.items():
        pi[move_to_index(mv)] = float(N) / total
    return pi


def _sample_move_from_visits(move_visits: dict[chess.Move, int], temperature: float) -> chess.Move | None:
    """Sample a move ∝ N^(1/t). If t==0 (or <=0), return argmax (deterministic)."""
    if not move_visits:
        return None
    moves = list(move_visits.keys())
    visits = np.array([move_visits[m] for m in moves], dtype=np.float32)
    if visits.sum() <= 0:
        return moves[0]
    if temperature and temperature > 0:
        probs = visits ** (1.0 / float(temperature))
        probs /= probs.sum()
        idx = int(np.random.choice(len(moves), p=probs))
        return moves[idx]
    return moves[int(np.argmax(visits))]


def self_play_game(cfg: TrainConfig, model) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """
    Play one self-play game using MCTS + current model.

    Returns a list of (state_planes, pi_4096, z) tuples, where:
      - state_planes: (C,8,8) float32 from encode_board
      - pi_4096: policy target built from root visit counts (size 4096)
      - z: game outcome from each position’s POV (+1/-1/0)
    """
    board = chess.Board()
    mcts = MCTS(model, n_simulations=cfg.mcts_sims, c_puct=cfg.c_puct)

    states: list[np.ndarray] = []
    policies: list[np.ndarray] = []
    stms: list[int] = []

    ply = 0
    while not board.is_game_over() and ply < cfg.max_moves:
        # 1) Encode board
        states.append(encode_board(board))
        stms.append(1 if board.turn == chess.WHITE else -1)

        # 2) Run MCTS (support multiple return formats)
        result = mcts.run(board)

        best_move = None
        move_visits = None
        pi_4096 = None

        if isinstance(result, tuple) and len(result) == 2:
            a, b = result

            # Case A: (Move, dict)
            if hasattr(a, "uci") and isinstance(b, dict):
                best_move, move_visits = a, b
                pi_4096 = _visits_to_policy_4096(move_visits)

            # Case B: (dict, Move)
            elif isinstance(a, dict) and hasattr(b, "uci"):
                move_visits, best_move = a, b
                pi_4096 = _visits_to_policy_4096(move_visits)

            # Case C: (np.ndarray, Move) -> already (pi, best_move)
            elif isinstance(a, np.ndarray) and hasattr(b, "uci"):
                pi_4096, best_move = a, b
                if pi_4096.shape != (4096,):
                    pi_4096 = pi_4096.reshape(-1).astype(np.float32)
                s = float(pi_4096.sum())
                if s > 0:
                    pi_4096 = (pi_4096 / s).astype(np.float32)
                else:
                    pi_4096 = np.zeros((4096,), dtype=np.float32)
                    legals = list(board.legal_moves)
                    if legals:
                        w = 1.0 / len(legals)
                        for mv in legals:
                            pi_4096[move_to_index(mv)] = w

            # Case D: (Move, np.ndarray)
            elif hasattr(a, "uci") and isinstance(b, np.ndarray):
                best_move, pi_4096 = a, b
                if pi_4096.shape != (4096,):
                    pi_4096 = pi_4096.reshape(-1).astype(np.float32)
                s = float(pi_4096.sum())
                if s > 0:
                    pi_4096 = (pi_4096 / s).astype(np.float32)

            else:
                raise TypeError(f"MCTS.run returned unexpected types: {type(a)} {type(b)}")
        else:
            raise TypeError(f"MCTS.run must return a tuple, got: {type(result)}")

        # one-time debug
        if not getattr(self_play_game, "_dbg_printed", False):
            print("DEBUG MCTS.run types:",
                  "best_move:", type(best_move),
                  "move_visits:", type(move_visits),
                  "pi:", None if pi_4096 is None else pi_4096.shape)
            self_play_game._dbg_printed = True

        # 3) Save policy
        policies.append(pi_4096)

        # 4) Choose move
        if move_visits is not None:
            chosen = _sample_move_from_visits(move_visits, cfg.temperature)
            move_to_play = chosen if chosen is not None else best_move
        else:
            legals = list(board.legal_moves)
            if not legals:
                break
            probs = np.array([pi_4096[move_to_index(mv)] for mv in legals], dtype=np.float32)
            if probs.sum() <= 1e-12:
                probs = np.ones((len(legals),), dtype=np.float32) / len(legals)
            else:
                probs /= probs.sum()
            if cfg.temperature and cfg.temperature > 0:
                t = float(cfg.temperature)
                softened = probs ** (1.0 / t)
                probs = softened / softened.sum()
                idx = int(np.random.choice(len(legals), p=probs))
                move_to_play = legals[idx]
            else:
                move_to_play = legals[int(np.argmax(probs))]

        # 5) Push move
        if move_to_play not in board.legal_moves:
            move_to_play = best_move if best_move in board.legal_moves else next(iter(board.legal_moves), None)
            if move_to_play is None:
                break
        board.push(move_to_play)
        ply += 1

    # 6) Game result
    res = board.result()
    if res == "1-0":
        game_value = 1.0
    elif res == "0-1":
        game_value = -1.0
    else:
        game_value = 0.0

    # 7) Assign z per position from POV
    data: list[tuple[np.ndarray, np.ndarray, float]] = []
    for s, pi, stm in zip(states, policies, stms):
        z = game_value * (1 if stm == 1 else -1)
        data.append({
            "state": s,
            "policy": pi,
            "value": z
        })
                     

    return data