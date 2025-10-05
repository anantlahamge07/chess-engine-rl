from dataclasses import dataclass

@dataclass
class TrainConfig:
    # config.py (TrainConfig)
    temp_moves: int = 10           # use temperature for first N plies of each game
    sims: int = 100
    temp_moves: int = 10
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25
    max_plies: int = 300
    buffer_size: int = 200_000
    batch_size: int = 512
    lr: float = 1e-3
    value_weight: float = 1.0
    weight_decay: float = 1e-4
    games_per_iter: int = 200
    updates_per_iter: int = 2000
    mcts_sims: int = 10     # how many simulations per move (start small)
    c_puct: float = 1.0       # exploration constant
    temperature: float = 1.0  # controls exploration in early moves
    max_moves: int = 60      # cutoff to avoid infinite games