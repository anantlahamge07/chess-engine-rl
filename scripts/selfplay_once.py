import sys, pathlib, time
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))

from chess_engine.RL.model import PVConfig, make_policy_value_net
from chess_engine.RL.selfplay import self_play_game
from chess_engine.RL.replay_buffer import ReplayBuffer
from chess_engine.RL.config import TrainConfig
import pathlib

def main():
    # very small sims so it runs fast
    cfg = TrainConfig(sims=30, max_plies=150, temp_moves=10)
    model = make_policy_value_net(PVConfig())
    buf_dir = PROJECT_ROOT / "src" / "chess_engine" / "RL" / "buffer"
    rb = ReplayBuffer(buf_dir, max_items=200_000)

    GAMES = 20   # do ~20 games to get started; you can increase later
    total_positions = 0
    for g in range(GAMES):
        samples = self_play_game(cfg, model)
        rb.add_game(samples)
        total_positions += len(samples)
        print(f"Game {g+1}/{GAMES}: {len(samples)} positions")
    print(f"Saved ~{total_positions} positions in {buf_dir}")

if __name__ == "__main__":
    main()