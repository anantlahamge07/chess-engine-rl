# src/chess_engine/RL/replay_buffer.py
import pathlib, time
import numpy as np

class ReplayBuffer:
    def __init__(self, root: pathlib.Path, max_items: int = 200_000):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_items = max_items
        self.index = 0

    def add_game(self, samples):
        """
        samples: list of dicts with keys: state, policy, value
        """
        if not samples:
            return
        states  = np.stack([s["state"]  for s in samples])
        policies= np.stack([s["policy"] for s in samples])
        values  = np.array([s["value"]  for s in samples], dtype=np.float32)

        path = self.root / f"game_{int(time.time()*1000)}_{self.index}.npz"
        np.savez_compressed(path, state=states, policy=policies, value=values)
        self.index += 1