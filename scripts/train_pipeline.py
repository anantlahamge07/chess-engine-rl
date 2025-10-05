#!/usr/bin/env python3
import sys, pathlib, time
import numpy as np

# import path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chess_engine.RL.model import PVConfig, make_policy_value_net
from chess_engine.RL.selfplay import self_play_game
from chess_engine.RL.replay_buffer import ReplayBuffer
from chess_engine.RL.config import TrainConfig
from keras.models import load_model
import tensorflow as tf
import chess

BUFFER_DIR = PROJECT_ROOT / "src" / "chess_engine" / "RL" / "buffer"
CKPT_DIR   = PROJECT_ROOT / "src" / "chess_engine" / "RL" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

def load_buffer(bufdir: pathlib.Path):
    X_list, P_list, Z_list = [], [], []
    for f in sorted(bufdir.glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        keys = set(d.keys())
        if {"state","policy","value"} <= keys:
            X_list.append(d["state"]); P_list.append(d["policy"]); Z_list.append(d["value"])
        elif {"states","pi","z"} <= keys:
            X_list.append(d["states"]); P_list.append(d["pi"]); Z_list.append(d["z"])
        elif "arr_0" in keys:
            arr = d["arr_0"]
            X_list.append(np.stack([t[0] for t in arr]))
            P_list.append(np.stack([t[1] for t in arr]))
            Z_list.append(np.array([t[2] for t in arr], dtype=np.float32))
    if not X_list:
        raise RuntimeError("No buffer data found.")
    X = np.concatenate(X_list, 0)
    P = np.concatenate(P_list, 0)
    Z = np.concatenate(Z_list, 0).astype(np.float32)
    # channels-first -> channels-last
    if X.ndim == 4 and X.shape[1] in (12,17) and X.shape[2:] == (8,8):
        X = np.moveaxis(X, 1, -1)
    return X, P, Z

def train_once():
    X, P, Z = load_buffer(BUFFER_DIR)
    cfg = PVConfig(in_channels=X.shape[-1]) if "in_channels" in PVConfig.__init__.__code__.co_varnames else PVConfig()
    model = make_policy_value_net(cfg)
    # if a previous latest exists, start from it
    latest = CKPT_DIR / "pv_latest.keras"
    if latest.exists():
        model = load_model(latest)

    out_names = [t.name.split(":")[0] for t in model.outputs]
    norm = [n.split("/")[-1].lower() for n in out_names]
    named = "policy" in norm and "value" in norm
    if named:
        policy_name = out_names[norm.index("policy")]
        value_name  = out_names[norm.index("value")]
        targets = {policy_name: P, value_name: Z}
        losses  = {policy_name: tf.keras.losses.CategoricalCrossentropy(from_logits=False),
                   value_name:  tf.keras.losses.MeanSquaredError()}
        metrics = {policy_name: "accuracy", value_name: "mse"}
    else:
        targets = [P, Z]
        losses  = [tf.keras.losses.CategoricalCrossentropy(from_logits=False),
                   tf.keras.losses.MeanSquaredError()]
        metrics = ["accuracy", "mse"]

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=losses, metrics=metrics)
    model.fit(X, targets, batch_size=64, epochs=3, validation_split=0.1, verbose=1)
    model.save(latest)
    print("Saved:", latest)

def main():
    cfg = TrainConfig(
        mcts_sims=50,        # start small for speed; raise over time
        c_puct=1.0,
        temperature=1.0,
        temp_moves=10,
        max_moves=80,
    )
    # self-play iterations per cycle
    GAMES = 60
    CYCLES = 3

    # model to evaluate inside MCTS will be loaded by your MCTS; here we only generate data via self_play_game
    rb = ReplayBuffer(BUFFER_DIR)

    for it in range(1, CYCLES+1):
        print(f"\n=== Cycle {it}/{CYCLES} ===")
        # (A) self-play
        from keras.models import load_model
        latest = CKPT_DIR / "pv_latest.keras"
        if latest.exists():
            model = load_model(latest)
        else:
            cfg_net = PVConfig()
            from chess_engine.RL.model import make_policy_value_net
            model = make_policy_value_net(cfg_net)

        total_positions = 0
        for g in range(1, GAMES+1):
            samples = self_play_game(cfg, model)
            rb.add_game(samples)
            total_positions += len(samples)
            print(f"Game {g}/{GAMES}: {len(samples)} positions")
        print(f"Saved ~{total_positions} positions to buffer.")

        # (B) train once on everything
        train_once()

        # (C) (optional) arena / gating here if you have it
        # python src/chess_engine/RL/arena.py  (or import & call)

        # (D) ramp sims gradually
        cfg.mcts_sims = min(int(cfg.mcts_sims * 1.5), 200)

if __name__ == "__main__":
    main()