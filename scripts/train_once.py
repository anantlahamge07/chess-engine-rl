#!/usr/bin/env python3
import sys, pathlib
import numpy as np
import tensorflow as tf

# --- Make src/ importable ---
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chess_engine.RL.model import PVConfig, make_policy_value_net

BUFFER_DIR = PROJECT_ROOT / "src" / "chess_engine" / "RL" / "buffer"
CKPT_DIR   = PROJECT_ROOT / "src" / "chess_engine" / "RL" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# -------- Loader (supports multiple key styles) --------
def load_buffer(bufdir: pathlib.Path):
    X_list, P_list, Z_list = [], [], []
    files = sorted(bufdir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz files in {bufdir}")

    for f in files:
        data = np.load(f, allow_pickle=True)
        keys = set(data.keys())

        # Preferred new style
        if {"state","policy","value"} <= keys:
            X_list.append(data["state"])
            P_list.append(data["policy"])
            Z_list.append(data["value"])
            continue

        # Older variant
        if {"states","pi","z"} <= keys:
            X_list.append(data["states"])
            P_list.append(data["pi"])
            Z_list.append(data["z"])
            continue

        # Fallback: tuple array (state, pi, value)
        if "arr_0" in keys:
            arr = data["arr_0"]
            X_list.append(np.stack([t[0] for t in arr]))
            P_list.append(np.stack([t[1] for t in arr]))
            Z_list.append(np.array([t[2] for t in arr], dtype=np.float32))
            continue

        raise KeyError(f"{f} had unexpected keys {list(keys)}")

    X = np.concatenate(X_list, axis=0)   # (N, C, 8, 8) expected from self-play
    P = np.concatenate(P_list, axis=0)   # (N, 4096)
    Z = np.concatenate(Z_list, axis=0).astype(np.float32)  # (N,)
    return X, P, Z

def main():
    print("Loading buffer…")
    X, P, Z = load_buffer(BUFFER_DIR)
    print("Raw shapes:", X.shape, P.shape, Z.shape)

    # Ensure channels-last (N, 8, 8, 12). Your data is channels-first (N, 12, 8, 8)
    assert X.ndim == 4 and X.shape[1] == 12 and X.shape[2:] == (8, 8), \
        f"Expected X as (N,12,8,8), got {X.shape}"
    X = np.moveaxis(X, 1, -1)  # -> (N, 8, 8, 12)
    print("Transposed X shape:", X.shape)

    # Build model for 12 input channels
    cfg = PVConfig(in_channels=12) if "in_channels" in PVConfig.__init__.__code__.co_varnames else PVConfig()
    model = make_policy_value_net(cfg)

    # Work with either named outputs ("policy","value") or positional outputs
    out_names = [t.name.split(":")[0] for t in model.outputs]
    norm = [name.split("/")[-1].lower() for name in out_names]
    have_named = ("policy" in norm) and ("value" in norm)

    if have_named:
        policy_name = out_names[norm.index("policy")]
        value_name  = out_names[norm.index("value")]
        targets = {policy_name: P, value_name: Z}
        losses  = {
            policy_name: tf.keras.losses.CategoricalCrossentropy(from_logits=False),
            value_name:  tf.keras.losses.MeanSquaredError(),
        }
        metrics = {policy_name: "accuracy", value_name: "mse"}
    else:
        # assume outputs = [policy, value]
        targets = [P, Z]
        losses  = [
            tf.keras.losses.CategoricalCrossentropy(from_logits=False),
            tf.keras.losses.MeanSquaredError(),
        ]
        metrics = ["accuracy", "mse"]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=losses,
        metrics=metrics,
    )

    model.fit(
        X, targets,
        batch_size=64,
        epochs=5,
        validation_split=0.1,
        verbose=1,
    )

    out = CKPT_DIR / "pv_latest.keras"
    model.save(out)
    print("Saved model →", out)

if __name__ == "__main__":
    main()