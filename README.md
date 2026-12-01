# chess-engine-rl

A Python chess engine that starts from classic search (minimax, alpha-beta) and is growing toward an **AlphaZero-style reinforcement-learning engine**: a policy-value network trained by self-play and guided by Monte Carlo Tree Search (MCTS).

The repo also includes tools to pit the bots against each other and against Stockfish, estimate Elo from the results, and expose the engines over **UCI** so they can run in GUIs or on Lichess.

> ℹ️ **Project status:** no longer actively developed. The classic engines are playable. The RL pipeline (self-play → replay buffer → training → arena) is built, but the network was only trained briefly.

---

## Features

**Classic engines**
- `RandomBot`: plays a random legal move
- `GreedyBot`: 1-ply material greedy
- `BetterBot`: minimax with material evaluation
- `AlphaBetaBot`: alpha-beta pruning with captures-first move ordering (a quiescence search is implemented but not wired in yet)

**Reinforcement learning (AlphaZero-style)**
- **Board encoding:** 12 × 8 × 8 piece planes (6 piece types × 2 colours)
- **Move encoding:** 4096 classes (`from_square * 64 + to_square`)
- **Policy-value network** (TensorFlow/Keras): 3 conv blocks (64 → 128 → 256) with BatchNorm, a policy head (4096 logits) and a value head (`tanh`)
- **MCTS** with PUCT selection and Dirichlet noise at the root
- **Self-play** with temperature-based move sampling; targets are root visit counts (π) and game outcome (z)
- **Replay buffer** stored as compressed `.npz` files
- **Arena gating:** a new network replaces the current best only if it scores ≥ 55 %

**Evaluation and integration**
- Round-robin tournaments between local bots, saved as PGN
- Matches against a weakened Stockfish
- Elo estimation from PGN results (Bradley–Terry / Elo maximum likelihood, anchored on `Random`)
- UCI wrappers for the alpha-beta engine and the RL engine
- `lichess-bot` integration for playing online

---

## Project structure

```
chess-engine-rl/
├── src/chess_engine/
│   ├── eval/          # material evaluation
│   ├── search/        # minimax, alpha-beta, quiescence
│   ├── policy/        # bots: random, greedy, minimax, alpha-beta, RL
│   ├── RL/            # encoding, model, MCTS, self-play, replay buffer, arena
│   ├── SL/            # supervised-learning utilities (PGN → training samples)
│   └── play/          # command-line game against a bot
├── scripts/
│   ├── run_cli.py             # play against the engine in the terminal
│   ├── selfplay_once.py       # generate self-play games into the buffer
│   ├── train_once.py          # train the PV net on the buffer
│   ├── train_pipeline.py      # loop: self-play → train → raise MCTS sims
│   ├── match_local_bots.py    # round-robin between local bots
│   ├── match_vs_stockfish.py  # play against weakened Stockfish
│   ├── estimate_elo.py        # Elo estimation from a PGN
│   ├── uci_engine.py          # UCI wrapper (alpha-beta)
│   └── uci_rl_engine.py       # UCI wrapper (MCTS + PV net)
├── lichess-bot/       # lichess-bot integration (submodule)
└── tests/
```

---

## Installation

Requires **Python 3.10+**.

```bash
git clone --recurse-submodules https://github.com/anantlahamge07/chess-engine-rl.git
cd chess-engine-rl

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install python-chess numpy tensorflow
```

Optional: install [Stockfish](https://stockfishchess.org/download/) for `match_vs_stockfish.py`, then set `STOCKFISH_PATH` in that script (default: `/opt/homebrew/bin/stockfish`).

---

## Usage

### Play against the engine

```bash
python scripts/run_cli.py
```

Enter moves in UCI format (e.g. `e2e4`); type `exit` to quit.

### Train the RL engine

```bash
# 1. Generate self-play games into src/chess_engine/RL/buffer/
python scripts/selfplay_once.py

# 2. Train the policy-value network → src/chess_engine/RL/checkpoints/pv_latest.keras
python scripts/train_once.py

# Or run the full loop (self-play → train, increasing MCTS sims each cycle)
python scripts/train_pipeline.py

# 3. Gate the new model against the current best
python src/chess_engine/RL/arena.py
```

Hyperparameters (MCTS simulations, `c_puct`, temperature, Dirichlet noise, buffer size, etc.) are in `src/chess_engine/RL/config.py`.

### Evaluate

```bash
# Round-robin between all local bots → data/matches/local_bots.pgn
python scripts/match_local_bots.py

# Estimate Elo from the results
python scripts/estimate_elo.py data/matches/local_bots.pgn

# Play against a weakened Stockfish
python scripts/match_vs_stockfish.py
```

### Use as a UCI engine

Point any UCI-compatible GUI (Cute Chess, Arena, BanksiaGUI, …) at one of these:

```bash
python scripts/uci_engine.py       # alpha-beta, option: Depth
python scripts/uci_rl_engine.py    # MCTS + network, options: Sims, Temperature
```

### Play on Lichess

1. Create a Lichess **bot account** and an API token.
2. Copy the example config in `lichess-bot/` to `config.yml`, add your token, and set the engine command to one of the UCI scripts above.
3. Start `lichess-bot` as described in its own README.

`config.yml` is git-ignored so your token is never committed.

---

## How the RL part works

```
          ┌──────────────┐   (state, π, z)   ┌──────────────┐
          │  Self-play   │ ────────────────▶ │ Replay buffer│
          │ (MCTS + net) │                   │   (.npz)     │
          └──────▲───────┘                   └──────┬───────┘
                 │                                  │
       best net  │                                  ▼
          ┌──────┴───────┐   ≥ 55 % score    ┌──────────────┐
          │    Arena     │ ◀──────────────── │   Training   │
          │ (new vs best)│                   │ policy+value │
          └──────────────┘                   └──────────────┘
```

1. **Self-play:** for each move, MCTS runs N simulations guided by the network's policy priors and value estimates. The root visit distribution becomes the policy target π.
2. **Outcome labelling:** when the game ends, every stored position gets the result z ∈ {+1, 0, −1} from the side-to-move's point of view.
3. **Training:** the network minimises cross-entropy (policy vs π) plus mean squared error (value vs z), with L2 regularisation.
4. **Gating:** the newly trained network plays the current best; it is promoted only if it scores at least 55 %.

---

## Acknowledgements

- [python-chess](https://python-chess.readthedocs.io/) for board representation and move generation
- [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot) for the Lichess bridge
- Silver et al., *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm* (AlphaZero), 2017
