#!/usr/bin/env python
# Estimate per-bot Elo from a PGN using a Bradley–Terry (Elo) MLE.
# Usage: python scripts/estimate_elo.py data/matches/local_bots.pgn

import sys, math, collections
from pathlib import Path
import chess.pgn

# ---------- load results ----------
pgn_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/matches/local_bots.pgn")
pairs = []  # (white, black, score_for_white: 1,0.5,0)

with open(pgn_path, "r", encoding="utf-8") as f:
    while True:
        game = chess.pgn.read_game(f)
        if game is None:
            break
        w = game.headers.get("White", "").strip()
        b = game.headers.get("Black", "").strip()
        res = game.headers.get("Result", "*").strip()
        if not w or not b or res not in ("1-0", "0-1", "1/2-1/2"):
            continue
        s = 1.0 if res == "1-0" else 0.0 if res == "0-1" else 0.5
        pairs.append((w, b, s))

if not pairs:
    print("No games found in PGN.")
    sys.exit(1)

# ---------- Elo model ----------
players = sorted(set([w for w,_,_ in pairs] + [b for _,b,_ in pairs]))
idx = {p:i for i,p in enumerate(players)}
R = [1000.0]*len(players)  # start at 1000 Elo each

def expected_score(Ra, Rb):
    return 1.0 / (1.0 + 10.0 ** ((Rb - Ra)/400.0))

# Fix one player to 1000 to pin the scale (avoid drift)
anchor = "Random" 

# ---------- optimize (simple gradient steps) ----------
for it in range(800):  # iterations
    grad = [0.0]*len(players)
    ll = 0.0
    for w, b, s in pairs:
        i, j = idx[w], idx[b]
        pw = expected_score(R[i], R[j])
        # log-likelihood (not used directly, but nice to monitor)
        ll += s*math.log(pw + 1e-12) + (1-s)*math.log(1-pw + 1e-12)
        # gradient wrt Ra and Rb (scale factor ~ ln(10)/400)
        k = math.log(10)/400.0
        grad[i] += k*(s - pw)
        grad[j] += -k*(s - pw)

    # project: keep anchor fixed at 1000
    ai = idx[anchor]
    grad[ai] = 0.0

    # step
    eta = 800.0  # step size multiplier (tuned)
    for u in range(len(players)):
        if u == ai: 
            continue
        R[u] += eta*grad[u]

# normalize around 1000 mean (optional)
mu = sum(R)/len(R)
shift = 1000.0 - mu
R = [r+shift for r in R]

# ---------- print table ----------
rows = sorted([(players[i], R[i]) for i in range(len(players))], key=lambda x: -x[1])
print("\nEstimated Elo (relative, anchor ~1000):")
for name, rating in rows:
    print(f"{name:12s}  {rating:7.1f}")