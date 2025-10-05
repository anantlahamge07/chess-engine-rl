import chess
from chess_engine.RL.mcts import MCTS

# this assumes you already loaded a trained model somewhere
# (you can later plug in your TensorFlow model here)
from chess_engine.RL.model import make_policy_value_net, PVConfig

# Example: load a fresh untrained model for now
config = PVConfig()
model = make_policy_value_net(config)
mcts = MCTS(model, n_simulations=100)   # you can adjust n_simulations

def rl_bot(board: chess.Board) -> chess.Move | None:
    """
    Choose a move for the given board using MCTS guided by NN.
    """
    best_move, _ = mcts.run(board)
    return best_move