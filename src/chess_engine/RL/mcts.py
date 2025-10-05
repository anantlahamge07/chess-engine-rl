import chess
import numpy as np
import tensorflow as tf
from chess_engine.SL.encoding import encode_board, move_to_index
from chess_engine.RL.model import PVConfig


class MCTSNode:
    def __init__(self, state: chess.Board, parent = None, prior: float = 0.0):
        self.state = state
        self.parent = parent
        self.children = {}

        # MCTS statistics
        self.N = 0
        self.W = 0.0
        self.P = prior
        self.Q = 0.0
        

    def is_expanded(self):
            return len(self.children) > 0
        
    def expand(self, policy_probs: dict):

            for move, prob in policy_probs.items():

                if move not in self.children:
                    next_state = self.state.copy()
                    next_state.push(move)
                    child = MCTSNode(state = next_state, parent = self, prior = prob)
                    self.children[move] = child

    def backup(self,value: float):
            self.N += 1
            self.W += value
            self.Q = self.W/self.N

            if self.parent:
                self.parent.backup(-value)

    def best_child(self, c_puct: float = 1.0):
            best_score, best_move, best_node = -float('inf'), None, None
            for move, child in self.children.items():
                # UCT score
                U = (child.Q + c_puct * child.P * ((self.N**0.5)/(1 + child.N)))
                if U > best_score:
                    best_score = U
                    best_move = move
                    best_node = child
            return best_move, best_node
        

class MCTS:

    def __init__(self, model, n_simulations: int = 400, c_puct: float = 1.0, dirichlet_eps = 0.25):
        self.model = model
        self.n_simulations = n_simulations
        self.c_puct = c_puct
        self.dirichlet_eps = dirichlet_eps




    def run(self, board: chess.Board):
        # Initialize the root node
        root = MCTSNode(state=board.copy(), prior = 1.0)
        
        
        # expand root using NN
        priors, value = self.evaluate_with_net(root)
        eps = getattr(self, "dirichlet_eps", 0.25)   # put defaults in __init__
        alpha = getattr(self, "dirichlet_alpha", 0.3)
        moves = list(priors.keys())
        if moves:
           noise = np.random.dirichlet([alpha] * len(moves))
           for m, n in zip(moves, noise):
                priors[m] = (1 - eps) * priors[m] + eps * n

        root.expand(priors)
        root.backup(value)

        # Run simulations
        for _ in range(self.n_simulations):
            board_copy = board.copy()
            self.simulate(root, board_copy)

        # 4. Collect visit counts
        move_visits = {move: child.N for move, child in root.children.items()}

        # 5. Choose the move with the most visits (or sample proportional to visits)
        best_move = max(move_visits, key=move_visits.get)
        return best_move, move_visits
            
        


        


        





    def simulate(self, root: MCTSNode, board: chess.Board):
        node = root
        path = []  # To store the path for backpropagation( parent_node, chosen_move, child_node)

        # Selection walk down the tree while nodes are expanded and not terminal
        while node.is_expanded() and not board.is_game_over():
            move, child = node.best_child(self.c_puct)
            if move is None or child is None:
                break
            path.append((node, move, child))
            board.push(move)
            node = child

        # Evaluate the leaf node using the neural network and then expansion using the prior probabilities
        if board.is_game_over():
            if board.is_checkmate():
                v = -1.0  # Loss for the current player
            else:
                v = 0.0  # # stalemate, 50-move, repetition, insufficient material, etc
        else:
            # leaf node evaluation
            priors, v = self.evaluate_with_net(node)
            # Expand the leaf node
            node.expand(priors)

        # Backpropagation of the value up the tree to the root node flipping the sign at each step    
        # v is from the perspective of the current player at the leaf node
        for parent, move, child in reversed(path):
            child.backup(v)
            v = -v  # Switch perspective for the parent node

        for _ in range(len(path)):
            board.pop()  # Undo the moves to restore the original board state

    def evaluate_with_net(self, node: MCTSNode):
        #  1. encode the board state using the model's encoder
        
        encoded = encode_board(node.state) 

        # 2. expand dimensions to add batch size
        x = PVConfig.to_channels_last(encoded)  # convert to (8,8,12) channels-last
        x = np.expand_dims(x, axis=0)  

        # 3. forward pass through the model to get policy and value
        policy_logits, value = self.model(x, training=False)

        # 4. convert logits to probabilities using softmax
        policy_probs = tf.nn.softmax(policy_logits[0]).numpy()

        # 5. map the policy probabilities to legal moves
        move_probs = {}
        for move in node.state.legal_moves:
            move_index = move_to_index(move)  # Convert move to an index based on your encoding scheme
            move_probs[move] = policy_probs[move_index]

        # 6. return the scalar value
        return move_probs, float(value.numpy().squeeze())
    











 







        