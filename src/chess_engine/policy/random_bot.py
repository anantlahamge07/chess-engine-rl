import random

def random_bot(board):
    legal_moves = list(board.legal_moves)
    return random.choice(legal_moves) 

