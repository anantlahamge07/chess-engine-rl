import chess
#from chess_engine.policy.greedy_bot import  greedy_bot
from chess_engine.policy.better_bot import better_bot
#from chess_engine.policy.random_bot import random_bot


def play_game():
    board = chess.Board()
    while not board.is_game_over():
        print(board, "\n")
        user = input("Enter your move: ")
        if user == "exit":
            break
        try:
            move = chess.Move.from_uci(user)
            if move in board.legal_moves:
                board.push(move)
            else:
                print("Illegal move. Try again.")
                continue
        except ValueError:
            print("Invalid move format. Use UCI format (e.g., e2e4).")
            continue
        if board.is_game_over():
            break

        bot_move = better_bot(board)
        board.push(bot_move)
        print(f"Bot plays: {bot_move}\n")
    
    print("Game over:", board.result())


