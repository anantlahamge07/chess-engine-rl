import chess
from chess_engine.eval.material import score_material



def alphabeta(node, depth, alpha, beta, is_maximizing):
        
        
        if node.is_checkmate():
            mate_val = 99999
            return (-mate_val if is_maximizing else mate_val), None
        if depth == 0:
            return score_material(node), None
        
        if node.is_stalemate() or node.is_insufficient_material():
            return 0, None
        best_move = None

        

        if is_maximizing:
              best_value = -float("inf")
              best_move = None
              moves = list(node.legal_moves)
              moves.sort(key=lambda m: node.is_capture(m), reverse=True)  # captures first
              for move in moves:
                    node.push(move)
                    val, _ = alphabeta(node, depth - 1, alpha, beta, False)
                    node.pop()
                    if val > best_value:
                            best_value = val
                            best_move = move
                    alpha = max(alpha, best_value)
                    if alpha >= beta:  # beta cut-off
                        break
              return best_value, best_move
        
        else:
                best_value = float("inf")
                best_move = None
                for move in node.legal_moves:
                        node.push(move)
                        val, _ = alphabeta(node, depth - 1, alpha, beta, True)
                        node.pop()
                        if val < best_value:
                                best_value = val
                                best_move = move
                        beta = min(beta, best_value)
                        if beta <= alpha:  # alpha cut-off
                            break
                return best_value, best_move    
        

                    
def quiesce(node: chess.Board, alpha: int, beta: int, color_sign: int) -> int:
    """
    Captures-only quiescence search.
    Returns a score from the perspective of the side to move at 'node'.
    color_sign: +1 if we’re maximizing (White to move), -1 if minimizing (Black to move).
    """
    # 1) Stand-pat static eval
    stand_pat = color_sign * score_material(node)

    # 2) Fail-high / improve alpha
    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat

    # 3) Search only captures
    for move in node.legal_moves:
        if not node.is_capture(move):
            continue
        node.push(move)
        # Flip window and perspective (negamax)
        score = -quiesce(node, -beta, -alpha, -color_sign)
        node.pop()

        if score >= beta:
            return beta
        if score > alpha:
            alpha = score

    return alpha