import chess
import chess.polyglot
from eval import evaluate, INF

# -----------------------------
# Static Exchange Evaluation (SEE)
# -----------------------------

PIECE_SEE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000
}

def see(board, move):
    """
    Returns estimated material gain/loss of a capture sequence on move.to_square
    Positive = good capture
    Negative = bad capture
    """
    if not board.is_capture(move):
        return 0

    to_sq = move.to_square

    # List of attackers and defenders
    attackers = {
        chess.WHITE: list(board.attackers(chess.WHITE, to_sq)),
        chess.BLACK: list(board.attackers(chess.BLACK, to_sq))
    }

    # Remove the moving piece from attackers list
    if move.from_square in attackers[board.turn]:
        attackers[board.turn].remove(move.from_square)

    # Value of captured piece
    captured = board.piece_at(to_sq)
    if captured is None:
        return 0

    gain = []
    side = board.turn

    gain.append(PIECE_SEE_VALUES[captured.piece_type])

    # Value of the capturing piece
    piece = board.piece_at(move.from_square)
    if piece is None:
        return 0

    # Simulate exchange
    occ = board.occupied

    def least_valuable(att_list, color):
        if not att_list:
            return None
        best_sq = None
        best_val = 10**9
        for sq in att_list:
            p = board.piece_at(sq)
            if p:
                v = PIECE_SEE_VALUES[p.piece_type]
                if v < best_val:
                    best_val = v
                    best_sq = sq
        return best_sq

    d = 0
    while True:
        d += 1
        side = not side

        from_sq = least_valuable(attackers[side], side)
        if from_sq is None:
            break

        p = board.piece_at(from_sq)
        if p is None:
            break

        gain.append(PIECE_SEE_VALUES[p.piece_type] - gain[d-1])

        if max(-gain[d-1], gain[d]) < 0:
            break

        attackers[side].remove(from_sq)

    # Negamax backprop
    for i in range(len(gain)-2, -1, -1):
        gain[i] = max(gain[i], -gain[i+1])

    return gain[0]

# -----------------------------
# Transposition Table
# -----------------------------

TT = {}  # key -> (depth, flag, score, best_move)

EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2

# -----------------------------
# Killer & History Heuristics
# -----------------------------

MAX_PLY = 64
killer_moves = [[None, None] for _ in range(MAX_PLY)]
history_heuristic = {}

NULL_MOVE_REDUCTION = 2
NULL_MOVE_MIN_DEPTH = 3


# -----------------------------
# Search Parameters
# -----------------------------

CHECK_EXTENSION = 0  # keep 0 for now (we will re-add safely later)

# -----------------------------
# Quiescence Search
# -----------------------------

def quiescence(board, alpha, beta):
    stand_pat = evaluate(board)

    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat

    # First: try checks (very forcing)
    for move in board.legal_moves:
        if board.gives_check(move):
            board.push(move)
            score = -quiescence(board, -beta, -alpha)
            board.pop()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

    # Then: try only GOOD captures
    for move in board.legal_moves:
        if board.is_capture(move) and see(board, move) >= 0:

            victim = board.piece_at(move.to_square)
            attacker = board.piece_at(move.from_square)

            if victim is None or attacker is None:
                continue

            # Simple material test: don't search losing captures
            # If attacker is much more valuable than victim, skip
            if attacker.piece_type > victim.piece_type + 1:
                continue

            board.push(move)
            score = -quiescence(board, -beta, -alpha)
            board.pop()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

    return alpha


# -----------------------------
# Move Ordering
# -----------------------------

def score_move(board, move, tt_move, ply):
    score = 0

    # 1. Transposition table move first
    if tt_move is not None and move == tt_move:
        return 10_000_000

    # 2. Captures (use SEE instead of MVV-LVA)
    if board.is_capture(move):
        see_score = see(board, move)

        # Winning captures first, losing captures last
        # Add big constant so captures still beat quiet moves
        return 1_000_000 + see_score

    # 3. Killer moves (quiet tactical refutations)
    if ply < MAX_PLY:
        if move == killer_moves[ply][0]:
            return 900_000
        if move == killer_moves[ply][1]:
            return 800_000

    # 4. History heuristic (quiet moves)
    return history_heuristic.get((board.turn, move.from_square, move.to_square), 0)


def should_extend_check(board, depth):
    # Only extend in critical situations
    if not board.is_check():
        return False

    # If we are already near horizon, extension is useful
    if depth <= 2:
        return True

    # If very few legal moves, it's likely forced
    if board.legal_moves.count() <= 3:
        return True

    return False

# -----------------------------
# Alpha-Beta With TT
# -----------------------------

def alphabeta(board, depth, alpha, beta, ply):
    alpha_orig = alpha

    # -----------------------------
    # Conditional check extension
    # -----------------------------
    if board.is_check():
        if depth <= 2 or board.legal_moves.count() <= 3:
            depth += 1

    # -----------------------------
    # Transposition Table lookup
    # -----------------------------
    key = chess.polyglot.zobrist_hash(board)
    if key in TT:
        tt_depth, tt_flag, tt_score, tt_move = TT[key]
        if tt_depth >= depth:
            if tt_flag == EXACT:
                return tt_score
            elif tt_flag == LOWERBOUND:
                alpha = max(alpha, tt_score)
            elif tt_flag == UPPERBOUND:
                beta = min(beta, tt_score)
            if alpha >= beta:
                return tt_score
    else:
        tt_move = None

    # -----------------------------
    # Leaf
    # -----------------------------
    if depth == 0:
        return quiescence(board, alpha, beta)

    if board.is_game_over():
        return evaluate(board)

    # -----------------------------
    # Null Move Pruning (SAFE VERSION)
    # -----------------------------
    # Only try if:
    # - Not in check
    # - Depth is large enough
    # - Not in very low material (simple heuristic)
    if (
        depth >= NULL_MOVE_MIN_DEPTH and
        not board.is_check() and
        (board.occupied_co[chess.WHITE].bit_count() +
        board.occupied_co[chess.BLACK].bit_count()) > 6

    ):
        board.push(chess.Move.null())
        score = -alphabeta(board, depth - 1 - NULL_MOVE_REDUCTION, -beta, -beta + 1, ply + 1)
        board.pop()

        if score >= beta:
            return beta  # Fail-hard beta cutoff

    best_move = None

    # -----------------------------
    # Move ordering
    # -----------------------------
    moves = list(board.legal_moves)
    moves.sort(key=lambda m: score_move(board, m, tt_move, ply), reverse=True)

    # -----------------------------
    # Search
    # -----------------------------
    if board.turn == chess.WHITE:
        value = -INF

        for i, move in enumerate(moves):
            board.push(move)

            new_depth = depth - 1

            # -----------------------------
            # LMR: Late Move Reduction
            # -----------------------------
            if (
                i >= 3 and
                depth >= 3 and
                not board.is_check() and
                not board.is_capture(move) and
                move.promotion is None
            ):
                score = alphabeta(board, new_depth - 1, alpha, beta, ply + 1)
                if score > alpha:
                    score = alphabeta(board, new_depth, alpha, beta, ply + 1)
            else:
                score = alphabeta(board, new_depth, alpha, beta, ply + 1)

            board.pop()

            if score > value:
                value = score
                best_move = move

            if value > alpha:
                alpha = value

            if alpha >= beta:
                # Store killer move
                if not board.is_capture(move) and ply < MAX_PLY:
                    km = killer_moves[ply]
                    if move != km[0]:
                        km[1] = km[0]
                        km[0] = move

                # Update history
                key_h = (board.turn, move.from_square, move.to_square)
                history_heuristic[key_h] = history_heuristic.get(key_h, 0) + depth * depth
                break

    else:
        value = INF

        for i, move in enumerate(moves):
            board.push(move)

            new_depth = depth - 1

            # -----------------------------
            # LMR
            # -----------------------------
            if (
                i >= 3 and
                depth >= 3 and
                not board.is_check() and
                not board.is_capture(move) and
                move.promotion is None
            ):
                score = alphabeta(board, new_depth - 1, alpha, beta, ply + 1)
                if score < beta:
                    score = alphabeta(board, new_depth, alpha, beta, ply + 1)
            else:
                score = alphabeta(board, new_depth, alpha, beta, ply + 1)

            board.pop()

            if score < value:
                value = score
                best_move = move

            if value < beta:
                beta = value

            if beta <= alpha:
                # Store killer move
                if not board.is_capture(move) and ply < MAX_PLY:
                    km = killer_moves[ply]
                    if move != km[0]:
                        km[1] = km[0]
                        km[0] = move

                # Update history
                key_h = (board.turn, move.from_square, move.to_square)
                history_heuristic[key_h] = history_heuristic.get(key_h, 0) + depth * depth
                break

    # -----------------------------
    # Store in TT
    # -----------------------------
    if value <= alpha_orig:
        flag = UPPERBOUND
    elif value >= beta:
        flag = LOWERBOUND
    else:
        flag = EXACT

    TT[key] = (depth, flag, value, best_move)

    return value


    # -----------------------------
    # Store in TT
    # -----------------------------
    if value <= alpha_orig:
        flag = UPPERBOUND
    elif value >= beta:
        flag = LOWERBOUND
    else:
        flag = EXACT

    TT[key] = (depth, flag, value, best_move)

    return value

# -----------------------------
# Root Search
# -----------------------------

def search_root(board, depth):
    best_move = None

    key = chess.polyglot.zobrist_hash(board)
    tt_move = TT[key][3] if key in TT else None

    moves = list(board.legal_moves)
    moves.sort(key=lambda m: score_move(board, m, tt_move, 0), reverse=True)

    if board.turn == chess.WHITE:
        best_score = -INF
        for move in moves:
            board.push(move)
            score = alphabeta(board, depth - 1, -INF, INF, 1)
            board.pop()

            if score > best_score:
                best_score = score
                best_move = move
    else:
        best_score = INF
        for move in moves:
            board.push(move)
            score = alphabeta(board, depth - 1, -INF, INF, 1)
            board.pop()

            if score < best_score:
                best_score = score
                best_move = move

    return best_move, best_score

# -----------------------------
# Iterative Deepening
# -----------------------------

def find_best_move(board, max_depth):
    TT.clear()  # clear TT each move for safety
    best_move = None

    for depth in range(1, max_depth + 1):
        move, score = search_root(board, depth)
        if move is not None:
            best_move = move

    return best_move
