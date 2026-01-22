import chess

INF = 10**9

# -----------------------------
# Material values
# -----------------------------
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0
}

# -----------------------------
# Piece-Square Tables (White)
# -----------------------------
PAWN_PST = [
     0,0,0,0,0,0,0,0,
    50,50,50,50,50,50,50,50,
    10,10,20,30,30,20,10,10,
     5,5,10,25,25,10,5,5,
     0,0,0,20,20,0,0,0,
     5,-5,-10,0,0,-10,-5,5,
     5,10,10,-20,-20,10,10,5,
     0,0,0,0,0,0,0,0
]

KNIGHT_PST = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,0,0,0,0,-20,-40,
    -30,0,10,15,15,10,0,-30,
    -30,5,15,20,20,15,5,-30,
    -30,0,15,20,20,15,0,-30,
    -30,5,10,15,15,10,5,-30,
    -40,-20,0,5,5,0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50
]

BISHOP_PST = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,0,0,0,0,0,0,-10,
    -10,0,5,10,10,5,0,-10,
    -10,5,5,10,10,5,5,-10,
    -10,0,10,10,10,10,0,-10,
    -10,10,10,10,10,10,10,-10,
    -10,5,0,0,0,0,5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20
]

ROOK_PST = [
     0,0,0,0,0,0,0,0,
     5,10,10,10,10,10,10,5,
    -5,0,0,0,0,0,0,-5,
    -5,0,0,0,0,0,0,-5,
    -5,0,0,0,0,0,0,-5,
    -5,0,0,0,0,0,0,-5,
    -5,0,0,0,0,0,0,-5,
     0,0,0,5,5,0,0,0
]

QUEEN_PST = [
    -20,-10,-10,-5,-5,-10,-10,-20,
    -10,0,0,0,0,0,0,-10,
    -10,0,5,5,5,5,0,-10,
     -5,0,5,5,5,5,0,-5,
      0,0,5,5,5,5,0,-5,
    -10,5,5,5,5,5,0,-10,
    -10,0,5,0,0,0,0,-10,
    -20,-10,-10,-5,-5,-10,-10,-20
]

KING_MID_PST = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20,20,0,0,0,0,20,20,
     20,30,10,0,0,10,30,20
]

KING_END_PST = [
    -50,-40,-30,-20,-20,-30,-40,-50,
    -30,-20,-10,0,0,-10,-20,-30,
    -30,-10,20,30,30,20,-10,-30,
    -30,-10,30,40,40,30,-10,-30,
    -30,-10,30,40,40,30,-10,-30,
    -30,-10,20,30,30,20,-10,-30,
    -30,-30,0,0,0,0,-30,-30,
    -50,-30,-30,-30,-30,-30,-30,-50
]

PST = {
    chess.PAWN: PAWN_PST,
    chess.KNIGHT: KNIGHT_PST,
    chess.BISHOP: BISHOP_PST,
    chess.ROOK: ROOK_PST,
    chess.QUEEN: QUEEN_PST
}

# -----------------------------
# Helpers
# -----------------------------
def mirror(sq):
    return chess.square_mirror(sq)

# -----------------------------
# Evaluation
# -----------------------------
def evaluate(board: chess.Board):
    if board.is_checkmate():
        return -INF if board.turn == chess.WHITE else INF
    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    score = 0

    # -----------------------------
    # Material + PST
    # -----------------------------
    for piece_type in PIECE_VALUES:
        for sq in board.pieces(piece_type, chess.WHITE):
            score += PIECE_VALUES[piece_type]
            if piece_type in PST:
                score += PST[piece_type][sq]

        for sq in board.pieces(piece_type, chess.BLACK):
            score -= PIECE_VALUES[piece_type]
            if piece_type in PST:
                score -= PST[piece_type][mirror(sq)]

    # -----------------------------
    # Game phase (for king)
    # -----------------------------
    phase = (
        len(board.pieces(chess.QUEEN, True)) + len(board.pieces(chess.QUEEN, False)) +
        len(board.pieces(chess.ROOK, True)) + len(board.pieces(chess.ROOK, False))
    )

    # -----------------------------
    # King PST interpolation
    # -----------------------------
    for sq in board.pieces(chess.KING, chess.WHITE):
        mg = KING_MID_PST[sq]
        eg = KING_END_PST[sq]
        score += (mg * phase + eg * (16 - phase)) // 16

    for sq in board.pieces(chess.KING, chess.BLACK):
        sq2 = mirror(sq)
        mg = KING_MID_PST[sq2]
        eg = KING_END_PST[sq2]
        score -= (mg * phase + eg * (16 - phase)) // 16

    # -----------------------------
    # Bishop pair
    # -----------------------------
    if len(board.pieces(chess.BISHOP, chess.WHITE)) >= 2:
        score += 30
    if len(board.pieces(chess.BISHOP, chess.BLACK)) >= 2:
        score -= 30

    # -----------------------------
    # Pawn structure
    # -----------------------------
    score += pawn_structure(board, chess.WHITE)
    score -= pawn_structure(board, chess.BLACK)

    # -----------------------------
    # Mobility
    # -----------------------------
    score += mobility(board, chess.WHITE)
    score -= mobility(board, chess.BLACK)

    # -----------------------------
    # King attack
    # -----------------------------
    score += king_attack(board, chess.WHITE)
    score -= king_attack(board, chess.BLACK)

    return score if board.turn == chess.WHITE else -score

# -----------------------------
# Pawn Structure
# -----------------------------
def pawn_structure(board, color):
    score = 0
    pawns = board.pieces(chess.PAWN, color)
    enemy_pawns = board.pieces(chess.PAWN, not color)

    files = {}
    for sq in pawns:
        f = chess.square_file(sq)
        files[f] = files.get(f, 0) + 1

    for sq in pawns:
        f = chess.square_file(sq)
        r = chess.square_rank(sq)

        # Doubled
        if files[f] > 1:
            score -= 15

        # Isolated
        if (f - 1 not in files) and (f + 1 not in files):
            score -= 10

        # Passed
        passed = True
        for esq in enemy_pawns:
            ef = chess.square_file(esq)
            er = chess.square_rank(esq)
            if abs(ef - f) <= 1:
                if color == chess.WHITE and er > r:
                    passed = False
                if color == chess.BLACK and er < r:
                    passed = False
        if passed:
            bonus = 20 + (r * 10 if color == chess.WHITE else (7 - r) * 10)
            score += bonus

    return score

# -----------------------------
# Mobility
# -----------------------------
MOBILITY_WEIGHT = {
    chess.KNIGHT: 4,
    chess.BISHOP: 4,
    chess.ROOK: 2,
    chess.QUEEN: 1
}

def mobility(board, color):
    score = 0
    for pt, w in MOBILITY_WEIGHT.items():
        for sq in board.pieces(pt, color):
            score += len(board.attacks(sq)) * w   # ✅
    return score


# -----------------------------
# King Attack
# -----------------------------
def king_attack(board, color):
    score = 0
    enemy_king = board.king(not color)
    if enemy_king is None:
        return 0

    zone = chess.SquareSet(chess.BB_KING_ATTACKS[enemy_king])

    attackers = 0
    for pt in [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]:
        for sq in board.pieces(pt, color):
            if board.attacks(sq) & zone:
                attackers += 1

    score += attackers * 15
    return score
