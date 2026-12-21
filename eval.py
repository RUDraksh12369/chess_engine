"""Fast, deterministic tapered evaluation. Scores are side-to-move relative."""
import chess

INF = 10**9
MATE = 100_000
MG = {chess.PAWN:100,chess.KNIGHT:320,chess.BISHOP:335,chess.ROOK:500,chess.QUEEN:900,chess.KING:0}
EG = {chess.PAWN:120,chess.KNIGHT:305,chess.BISHOP:325,chess.ROOK:515,chess.QUEEN:900,chess.KING:0}
PHASE_W = {chess.KNIGHT:1,chess.BISHOP:1,chess.ROOK:2,chess.QUEEN:4}
MAX_PHASE=24

def _center(sq):
    f,r=chess.square_file(sq),chess.square_rank(sq)
    return 7-(abs(2*f-7)+abs(2*r-7))//2

def _relative_rank(sq,color):
    r=chess.square_rank(sq)
    return r if color==chess.WHITE else 7-r

def _pawn_score(board,color):
    pawns=board.pieces(chess.PAWN,color); enemy=board.pieces(chess.PAWN,not color)
    files=[0]*8
    for s in pawns: files[chess.square_file(s)]+=1
    score=0
    for s in pawns:
        f=chess.square_file(s); rr=_relative_rank(s,color)
        if files[f]>1 and not any(chess.square_file(other)==f and _relative_rank(other,color)<rr for other in pawns): score-=12*(files[f]-1)
        if (f==0 or files[f-1]==0) and (f==7 or files[f+1]==0): score-=10
        blockers=[e for e in enemy if abs(chess.square_file(e)-f)<=1 and ((chess.square_rank(e)>chess.square_rank(s)) if color==chess.WHITE else (chess.square_rank(e)<chess.square_rank(s)))]
        if not blockers:
            score += 12+rr*rr*5
            support=any(abs(chess.square_file(p)-f)==1 and _relative_rank(p,color)>=rr-1 for p in pawns if p!=s)
            if support: score+=8
        elif rr<5:
            advance=chess.square(f,chess.square_rank(s)+(1 if color==chess.WHITE else -1))
            enemy_controls=any(chess.square_file(e) in (f-1,f+1) and abs(chess.square_rank(e)-chess.square_rank(advance))==1 for e in enemy)
            friendly_support=any(abs(chess.square_file(p)-f)==1 and _relative_rank(p,color)<=rr for p in pawns if p!=s)
            if enemy_controls and not friendly_support: score-=8
    return score

def _phase(board):
    return min(MAX_PHASE,sum(len(board.pieces(pt,c))*w for pt,w in PHASE_W.items() for c in (chess.WHITE,chess.BLACK)))

def _bishop_pair_bonus(board,color):
    return 28 if len(board.pieces(chess.BISHOP,color))>=2 else 0

def _rook_activity(board,color):
    score=0
    for sq in board.pieces(chess.ROOK,color):
        f=chess.square_file(sq)
        own=any(chess.square_file(p)==f for p in board.pieces(chess.PAWN,color))
        enemy=any(chess.square_file(p)==f for p in board.pieces(chess.PAWN,not color))
        if not own: score+=12 if not enemy else 10
        if _relative_rank(sq,color)==6: score+=18
    return score

def _king_safety(board,color,phase):
    king=board.king(color)
    if king is None:return 0
    own_rel=_relative_rank(king,color)
    center=_center(king)*4*(MAX_PHASE-phase)//MAX_PHASE
    shield=0
    for pawn in board.pieces(chess.PAWN,color):
        distance=_relative_rank(pawn,color)-own_rel
        if abs(chess.square_file(pawn)-chess.square_file(king))<=1 and distance in (1,2): shield+=8
    open_file_penalty=0
    for f in range(max(0,chess.square_file(king)-1),min(7,chess.square_file(king)+1)+1):
        if any(chess.square_file(p)==f for p in board.pieces(chess.PAWN,color)):continue
        has_enemy=any(chess.square_file(p)==f for p in board.pieces(chess.PAWN,not color))
        open_file_penalty += 4 if has_enemy else 8
    zone=chess.SquareSet(chess.BB_KING_ATTACKS[king])
    attackers=sum(1 for pt in (chess.KNIGHT,chess.BISHOP,chess.ROOK,chess.QUEEN)
        for sq in board.pieces(pt,not color) if board.attacks(sq)&zone)
    return center+((shield-open_file_penalty-attackers*10)*phase)//MAX_PHASE

def _side_score(board,color,phase):
    score=0
    for pt in (chess.PAWN,chess.KNIGHT,chess.BISHOP,chess.ROOK,chess.QUEEN):
        for sq in board.pieces(pt,color):
            rr=_relative_rank(sq,color); center=_center(sq)
            mg=MG[pt]+(center*4 if pt in (chess.KNIGHT,chess.BISHOP) else rr*2 if pt==chess.PAWN else 0)
            eg=EG[pt]+(center*3 if pt in (chess.KNIGHT,chess.BISHOP,chess.KING) else rr*5 if pt==chess.PAWN else 0)
            score+=(mg*phase+eg*(MAX_PHASE-phase))//MAX_PHASE
    score+=_bishop_pair_bonus(board,color)
    score+=_pawn_score(board,color)
    for sq in board.pieces(chess.KNIGHT,color): score+=len(board.attacks(sq))*3
    for sq in board.pieces(chess.BISHOP,color): score+=len(board.attacks(sq))*2
    score+=_rook_activity(board,color)
    score+=_king_safety(board,color,phase)
    return score

def evaluate(board):
    if board.is_checkmate(): return -MATE
    if board.is_stalemate() or board.is_insufficient_material(): return 0
    if board.halfmove_clock>=150 or (board.halfmove_clock>=16 and board.is_fivefold_repetition()): return 0
    if board.halfmove_clock>=99 and board.can_claim_fifty_moves(): return 0
    if board.halfmove_clock>=7 and board.can_claim_threefold_repetition(): return 0
    # The optional checkpoint participates in search when available. Import
    # lazily so classical-only installations do not require PyTorch.
    try:
        from neural import try_evaluate
        neural_score=try_evaluate(board)
        if neural_score is not None: return neural_score
    except ImportError:
        pass
    phase=_phase(board)
    absolute=_side_score(board,chess.WHITE,phase)-_side_score(board,chess.BLACK,phase)
    return absolute if board.turn==chess.WHITE else -absolute
