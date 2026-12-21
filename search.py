"""Negamax alpha-beta search for the python-chess board model."""
from dataclasses import dataclass, field
from collections import OrderedDict
import time
import chess
import chess.polyglot
from eval import evaluate, INF

MATE = 100_000
MAX_PLY = 128
MATE_THRESHOLD = MATE - MAX_PLY
TT_MAX_SIZE = 200_000
EXACT, LOWERBOUND, UPPERBOUND = 0, 1, 2

@dataclass
class SearchStats:
    nodes: int = 0
    qnodes: int = 0
    tt_hits: int = 0
    beta_cutoffs: int = 0
    elapsed: float = 0.0
    search_elapsed: float = 0.0
    startup_elapsed: float = 0.0
    depth: int = 0
    pv: list = field(default_factory=list)

@dataclass
class TTEntry:
    depth: int
    flag: int
    score: int
    move: object
    age: int = 0

TT = OrderedDict()
_generation = 0
_killers = [[None, None] for _ in range(MAX_PLY)]
_history = {}
_stats = SearchStats()
_deadline = None
_stop = False
_stop_event = None

def score_to_tt(score, ply):
    if score >= MATE_THRESHOLD: return score + ply
    if score <= -MATE_THRESHOLD: return score - ply
    return score

def score_from_tt(score, ply):
    if score >= MATE_THRESHOLD: return score - ply
    if score <= -MATE_THRESHOLD: return score + ply
    return score

def clear_tt():
    global _generation
    TT.clear(); _generation += 1

def _probe_tt(key):
    entry=TT.get(key)
    if entry is not None:
        entry.age=_generation
        TT.move_to_end(key)
    return entry

def _store_tt(key, entry):
    """Keep deeper entries, prefer exact bounds at equal depth, and cap memory."""
    old=TT.get(key)
    if old is not None:
        if entry.depth < old.depth or (entry.depth == old.depth and old.flag == EXACT and entry.flag != EXACT):
            old.age=_generation
            TT.move_to_end(key)
            return
        TT[key]=entry
        TT.move_to_end(key)
        return
    TT[key]=entry
    while len(TT)>TT_MAX_SIZE:
        TT.popitem(last=False)

def _tt_key(board):
    # Polyglot omits the rule-50 clock; include it so equal piece positions at
    # different draw distances never share a score or move entry.
    return chess.polyglot.zobrist_hash(board),board.halfmove_clock

def _terminal(board, ply):
    if board.is_checkmate():
        return -MATE + ply
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    if board.halfmove_clock>=150 or (board.halfmove_clock>=16 and board.is_fivefold_repetition()):
        return 0
    if board.halfmove_clock>=99 and board.can_claim_fifty_moves():
        return 0
    # A threefold claim requires at least eight reversible plies (or a
    # prospective claim on ply seven); before that, this test cannot succeed.
    if board.halfmove_clock>=7 and board.can_claim_threefold_repetition():
        return 0
    return None

def see(board, move):
    """Static exchange evaluation using a local occupancy and x-ray updates.

    Illegal recaptures (including pinned attackers) are excluded by checking the
    small exchange position with python-chess after each candidate capture.
    The caller's board is never modified.
    """
    if not board.is_capture(move):
        return 0
    b = board.copy(stack=False)
    victim = b.piece_at(move.to_square)
    if b.is_en_passant(move):
        victim = chess.Piece(chess.PAWN, not b.turn)
    values = {chess.PAWN:100, chess.KNIGHT:320, chess.BISHOP:330, chess.ROOK:500, chess.QUEEN:900, chess.KING:20000}
    gain = [values[victim.piece_type] if victim else 0]
    if move.promotion:
        gain[0] += values[move.promotion] - values[chess.PAWN]
    target = move.to_square
    b.push(move)
    side = b.turn
    while len(gain) < 32:
        attackers = sorted(b.attackers(side, target), key=lambda s: values[b.piece_at(s).piece_type])
        chosen = None
        for sq in attackers:
            trial = b.copy(stack=False)
            mover=side
            trial.push(chess.Move(sq, target, promotion=chess.QUEEN if b.piece_at(sq).piece_type == chess.PAWN and chess.square_rank(target) in (0,7) else None))
            king=trial.king(mover)
            if king is None or not trial.is_attacked_by(not mover,king):
                chosen = sq
                break
        if chosen is None:
            break
        occupant = b.piece_at(target)
        gain.append(values[occupant.piece_type] - gain[-1])
        promo = chess.QUEEN if b.piece_at(chosen).piece_type == chess.PAWN and chess.square_rank(target) in (0,7) else None
        b.push(chess.Move(chosen, target, promotion=promo))
        side = b.turn
    for i in range(len(gain)-2, -1, -1):
        gain[i] = -max(-gain[i], gain[i+1])
    return gain[0]

def _check_stop():
    if _stop or (_stop_event is not None and _stop_event.is_set()) or (_deadline is not None and time.monotonic() >= _deadline):
        raise _SearchStopped

class _SearchStopped(Exception): pass

def quiescence(board, alpha, beta, ply=0):
    _stats.qnodes += 1
    _check_stop()
    terminal = _terminal(board, ply)
    if terminal is not None: return terminal
    in_check = board.is_check()
    if not in_check:
        stand = evaluate(board)
        if stand >= beta: return stand
        alpha = max(alpha, stand)
        moves = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]
        moves.sort(key=lambda m: (see(board,m), bool(m.promotion)), reverse=True)
    else:
        moves = list(board.legal_moves)
    if not moves: return -MATE + ply if in_check else alpha
    for move in moves:
        if not in_check and not move.promotion and see(board, move) < 0: continue
        board.push(move)
        try:
            score = -quiescence(board, -beta, -alpha, ply+1)
        finally:
            board.pop()
        if score >= beta: return score
        alpha = max(alpha, score)
    return alpha

def _ordered(board, moves, tt_move, ply):
    def key(m):
        if m == tt_move: return 10**7
        if board.is_capture(m) or m.promotion: return 1_000_000 + see(board,m) + (800 if m.promotion else 0)
        if ply < MAX_PLY and m == _killers[ply][0]: return 900_000
        if ply < MAX_PLY and m == _killers[ply][1]: return 800_000
        return _history.get((board.turn,m.from_square,m.to_square),0)
    return sorted(moves,key=key,reverse=True)

def alphabeta(board, depth, alpha, beta, ply=0, allow_null=True):
    _stats.nodes += 1
    _check_stop()
    terminal = _terminal(board, ply)
    if terminal is not None: return terminal
    if depth <= 0: return quiescence(board,alpha,beta,ply)
    alpha0, beta0 = alpha, beta
    key = _tt_key(board)
    # Polyglot keys omit the halfmove clock and repetition history. Avoid
    # reusing scores where either can change the draw status.
    tt_safe = _tt_safe(board,depth)
    entry = _probe_tt(key) if tt_safe else None
    tt_move = entry.move if entry else None
    if entry and entry.depth >= depth:
        _stats.tt_hits += 1
        tt_score=score_from_tt(entry.score,ply)
        if entry.flag == EXACT: return tt_score
        if entry.flag == LOWERBOUND: alpha = max(alpha,tt_score)
        else: beta = min(beta,tt_score)
        if alpha >= beta: return tt_score
    in_check = board.is_check()
    if allow_null and depth >= 3 and not in_check and board.halfmove_clock<90 and board.occupied_co[board.turn].bit_count() > 5 and any(board.pieces(pt,board.turn) for pt in (chess.KNIGHT,chess.BISHOP,chess.ROOK,chess.QUEEN)):
        board.push(chess.Move.null())
        try:
            score = -alphabeta(board,depth-3,-beta,-beta+1,ply+1,False)
        finally:
            board.pop()
        if score >= beta: return score
    moves = _ordered(board,list(board.legal_moves),tt_move,ply)
    if not moves: return -MATE + ply if in_check else 0
    best, best_move = -INF, None
    for i,move in enumerate(moves):
        capture = board.is_capture(move)
        promotion = move.promotion is not None
        board.push(move)
        try:
            gives_check = board.is_check()
            child_depth = depth - 1 + int(in_check and depth <= 3)
            reducible = i >= 4 and depth >= 3 and not capture and not promotion and not gives_check and not in_check
            if i == 0:
                score = -alphabeta(board,child_depth,-beta,-alpha,ply+1)
            else:
                d = child_depth - int(reducible)
                score = -alphabeta(board,d,-alpha-1,-alpha,ply+1)
                if score > alpha and reducible:
                    score = -alphabeta(board,child_depth,-alpha-1,-alpha,ply+1)
                if score > alpha and score < beta:
                    score = -alphabeta(board,child_depth,-beta,-alpha,ply+1)
        finally:
            board.pop()
        if score > best: best,best_move = score,move
        alpha = max(alpha,score)
        if alpha >= beta:
            _stats.beta_cutoffs += 1
            if not capture and not promotion and ply < MAX_PLY:
                if move != _killers[ply][0]: _killers[ply][1],_killers[ply][0] = _killers[ply][0],move
                h=(board.turn,move.from_square,move.to_square); _history[h]=min(1_000_000,_history.get(h,0)+depth*depth)
            break
    flag = UPPERBOUND if best <= alpha0 else LOWERBOUND if best >= beta0 else EXACT
    if tt_safe:
        _store_tt(key,TTEntry(depth,flag,score_to_tt(best,ply),best_move,_generation))
    return best

def _tt_safe(board,depth):
    # A transposition key omits halfmove and repetition history. Keep a buffer
    # for the rule-50 boundary and avoid positions already repeated in history.
    return board.halfmove_clock + depth + 8 < 100 and not board.is_repetition(2)

def search_root(board, depth, alpha=-INF, beta=INF):
    alpha0,beta0=alpha,beta
    key=_tt_key(board)
    entry=_probe_tt(key) if _tt_safe(board,depth) else None
    moves=_ordered(board,list(board.legal_moves),entry.move if entry else None,0)
    if not moves: return None,_terminal(board,0) or 0
    best,best_move=-INF,None
    for index,move in enumerate(moves):
        _check_stop(); board.push(move)
        try:
            if index==0:
                score=-alphabeta(board,depth-1,-beta,-alpha,1)
            else:
                score=-alphabeta(board,depth-1,-alpha-1,-alpha,1)
                if score>alpha and score<beta:
                    score=-alphabeta(board,depth-1,-beta,-alpha,1)
        finally:
            board.pop()
        if score>best:best,best_move=score,move
        alpha=max(alpha,score)
        if alpha>=beta:break
    if _tt_safe(board,depth):
        flag=UPPERBOUND if best<=alpha0 else LOWERBOUND if best>=beta0 else EXACT
        _store_tt(key,TTEntry(depth,flag,score_to_tt(best,0),best_move,_generation))
    return best_move,best

def find_best_move(board, max_depth=4, time_limit=None, return_info=False, stop_event=None):
    global _stats,_deadline,_stop,_stop_event,_generation
    call_start=time.monotonic();_stats=SearchStats();_deadline=None;_stop=False
    _stop_event=stop_event
    _generation+=1
    _killers[:]=[[None,None] for _ in range(MAX_PLY)]; _history.clear()
    best=next(iter(board.legal_moves),None)
    if time_limit is not None and best is not None and (stop_event is None or not stop_event.is_set()):
        # Load/check the optional model before starting the player's clock.
        # Otherwise a first-use torch deserialization can overshoot short limits.
        from neural import try_evaluate
        try_evaluate(board)
    start=time.monotonic();_stats.startup_elapsed=start-call_start
    _deadline=start+max(0.0,time_limit) if time_limit is not None else None
    best_score=0
    for depth in range(1,max(1,max_depth)+1):
        try:
            if depth<4 or _stats.depth==0:
                move,score=search_root(board,depth)
            else:
                delta=35
                alpha=max(-INF,best_score-delta);beta=min(INF,best_score+delta)
                while True:
                    move,score=search_root(board,depth,alpha,beta)
                    if score<=alpha:
                        beta=alpha;alpha=max(-INF,score-delta)
                    elif score>=beta:
                        alpha=beta;beta=min(INF,score+delta)
                    else:
                        break
                    delta=min(INF,delta*2)
        except _SearchStopped:break
        if move is not None: best,best_score=move,score
        _stats.depth=depth; _stats.pv=[best] if best else []
    _stats.search_elapsed=time.monotonic()-start
    _stats.elapsed=time.monotonic()-call_start
    if return_info:return best,best_score,_stats
    return best

def stop_search():
    global _stop
    _stop=True
    if _stop_event is not None:
        _stop_event.set()
