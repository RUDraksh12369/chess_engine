import chess
import chess.polyglot
import search

def test_mate_score_tt_normalization_across_plies():
    positive=search.MATE-12
    negative=-search.MATE+12
    assert search.score_from_tt(search.score_to_tt(positive,5),2)==search.MATE-9
    assert search.score_from_tt(search.score_to_tt(negative,5),2)==-search.MATE+9
    assert search.score_from_tt(search.score_to_tt(321,5),2)==321

def test_tt_exact_lower_and_upper_bounds():
    board=chess.Board();key=search._tt_key(board)
    search.TT.clear();search._store_tt(key,search.TTEntry(4,search.EXACT,123,None))
    assert search.alphabeta(board,2,-1000,1000)==123
    search.TT.clear();search._store_tt(key,search.TTEntry(4,search.LOWERBOUND,10,None))
    assert search.alphabeta(board,2,0,5)==10
    search.TT.clear();search._store_tt(key,search.TTEntry(4,search.UPPERBOUND,-10,None))
    assert search.alphabeta(board,2,-5,0)==-10
    search.TT.clear()

def test_tt_capacity_and_depth_replacement(monkeypatch):
    monkeypatch.setattr(search,'TT_MAX_SIZE',2);search.TT.clear()
    search._store_tt('a',search.TTEntry(5,search.EXACT,1,None))
    search._store_tt('a',search.TTEntry(4,search.LOWERBOUND,2,None))
    assert search.TT['a'].score==1
    search._store_tt('b',search.TTEntry(1,search.UPPERBOUND,3,None))
    search._store_tt('c',search.TTEntry(1,search.UPPERBOUND,4,None))
    assert len(search.TT)==2 and 'a' not in search.TT
    search.TT.clear()

def test_tt_recently_used_entry_survives_fifo_eviction(monkeypatch):
    monkeypatch.setattr(search,'TT_MAX_SIZE',2);search.TT.clear()
    search._store_tt('a',search.TTEntry(1,search.EXACT,1,None))
    search._store_tt('b',search.TTEntry(1,search.EXACT,2,None))
    assert search._probe_tt('a') is not None
    search._store_tt('c',search.TTEntry(1,search.EXACT,3,None))
    assert 'a' in search.TT and 'b' not in search.TT
    search.TT.clear()

def test_tt_disabled_near_rule50_and_repetition():
    near=chess.Board('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 99 1')
    assert not search._tt_safe(near,1)
    repeated=chess.Board()
    for _ in range(2):
        for move in ('g1f3','g8f6','f3g1','f6g8'):
            repeated.push_uci(move)
    assert repeated.can_claim_threefold_repetition()
    assert search._terminal(repeated,0)==0
    assert not search._tt_safe(repeated,2)

def test_rule50_position_does_not_use_old_tt_entry():
    board=chess.Board('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 99 1')
    key=search._tt_key(board)
    search.TT.clear();search._store_tt(key,search.TTEntry(8,search.EXACT,500,None))
    assert search.alphabeta(board,4,-search.INF,search.INF)==0
    search.TT.clear()

def test_aspiration_iterative_search_matches_full_window_root():
    board=chess.Board();search.clear_tt()
    expected_move,expected_score=search.search_root(board,4)
    search.clear_tt()
    move,score,stats=search.find_best_move(board,4,return_info=True)
    assert move==expected_move and score==expected_score and stats.depth==4
