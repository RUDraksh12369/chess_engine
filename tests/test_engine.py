import chess
import pytest
from eval import evaluate
from search import find_best_move, see

@pytest.mark.parametrize('depth,nodes',[(1,20),(2,400),(3,8902),(4,197281)])
def test_start_perft(depth,nodes):
    def perft(b,d):
        if d==0:return 1
        n=0
        for m in list(b.legal_moves):b.push(m);n+=perft(b,d-1);b.pop()
        return n
    assert perft(chess.Board(),depth)==nodes

K = 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1'
@pytest.mark.parametrize('depth,nodes',[(1,48),(2,2039),(3,97862)])
def test_kiwipete_perft(depth,nodes):
    def perft(b,d):
        if d==0:return 1
        n=0
        for m in list(b.legal_moves):b.push(m);n+=perft(b,d-1);b.pop()
        return n
    assert perft(chess.Board(K),depth)==nodes

def test_evaluation_color_symmetry():
    b=chess.Board(); b.push_san('e4'); original=evaluate(b)
    mirrored=b.mirror()
    assert evaluate(mirrored)==original

def test_evaluation_side_to_move():
    b=chess.Board(); white=evaluate(b); b.push_san('e4')
    assert evaluate(b)==evaluate(b.mirror())
    assert abs(white)<100

def test_search_move_legal_and_black():
    for b in (chess.Board(),chess.Board('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1')):
        m=find_best_move(b,2); assert m in b.legal_moves

def test_time_limit_keeps_board_unchanged():
    b=chess.Board(); before=b.fen()
    move,_,info=find_best_move(b,20,time_limit=0.02,return_info=True)
    assert move in b.legal_moves
    assert b.fen()==before
    assert info.elapsed < 1

def test_mate_and_stalemate():
    mate=chess.Board('7k/6Q1/6K1/8/8/8/8/8 b - - 0 1')
    stale=chess.Board('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1')
    assert evaluate(mate)<-90000; assert evaluate(stale)==0
    assert find_best_move(mate,2) is None

def test_see_capture_and_losing_capture():
    b=chess.Board('4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1')
    assert see(b,chess.Move.from_uci('e4d5'))>=100
    bad=chess.Board('3rk3/8/8/3p4/4Q3/8/8/4K3 w - - 0 1')
    assert see(bad,chess.Move.from_uci('e4d5'))<0

def test_see_excludes_pinned_recapture_and_keeps_checking_recapture():
    pinned=chess.Board('4k3/4n3/8/3p4/4P3/8/8/4R1K1 w - - 0 1')
    before=pinned.fen();assert see(pinned,chess.Move.from_uci('e4d5'))>=100
    assert pinned.fen()==before
    checking=chess.Board('4k3/8/3q4/3p4/4P3/8/8/7K w - - 0 1')
    assert checking.is_legal(chess.Move.from_uci('e4d5'))
    assert see(checking,chess.Move.from_uci('e4d5'))==0

def test_see_xray_en_passant_and_promotion_capture():
    xray=chess.Board('3r3k/8/8/3p4/4P3/8/8/K7 w - - 0 1')
    assert see(xray,chess.Move.from_uci('e4d5'))==0
    ep=chess.Board('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1')
    assert see(ep,chess.Move.from_uci('e5d6'))==100
    promotion=chess.Board('r6k/1P6/8/8/8/8/8/7K w - - 0 1')
    assert see(promotion,chess.Move.from_uci('b7a8q'))==1300

def test_book_is_legal_and_disableable():
    import engine
    b=chess.Board(); assert engine.get_book_move(b,enabled=False) is None
    m=engine.get_book_move(b)
    assert m is None or m in b.legal_moves

def test_missing_book_falls_back(monkeypatch,tmp_path):
    import engine
    monkeypatch.setattr(engine,'BOOK_PATH',tmp_path/'absent.bin')
    assert engine.get_book_move(chess.Board()) is None
