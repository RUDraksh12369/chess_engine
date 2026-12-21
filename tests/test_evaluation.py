import chess
import pytest
import eval as evaluation

def classical(monkeypatch):
    monkeypatch.setenv('CHESS_NN_CHECKPOINT','missing-eval-test.pt')

def test_material_and_side_to_move_perspective(monkeypatch):
    classical(monkeypatch)
    white=chess.Board('4k3/8/8/8/8/8/8/3QK3 w - - 0 1')
    black=white.copy();black.turn=chess.BLACK
    assert evaluation.evaluate(white)>800
    assert evaluation.evaluate(black)<-800

def test_game_phase_clamps_to_standard_maximum():
    assert evaluation._phase(chess.Board())==evaluation.MAX_PHASE
    endgame=chess.Board('4k3/8/8/8/8/8/8/4K3 w - - 0 1')
    assert evaluation._phase(endgame)==0

def test_doubled_and_isolated_pawns_score_below_connected(monkeypatch):
    classical(monkeypatch)
    doubled=chess.Board('4k3/8/8/8/8/P7/P7/4K3 w - - 0 1')
    connected=chess.Board('4k3/8/8/8/8/8/PP6/4K3 w - - 0 1')
    assert evaluation._pawn_score(doubled,chess.WHITE)<evaluation._pawn_score(connected,chess.WHITE)

def test_passed_pawn_advancement_bonus():
    advanced=chess.Board('7k/8/4P3/8/8/8/8/4K3 w - - 0 1')
    starting=chess.Board('7k/8/8/8/8/8/4P3/4K3 w - - 0 1')
    assert evaluation._pawn_score(advanced,chess.WHITE)>evaluation._pawn_score(starting,chess.WHITE)

def test_bishop_pair_bonus():
    pair=chess.Board('4k3/8/8/8/8/8/2B1B3/4K3 w - - 0 1')
    single=chess.Board('4k3/8/8/8/8/8/2B5/4K3 w - - 0 1')
    assert evaluation._bishop_pair_bonus(pair,chess.WHITE)==28
    assert evaluation._bishop_pair_bonus(single,chess.WHITE)==0

def test_rook_open_semi_open_and_seventh_rank():
    opened=chess.Board('4k3/R7/8/8/8/8/8/4K3 w - - 0 1')
    semi=chess.Board('4k3/R7/8/p7/8/8/8/4K3 w - - 0 1')
    blocked=chess.Board('4k3/R7/8/8/8/8/P7/4K3 w - - 0 1')
    assert evaluation._rook_activity(opened,chess.WHITE)==30
    assert evaluation._rook_activity(semi,chess.WHITE)==28
    assert evaluation._rook_activity(blocked,chess.WHITE)==18

def test_king_shield_exposure_and_endgame_activity():
    shielded=chess.Board('k7/8/8/8/8/8/3PPP2/4K3 w - - 0 1')
    exposed=chess.Board('k7/8/8/8/8/8/PPP5/4K3 w - - 0 1')
    assert evaluation._king_safety(shielded,chess.WHITE,24)>evaluation._king_safety(exposed,chess.WHITE,24)
    king_center=chess.Board('k7/8/8/8/8/8/8/4K3 w - - 0 1')
    king_edge=chess.Board('k7/8/8/8/8/8/8/K7 w - - 0 1')
    assert evaluation._king_safety(king_center,chess.WHITE,0)>evaluation._king_safety(king_edge,chess.WHITE,0)

def test_enemy_attack_reduces_king_safety():
    attacked=chess.Board('k7/8/8/8/8/4q3/8/4K3 w - - 0 1')
    quiet=chess.Board('k7/8/8/8/8/8/8/4K3 w - - 0 1')
    assert evaluation._king_safety(attacked,chess.WHITE,24)<evaluation._king_safety(quiet,chess.WHITE,24)
