import chess
import pytest
torch=pytest.importorskip('torch',reason='optional neural tests require PyTorch')
from neural import INPUT_SIZE,build_model,encode_board,load_model,neural_score,reset_model_cache,try_evaluate
from eval import evaluate

def test_encoder_is_stable_and_does_not_mutate_board():
    b=chess.Board();before=b.fen();x=encode_board(b)
    assert x.shape==(INPUT_SIZE,) and x[768].item()==1
    assert x.sum().item()==33
    assert b.fen()==before

def test_checkpoint_load_and_inference(tmp_path,monkeypatch):
    reset_model_cache()
    path=tmp_path/'model.pt';model=build_model();torch.save({'state_dict':model.state_dict(),'epoch':1},path)
    loaded=load_model(path);b=chess.Board();before=b.fen()
    a=neural_score(b,loaded);assert a==neural_score(b,loaded);assert b.fen()==before
    monkeypatch.setenv('CHESS_NN_CHECKPOINT',str(path));monkeypatch.setenv('CHESS_DEVICE','cpu')
    assert evaluate(b)==a

def test_missing_checkpoint_falls_back(monkeypatch):
    reset_model_cache()
    monkeypatch.setenv('CHESS_NN_CHECKPOINT','missing-model-file.pt')
    b=chess.Board();assert isinstance(evaluate(b),int)

def test_corrupt_checkpoint_falls_back_once(tmp_path,monkeypatch,capsys):
    reset_model_cache();path=tmp_path/'corrupt.pt';path.write_bytes(b'not a torch checkpoint')
    monkeypatch.setenv('CHESS_NN_CHECKPOINT',str(path));monkeypatch.setenv('CHESS_NN_WARN','1')
    b=chess.Board();before=b.fen()
    assert isinstance(evaluate(b),int);first=capsys.readouterr().err
    assert isinstance(evaluate(b),int);second=capsys.readouterr().err
    assert 'classical evaluation' in first and second=='' and b.fen()==before

def test_incompatible_checkpoint_falls_back(tmp_path,monkeypatch):
    reset_model_cache();model=build_model();state=model.state_dict();state['0.weight']=torch.zeros((1,1))
    path=tmp_path/'wrong_shape.pt';torch.save({'state_dict':state,'input_size':INPUT_SIZE},path)
    monkeypatch.setenv('CHESS_NN_CHECKPOINT',str(path))
    assert isinstance(evaluate(chess.Board()),int)

def test_incorrect_checkpoint_structure_falls_back(tmp_path,monkeypatch):
    reset_model_cache();path=tmp_path/'wrong_structure.pt';torch.save({'weights':{}},path)
    monkeypatch.setenv('CHESS_NN_CHECKPOINT',str(path))
    assert isinstance(evaluate(chess.Board()),int)

def test_cuda_load_or_fallback(tmp_path,monkeypatch):
    reset_model_cache();path=tmp_path/'cpu.pt';torch.save({'state_dict':build_model().state_dict(),'input_size':INPUT_SIZE},path)
    monkeypatch.setenv('CHESS_NN_CHECKPOINT',str(path));monkeypatch.setenv('CHESS_DEVICE','cuda')
    if torch.cuda.is_available():
        model=load_model(path,'cuda')
        assert next(model.parameters()).device.type=='cuda'
        assert isinstance(neural_score(chess.Board(),model),int)
    else:
        with pytest.raises(RuntimeError):load_model(path,'cuda')
        assert isinstance(evaluate(chess.Board()),int)

def test_unpickling_error_is_classical_fallback(tmp_path,monkeypatch):
    reset_model_cache();path=tmp_path/'polyglot-like.pt';path.write_bytes(b'\x00\x01invalid serialized state')
    monkeypatch.setenv('CHESS_NN_CHECKPOINT',str(path))
    assert isinstance(try_evaluate(chess.Board()),type(None))
    assert isinstance(evaluate(chess.Board()),int)

def test_unsupported_device_falls_back(tmp_path,monkeypatch):
    reset_model_cache();path=tmp_path/'model.pt';torch.save({'state_dict':build_model().state_dict()},path)
    monkeypatch.setenv('CHESS_NN_CHECKPOINT',str(path));monkeypatch.setenv('CHESS_DEVICE','mps')
    assert isinstance(evaluate(chess.Board()),int)
