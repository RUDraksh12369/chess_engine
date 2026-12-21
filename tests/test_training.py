import json
import sys
from pathlib import Path
import pytest
torch=pytest.importorskip('torch',reason='training tests require PyTorch')
import train
import selfplay
import generate_dataset
from data_utils import versioned_path

def write_rows(path,rows):
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')

def row(game,source='teacher',score=0,fen='rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'):
    return {'fen':fen,'score':score,'source':source,'label_type':'stockfish_cp' if source=='teacher' else 'game_result','game_id':game}

def test_versioned_path_preserves_existing_file(tmp_path):
    path=tmp_path/'teacher.jsonl';path.write_text('keep',encoding='utf-8')
    candidate=versioned_path(path)
    assert candidate.name=='teacher.v001.jsonl' and path.read_text(encoding='utf-8')=='keep'

def test_dataset_validation_and_game_group_split(tmp_path):
    path=tmp_path/'data.jsonl'
    write_rows(path,[row('game-a'),row('game-a','selfplay',20),row('game-b'),row('game-c'),{'fen':'bad','score':'nan'}])
    data=train.Positions([path]);assert len(data)==4 and data.invalid==1
    train_ids,val_ids,test_ids=train.split_groups(data,7)
    groups=lambda ids:{data.rows[i]['group'] for i in ids}
    assert groups(train_ids).isdisjoint(groups(val_ids))
    assert groups(train_ids).isdisjoint(groups(test_ids))
    assert groups(val_ids).isdisjoint(groups(test_ids))

def test_small_cpu_training_and_resume_preserve_prior_checkpoint(tmp_path,monkeypatch,capsys):
    data=tmp_path/'teacher.jsonl'
    positions=[
        'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
        'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
        'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2',
        'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
    ]
    write_rows(data,[row(f'g{i}',score=i*10,fen=fen) for i,fen in enumerate(positions)])
    out=tmp_path/'model.pt';out.write_bytes(b'preserve existing')
    monkeypatch.setattr(sys,'argv',['train.py','--data',str(data),'--output',str(out),'--epochs','1','--batch-size','2','--device','cpu'])
    train.main();first=tmp_path/'model.v001.pt';assert first.exists() and out.read_bytes()==b'preserve existing'
    assert 'train_loss=' in capsys.readouterr().out
    monkeypatch.setattr(sys,'argv',['train.py','--data',str(data),'--output',str(out),'--epochs','2','--batch-size','2','--device','cpu','--resume',str(first)])
    train.main();second=tmp_path/'model.v002.pt';assert second.exists()
    checkpoint=torch.load(second,map_location='cpu',weights_only=True)
    assert checkpoint['epoch']==2 and 'state_dict' in checkpoint

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA training needs a working CUDA PyTorch device')
def test_one_epoch_cuda_training(tmp_path,monkeypatch,capsys):
    data=tmp_path/'cuda-teacher.jsonl'
    positions=[
        'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
        'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
        'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2',
    ]
    write_rows(data,[row(f'cuda-{i}',score=i*5,fen=fen) for i,fen in enumerate(positions)])
    output=tmp_path/'cuda-model.pt'
    monkeypatch.setattr(sys,'argv',['train.py','--data',str(data),'--output',str(output),'--epochs','1','--batch-size','2','--device','cuda'])
    train.main();assert (tmp_path/'cuda-model.pt').exists()
    assert 'device=cuda' in capsys.readouterr().out

def test_selfplay_marks_unfinished_policy_and_versions_output(tmp_path,monkeypatch):
    out=tmp_path/'selfplay.jsonl'
    monkeypatch.setattr(sys,'argv',['selfplay.py','--games','1','--depth','1','--max-plies','1','--output',str(out),'--unfinished-policy','skip'])
    selfplay.main();assert out.exists() and out.read_text(encoding='utf-8')==''
    monkeypatch.setattr(sys,'argv',['selfplay.py','--games','1','--depth','1','--max-plies','1','--output',str(out),'--unfinished-policy','draw'])
    selfplay.main();version=tmp_path/'selfplay.v001.jsonl'
    row=json.loads(version.read_text(encoding='utf-8').strip())
    assert row['source']=='selfplay' and row['label_type']=='game_result'
    assert row['result']=='draw' and row['termination']=='max_plies_draw'
    assert out.read_text(encoding='utf-8')==''

def test_missing_stockfish_does_not_create_dataset(tmp_path,monkeypatch):
    out=tmp_path/'teacher.jsonl'
    monkeypatch.setattr(sys,'argv',['generate_dataset.py','--stockfish',str(tmp_path/'absent-stockfish.exe'),
        '--positions','1','--output',str(out)])
    with pytest.raises((OSError,RuntimeError)):
        generate_dataset.main()
    assert not out.exists()
