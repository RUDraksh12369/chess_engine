"""Train the optional evaluator on versioned teacher/self-play JSONL files."""
import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
import chess
import torch
from torch.utils.data import Dataset,DataLoader,Subset,WeightedRandomSampler
from neural import build_model,encode_board
from data_utils import versioned_path

class Positions(Dataset):
    def __init__(self,paths):
        self.rows=[];self.invalid=0
        for path in paths:
            path=Path(path)
            with path.open(encoding='utf-8-sig') as f:
                for line_no,line in enumerate(f,1):
                    try:
                        row=json.loads(line);fen=row['fen'];score=float(row['score'])
                        board=chess.Board(fen)
                        if not board.is_valid() or not math.isfinite(score) or not -1000<=score<=1000:
                            raise ValueError('invalid board or score outside [-1000, 1000]')
                        source=row.get('source') or ('selfplay' if 'selfplay' in path.stem.lower() else 'unknown')
                        if source not in ('teacher','selfplay','unknown'):source='unknown'
                        game=row.get('game_id')
                        group=f'{path.resolve()}::{game}' if game is not None else f'{path.resolve()}::row-{line_no}'
                        self.rows.append({'fen':fen,'score':score,'source':source,'label_type':row.get('label_type','unspecified'),'group':group})
                    except (KeyError,TypeError,ValueError,json.JSONDecodeError):
                        self.invalid+=1
        if not self.rows:raise ValueError('No valid position records were found in the dataset files')
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        return encode_board(chess.Board(row['fen'])),torch.tensor([row['score']/1000],dtype=torch.float32)

def split_groups(data,seed,external_test=False):
    by_group=defaultdict(list)
    for i,row in enumerate(data.rows):by_group[row['group']].append(i)
    groups=list(by_group);random.Random(seed).shuffle(groups)
    if len(groups)==1:return list(range(len(data))),[],[]
    test_groups=[] if external_test else (groups[-max(1,len(groups)//10):] if len(groups)>=3 else [])
    remaining=[g for g in groups if g not in test_groups]
    val_groups=remaining[-max(1,len(remaining)//10):] if len(remaining)>=2 else []
    train_groups=[g for g in remaining if g not in val_groups]
    if not train_groups:train_groups=remaining[:1];val_groups=remaining[1:]
    flatten=lambda gs:[i for g in gs for i in by_group[g]]
    return flatten(train_groups),flatten(val_groups),flatten(test_groups)

def print_dataset_stats(name,data):
    counts=defaultdict(list)
    for row in data.rows:counts[row['source']].append(row['score'])
    parts=[]
    for source,scores in sorted(counts.items()):
        parts.append(f'{source}={len(scores)} rows ({min(scores):.0f}..{max(scores):.0f}, mean {statistics.fmean(scores):.1f} cp)')
    print(f'{name}: valid={len(data)} invalid={data.invalid}; '+('; '.join(parts)))

def average_loss(model,loader,loss_fn,device):
    if loader is None:return None
    model.eval();loss_sum=0;count=0
    with torch.inference_mode():
        for x,y in loader:
            x,y=x.to(device),y.to(device);loss_sum+=loss_fn(model(x),y).item()*len(x);count+=len(x)
    return loss_sum/max(1,count)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',nargs='+',required=True,help='one or more versioned JSONL datasets; pass teacher/self-play files together to mix them')
    p.add_argument('--test-data',nargs='+',help='optional held-out JSONL files, excluded from training')
    p.add_argument('--output',default='models/hybrid.pt')
    p.add_argument('--epochs',type=int,default=5);p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto');p.add_argument('--resume')
    p.add_argument('--selfplay-weight',type=float,default=0.1)
    p.add_argument('--seed',type=int,default=1);a=p.parse_args()
    if a.epochs<1 or a.batch_size<1 or a.selfplay_weight<=0:raise SystemExit('epochs/batch-size/selfplay-weight must be positive')
    random.seed(a.seed);torch.manual_seed(a.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(a.seed)
    device='cuda' if a.device=='cuda' or (a.device=='auto' and torch.cuda.is_available()) else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but PyTorch cannot access it')
    data=Positions(a.data);print_dataset_stats('training-source',data)
    train_ids,val_ids,internal_test_ids=split_groups(data,a.seed,external_test=bool(a.test_data))
    if a.test_data:
        test_data=Positions(a.test_data);print_dataset_stats('held-out-test',test_data)
        test_keys={' '.join(r['fen'].split()[:4]) for r in test_data.rows}
        overlap=[r['fen'] for r in data.rows if ' '.join(r['fen'].split()[:4]) in test_keys]
        if overlap:raise ValueError(f'{len(overlap)} position(s) overlap between training and held-out test data')
        test_ids=list(range(len(test_data)))
    else:
        test_data=data;test_ids=internal_test_ids
        if test_ids:print(f'internal held-out groups: {len(test_ids)} positions')
    val_loader=DataLoader(Subset(data,val_ids),batch_size=a.batch_size) if val_ids else None
    test_loader=DataLoader(Subset(test_data,test_ids),batch_size=a.batch_size) if test_ids else None
    train_subset=Subset(data,train_ids)
    source_counts=defaultdict(int)
    for i in train_ids:source_counts[data.rows[i]['source']]+=1
    sample_weights=[]
    for i in train_ids:
        row=data.rows[i];n=source_counts[row['source']]
        source_weight=a.selfplay_weight if row['source']=='selfplay' else 1.0
        sample_weights.append(source_weight/max(1,n))
    generator=torch.Generator().manual_seed(a.seed)
    sampler=WeightedRandomSampler(sample_weights,num_samples=len(train_subset),replacement=True,generator=generator)
    train_loader=DataLoader(train_subset,batch_size=a.batch_size,sampler=sampler)
    model=build_model().to(device);start=0;resume_state=None
    if a.resume:
        ckpt=torch.load(a.resume,map_location=device,weights_only=True)
        if not isinstance(ckpt,dict) or 'state_dict' not in ckpt:raise ValueError('resume checkpoint needs a state_dict')
        model.load_state_dict(ckpt['state_dict']);start=int(ckpt.get('epoch',0));resume_state=ckpt.get('optimizer_state')
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    if resume_state:opt.load_state_dict(resume_state)
    loss_fn=torch.nn.MSELoss();out=versioned_path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    print(f'train={len(train_ids)} validation={len(val_ids)} test={len(test_ids)} device={device} output={out}')
    for epoch in range(start,a.epochs):
        model.train();loss_sum=0;sample_count=0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y);loss.backward();opt.step()
            loss_sum+=loss.item()*len(x);sample_count+=len(x)
        train_loss=loss_sum/max(1,sample_count)
        val_loss=average_loss(model,val_loader,loss_fn,device)
        test_loss=average_loss(model,test_loader,loss_fn,device)
        torch.save({'state_dict':model.cpu().state_dict(),'optimizer_state':opt.state_dict(),
            'epoch':epoch+1,'input_size':769,'format_version':1},out);model.to(device)
        print(f'epoch {epoch+1}/{a.epochs} train_loss={train_loss:.6f} validation_loss={val_loss if val_loss is not None else "n/a"} test_loss={test_loss if test_loss is not None else "n/a"} checkpoint={out}',flush=True)
if __name__=='__main__':main()
