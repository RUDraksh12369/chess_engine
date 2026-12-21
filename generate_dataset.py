"""Create validated, versioned Stockfish-labeled FEN/score JSONL data."""
import argparse
import json
import random
import statistics
from pathlib import Path
import chess
import chess.engine
from data_utils import versioned_path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stockfish',required=True,help='path/name of an installed UCI Stockfish executable')
    p.add_argument('--positions',type=int,default=1000)
    p.add_argument('--output',default='data/teacher.jsonl')
    p.add_argument('--depth',type=int,default=8)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--max-ply',type=int,default=50)
    a=p.parse_args()
    if a.positions<1 or a.depth<1 or a.max_ply<0:raise SystemExit('positions/depth must be positive and max-ply non-negative')
    out=versioned_path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    rng=random.Random(a.seed);scores=[];seen=set();duplicates=0;invalid=0;written=0
    # Resolve the engine before opening the output so missing Stockfish does not
    # leave an empty dataset artifact behind.
    with chess.engine.SimpleEngine.popen_uci(a.stockfish) as sf:
        with out.open('x',encoding='utf-8') as f:
            for i in range(a.positions):
                board=chess.Board()
                for _ in range(rng.randint(0,a.max_ply)):
                    if board.is_game_over():break
                    board.push(rng.choice(list(board.legal_moves)))
                if board.is_game_over() or not board.is_valid():invalid+=1;continue
                # Ignore move counters for practical duplicate detection while
                # retaining turn, castling rights and en-passant state.
                key=' '.join(board.fen().split()[:4])
                if key in seen:duplicates+=1;continue
                seen.add(key)
                info=sf.analyse(board,chess.engine.Limit(depth=a.depth))
                score=info['score'].pov(board.turn).score(mate_score=10000)
                if score is None:invalid+=1;continue
                score=max(-1000,min(1000,int(score)))
                f.write(json.dumps({'fen':board.fen(),'score':score,'source':'teacher','label_type':'stockfish_cp','game_id':f'teacher-{i:08d}'})+'\n')
                scores.append(score);written+=1
                if written%25==0:print(f'positions {written}/{a.positions}',flush=True)
    print(json.dumps({'output':str(out),'requested':a.positions,'written':written,'duplicates':duplicates,'invalid_or_terminal':invalid,
        'score_min':min(scores) if scores else None,'score_max':max(scores) if scores else None,
        'score_mean':round(statistics.fmean(scores),2) if scores else None,'seed':a.seed,'depth':a.depth}))
if __name__=='__main__':main()
