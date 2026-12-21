"""Generate versioned result-labeled games with the existing engine search."""
import argparse
import json
from pathlib import Path
import chess
from data_utils import versioned_path
from search import find_best_move

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games',type=int,default=2);p.add_argument('--depth',type=int,default=2)
    p.add_argument('--time',type=float);p.add_argument('--output',default='data/selfplay.jsonl')
    p.add_argument('--max-plies',type=int,default=160)
    p.add_argument('--unfinished-policy',choices=('skip','draw'),default='skip')
    a=p.parse_args()
    if a.games<1 or a.depth<1 or a.max_plies<1:raise SystemExit('games/depth/max-plies must be positive')
    out=versioned_path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:
        for game in range(a.games):
            board=chess.Board();positions=[];engine_error=None
            while not board.is_game_over(claim_draw=True) and board.ply()<a.max_plies:
                positions.append((board.fen(),board.turn))
                move=find_best_move(board,a.depth,a.time)
                if move is None or move not in board.legal_moves:
                    engine_error=f'no legal move at ply {board.ply()}';break
                board.push(move)
            outcome=board.outcome(claim_draw=True)
            if engine_error:
                result='unknown';termination='engine_error';positions=[]
            elif outcome is not None:
                result=board.result(claim_draw=True);termination=outcome.termination.name.lower()
            else:
                result='draw';termination=f'max_plies_{a.unfinished_policy}'
                if a.unfinished_policy=='skip':positions=[]
            game_id=f'selfplay-{game:06d}'
            for fen,turn in positions:
                score=1000 if result=='1-0' and turn else -1000 if result=='1-0' else 1000 if result=='0-1' and not turn else -1000 if result=='0-1' else 0
                f.write(json.dumps({'fen':fen,'score':score,'source':'selfplay','label_type':'game_result',
                    'game_id':game_id,'result':result,'termination':termination})+'\n')
            print(f'game {game+1}/{a.games} result={result} termination={termination} plies={board.ply()} saved_positions={len(positions)}',flush=True)
    print(f'Saved self-play data to {out}')
if __name__=='__main__':main()
