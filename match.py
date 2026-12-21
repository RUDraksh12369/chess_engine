"""Play reproducible matches against an external UCI opponent (for example Stockfish)."""
import argparse
import json
import os
import statistics
from pathlib import Path
import chess
import chess.engine
from data_utils import versioned_path
import engine as own_engine
from neural import reset_model_cache

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--opponent',required=True,help='external UCI engine executable; Stockfish is supported as an opponent')
    p.add_argument('--games',type=int,default=10);p.add_argument('--depth',type=int,default=4)
    p.add_argument('--time',type=float,default=1.0,help='fixed time in seconds per move for both engines')
    p.add_argument('--opening-pgn',help='optional PGN file; games are cycled in order')
    p.add_argument('--opening-plies',type=int,default=0)
    p.add_argument('--evaluation',choices=('classical','neural'),default='classical')
    p.add_argument('--checkpoint');p.add_argument('--output',default='matches/match.jsonl')
    a=p.parse_args()
    if a.games<1 or a.depth<1 or a.time<=0 or a.opening_plies<0:raise SystemExit('games/depth/time must be positive; opening-plies non-negative')
    if a.evaluation=='neural' and not a.checkpoint:raise SystemExit('--checkpoint is required for neural matches')
    if a.evaluation=='classical':os.environ['CHESS_NN_CHECKPOINT']='__classical_match_no_model__.pt'
    else:os.environ['CHESS_NN_CHECKPOINT']=str(Path(a.checkpoint).resolve())
    os.environ['CHESS_DEVICE']='cpu';reset_model_cache()
    openings=[]
    if a.opening_pgn:
        import chess.pgn
        with open(a.opening_pgn,encoding='utf-8-sig') as f:
            while game:=chess.pgn.read_game(f):
                board=game.board()
                for i,move in enumerate(game.mainline_moves()):
                    if i>=a.opening_plies:break
                    board.push(move)
                openings.append(board)
        if not openings:raise SystemExit('opening PGN contained no games')
    out=versioned_path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    wins=draws=losses=white_wins=white_draws=white_losses=black_wins=black_draws=black_losses=0;plies=[];engine_nodes=0;engine_seconds=0.0
    limit=chess.engine.Limit(time=a.time)
    with chess.engine.SimpleEngine.popen_uci(a.opponent) as opponent,out.open('x',encoding='utf-8') as f:
        opponent.ping()
        for game_index in range(a.games):
            board=(openings[game_index%len(openings)].copy(stack=True) if openings else chess.Board())
            own_color=chess.WHITE if game_index%2==0 else chess.BLACK
            moves=[];own_elapsed=0.0;own_nodes=0
            while not board.is_game_over(claim_draw=True):
                if board.turn==own_color:
                    move,_,stats=own_engine.find_move(board,a.depth,a.time,use_book=False,return_info=True)
                    if stats:own_elapsed+=stats.elapsed;own_nodes+=stats.nodes+stats.qnodes
                    if move is None or move not in board.legal_moves:raise RuntimeError(f'engine returned illegal/no move at ply {board.ply()}')
                else:
                    move=opponent.play(board,limit).move
                    if move not in board.legal_moves:raise RuntimeError(f'opponent returned illegal move {move}')
                moves.append(move.uci());board.push(move)
            outcome=board.outcome(claim_draw=True);result=board.result(claim_draw=True)
            won=(result=='1-0' and own_color) or (result=='0-1' and not own_color)
            lost=(result=='0-1' and own_color) or (result=='1-0' and not own_color)
            if won:wins+=1
            elif lost:losses+=1
            else:draws+=1
            if own_color:
                if result=='1-0':white_wins+=1
                elif result=='0-1':white_losses+=1
                else:white_draws+=1
            else:
                if result=='0-1':black_wins+=1
                elif result=='1-0':black_losses+=1
                else:black_draws+=1
            plies.append(board.ply());engine_nodes+=own_nodes;engine_seconds+=own_elapsed
            row={'game':game_index+1,'engine_color':'white' if own_color else 'black','result':result,
                'termination':outcome.termination.name.lower() if outcome else 'unknown','plies':board.ply(),
                'moves_uci':moves,'time_per_move_seconds':a.time,'engine_depth':a.depth,
                'evaluation':a.evaluation,'checkpoint':a.checkpoint,'opponent':a.opponent,
                'engine_search_nodes':own_nodes,'engine_search_seconds':round(own_elapsed,3)}
            f.write(json.dumps(row)+'\n');print(f"game {game_index+1}/{a.games} color={row['engine_color']} result={result} termination={row['termination']} plies={board.ply()}",flush=True)
    total=max(1,wins+draws+losses)
    print(json.dumps({'output':str(out),'games':total,'wins':wins,'draws':draws,'losses':losses,
        'win_rate_score':round((wins+draws/2)/total,4),'white_engine_wins':white_wins,
        'white_engine_draws':white_draws,'white_engine_losses':white_losses,'black_engine_wins':black_wins,
        'black_engine_draws':black_draws,'black_engine_losses':black_losses,
        'average_plies':round(statistics.fmean(plies),2),'engine_nodes':engine_nodes,
        'engine_search_seconds':round(engine_seconds,2),'time_per_move_seconds':a.time,
        'depth':a.depth,'evaluation':a.evaluation}))
if __name__=='__main__':main()
