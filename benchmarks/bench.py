"""Isolated fixed-depth or time-limited benchmark for this engine."""
import argparse
import os
import sys
import chess
import search

POSITIONS={
    'start':chess.STARTING_FEN,
    'middlegame':'r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2P1PN2/PP1NBPPP/R1BQ1RK1 w - - 2 8',
    'tactical':'rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8',
    'endgame':'8/5pk1/6p1/4r3/4P3/6P1/5K2/8 w - - 0 40',
    'high-branching':'R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 1 1',
}

def configure_evaluation(mode,checkpoint,device):
    if mode=='classical':
        os.environ['CHESS_NN_CHECKPOINT']='__classical_benchmark_no_model__.pt'
    elif mode=='neural':
        if not checkpoint:raise SystemExit('--checkpoint is required for --evaluation neural')
        os.environ['CHESS_NN_CHECKPOINT']=checkpoint
    if mode!='auto':os.environ['CHESS_DEVICE']=device
    from neural import reset_model_cache
    reset_model_cache()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation',choices=('classical','neural','auto'),default='classical')
    p.add_argument('--checkpoint');p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--time',type=float,nargs='+',default=[1,3,5,10],metavar='SECONDS')
    p.add_argument('--depth',type=int,help='run one fixed-depth benchmark instead of time limits')
    p.add_argument('--position',choices=tuple(POSITIONS),action='append')
    a=p.parse_args();configure_evaluation(a.evaluation,a.checkpoint,a.device)
    chosen=a.position or list(POSITIONS)
    print(f'evaluation={a.evaluation} device={a.device}\nposition\tlimit/depth\tcompleted\tsearch_nodes\tqnodes\ttotal_nodes\tNPS\tsearch_seconds\tstartup_seconds\ttotal_seconds\tmove\tscore\ttt_entries\ttt_shallow_bytes')
    for name in chosen:
        board=chess.Board(POSITIONS[name])
        if not board.is_valid():raise SystemExit(f'invalid benchmark FEN: {name}')
        limits=[('depth',a.depth)] if a.depth else [('time',v) for v in a.time]
        for kind,value in limits:
            search.clear_tt()
            if kind=='depth':move,score,stats=search.find_best_move(board,value,return_info=True)
            else:move,score,stats=search.find_best_move(board,128,time_limit=value,return_info=True)
            tt_size=sys.getsizeof(search.TT)+sum(sys.getsizeof(k)+sys.getsizeof(v) for k,v in search.TT.items())
            total=stats.nodes+stats.qnodes
            print(f'{name}\t{kind}={value}\t{stats.depth}\t{stats.nodes}\t{stats.qnodes}\t{total}\t{total/max(stats.search_elapsed,1e-9):.0f}\t{stats.search_elapsed:.3f}\t{stats.startup_elapsed:.3f}\t{stats.elapsed:.3f}\t{move}\t{score}\t{len(search.TT)}\t{tt_size}',flush=True)

if __name__=='__main__':main()
