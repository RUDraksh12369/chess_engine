"""Human versus engine command line interface."""
import argparse
import chess
import engine

def main():
    parser=argparse.ArgumentParser(description='Python chess engine')
    parser.add_argument('--depth',type=int,default=4)
    parser.add_argument('--time',type=float,default=None,help='engine time limit in seconds')
    parser.add_argument('--black',action='store_true',help='play Black; engine plays White')
    parser.add_argument('--no-book',action='store_true')
    args=parser.parse_args(); board=chess.Board(); human=chess.BLACK if args.black else chess.WHITE
    print('Chess engine. Enter SAN/UCI, undo, restart, or q.')
    while True:
        print(board,'\n')
        if board.is_game_over(claim_draw=True):
            print('Game over:',board.result(claim_draw=True))
            cmd=input('Type restart or q: ').strip().lower()
            if cmd=='restart':board.reset();continue
            break
        if board.turn==human:
            raw=input('Your move: ').strip()
            if raw.lower() in ('q','quit','exit'):break
            if raw.lower()=='undo':
                if board.move_stack: board.pop()
                if board.move_stack and board.turn!=human: board.pop()
                continue
            if raw.lower()=='restart':board.reset();continue
            try:
                move=board.parse_san(raw)
            except ValueError:
                try: move=chess.Move.from_uci(raw)
                except ValueError: move=None
                if move not in board.legal_moves: print('Invalid or illegal move.');continue
        else:
            move,score,info=engine.find_move(board,args.depth,args.time,not args.no_book,True)
            if move is None:continue
            print(f'Engine: {board.san(move)} ({move.uci()})')
            if info: print(f'depth {info.depth} score {score} nodes {info.nodes} qnodes {info.qnodes} nps {int((info.nodes+info.qnodes)/max(info.search_elapsed,1e-9))} time {info.elapsed:.3f}s startup {info.startup_elapsed:.3f}s')
        board.push(move)

if __name__=='__main__':main()
