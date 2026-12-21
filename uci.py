"""Serialized UCI protocol for the existing search engine."""
from dataclasses import dataclass, field
import sys
import threading
import chess
import engine
import search

@dataclass
class SearchRequest:
    stop_event: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False

class UCI:
    def __init__(self):
        self.board=chess.Board()
        self.book=True
        self.worker=None
        self.request=None
        self._lifecycle=threading.RLock()

    def output(self,s):
        print(s,flush=True)

    def _cancel_active(self,suppress_output):
        with self._lifecycle:
            request=self.request
            worker=self.worker
            if request is None or worker is None:
                return
            if suppress_output:
                request.cancelled=True
            request.stop_event.set()
        if worker is not threading.current_thread():
            worker.join()
        with self._lifecycle:
            if self.worker is worker:
                self.worker=None
                self.request=None

    def _score_text(self,score):
        if abs(score)>=search.MATE_THRESHOLD:
            plies=max(0,search.MATE-abs(score))
            mate=(plies+1)//2
            return f'mate {mate if score>0 else -mate}'
        return f'cp {score}'

    def go(self,args):
        # UCI clients should stop the old search before starting another. If
        # they don't, cancel and fully join it before touching shared search state.
        self._cancel_active(suppress_output=True)
        opts={}
        for i,t in enumerate(args):
            if t in ('depth','movetime','wtime','btime','winc','binc') and i+1<len(args):
                try:opts[t]=int(args[i+1])
                except ValueError:pass
        depth=max(1,min(128,opts.get('depth',64)))
        ms=opts.get('movetime')
        if ms is None and ('wtime' in opts or 'btime' in opts):
            remaining=max(1,opts.get('wtime' if self.board.turn else 'btime',1000))
            inc=opts.get('winc' if self.board.turn else 'binc',0)
            ms=max(1,min(remaining//20+inc*3//4,max(1,remaining-20)))
        limit=max(0.001,ms/1000) if ms is not None else None
        board_snapshot=self.board.copy(stack=True)
        request=SearchRequest()

        def run():
            try:
                move,score,info=engine.find_move(board_snapshot,depth,limit,self.book,True,stop_event=request.stop_event)
                if request.cancelled:
                    return
                if info:
                    pv=' '.join(m.uci() for m in info.pv)
                    self.output(f'info depth {info.depth} score {self._score_text(score)} nodes {info.nodes} nps {int((info.nodes+info.qnodes)/max(info.search_elapsed,1e-9))} time {int(info.elapsed*1000)} pv {pv}')
                self.output('bestmove '+(move.uci() if move else '0000'))
            except Exception as exc:
                if not request.cancelled:
                    self.output(f'info string search failed: {type(exc).__name__}: {exc}')
                    self.output('bestmove 0000')

        worker=threading.Thread(target=run,name='chess-search',daemon=False)
        with self._lifecycle:
            self.request=request;self.worker=worker
        worker.start()

    def _set_position(self,p):
        try:
            if len(p)<2:raise ValueError('missing position kind')
            idx=p.index('moves') if 'moves' in p else len(p)
            if p[1]=='startpos':
                b=chess.Board()
            elif p[1]=='fen':
                fields=p[2:idx]
                if len(fields)!=6:raise ValueError('FEN must contain six fields')
                b=chess.Board(' '.join(fields))
            else:
                raise ValueError('expected startpos or fen')
            for u in p[idx+1:]:
                m=chess.Move.from_uci(u)
                if m not in b.legal_moves:raise ValueError(f'illegal move {u}')
                b.push(m)
        except (ValueError,IndexError) as exc:
            self.output(f'info string invalid position: {exc}')
            return
        self._cancel_active(suppress_output=True)
        self.board=b

    def command(self,line):
        p=line.strip().split()
        if not p:return True
        c=p[0]
        if c=='uci':
            self.output('id name Rudraksh Python Chess')
            self.output('id author Rudraksh')
            self.output('option name OwnBook type check default true')
            self.output('uciok')
        elif c=='isready':
            from neural import try_evaluate
            try_evaluate(self.board)
            self.output('readyok')
        elif c=='ucinewgame':
            self._cancel_active(suppress_output=True)
            self.board.reset();search.clear_tt()
        elif c=='setoption':
            lowered=line.lower()
            if 'ownbook' in lowered:
                if 'value false' in lowered:self.book=False
                elif 'value true' in lowered:self.book=True
                else:self.output('info string OwnBook expects value true or false')
        elif c=='position':
            self._set_position(p)
        elif c=='go':
            self.go(p[1:])
        elif c=='stop':
            self._cancel_active(suppress_output=False)
        elif c=='quit':
            self._cancel_active(suppress_output=True)
            return False
        return True

    def loop(self):
        for line in sys.stdin:
            if not self.command(line):break

if __name__=='__main__':UCI().loop()
