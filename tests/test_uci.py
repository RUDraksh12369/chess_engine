import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
import chess

ROOT=Path(__file__).resolve().parents[1]

class UciProcess:
    def __init__(self):
        env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
        self.proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'uci.py')],cwd=ROOT,env=env,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
        self.lines=queue.Queue()
        threading.Thread(target=self._read,daemon=True).start()
    def _read(self):
        for line in self.proc.stdout:self.lines.put(line.rstrip())
    def send(self,line):
        self.proc.stdin.write(line+'\n');self.proc.stdin.flush()
    def until(self,prefix,timeout=10):
        result=[];deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            try:line=self.lines.get(timeout=max(0.01,deadline-time.monotonic()))
            except queue.Empty:break
            result.append(line)
            if line.startswith(prefix):return result
        raise AssertionError(f'did not receive {prefix!r}; received {result}; stderr={self.proc.stderr.read() if self.proc.poll() is not None else ""}')
    def close(self):
        if self.proc.poll() is None:
            self.send('quit');self.proc.wait(timeout=5)

def test_uci_handshake_depth_movetime_stop_and_quit():
    p=UciProcess()
    try:
        p.send('uci');assert p.until('uciok')[-1]=='uciok'
        p.send('isready');assert p.until('readyok')[-1]=='readyok'
        p.send('setoption name OwnBook value false')
        p.send('position startpos');p.send('go depth 1')
        line=p.until('bestmove ')[-1];move=chess.Move.from_uci(line.split()[1]);assert move in chess.Board().legal_moves
        p.send('go movetime 30');line=p.until('bestmove ')[-1];assert chess.Move.from_uci(line.split()[1]) in chess.Board().legal_moves
        p.send('go depth 64');p.send('stop');line=p.until('bestmove ')[-1];assert chess.Move.from_uci(line.split()[1]) in chess.Board().legal_moves
    finally:p.close()
    assert p.proc.returncode==0

def test_uci_position_change_cancels_stale_search_and_resets():
    p=UciProcess()
    try:
        p.send('uci');p.until('uciok');p.send('setoption name OwnBook value false')
        p.send('position startpos');p.send('go depth 64');time.sleep(0.02)
        p.send('position startpos moves e2e4 e7e5');p.send('go depth 1')
        line=p.until('bestmove ')[-1];board=chess.Board();board.push_uci('e2e4');board.push_uci('e7e5')
        assert chess.Move.from_uci(line.split()[1]) in board.legal_moves
        # A second go supersedes the first and emits only the current request's move.
        p.send('go depth 64');time.sleep(0.02);p.send('go depth 1')
        line=p.until('bestmove ')[-1];assert chess.Move.from_uci(line.split()[1]) in board.legal_moves
        p.send('ucinewgame');p.send('isready');assert p.until('readyok')[-1]=='readyok'
        p.send('position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1');p.send('go depth 2')
        assert p.until('bestmove ')[-1]=='bestmove 0000'
        p.send('position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1');p.send('go depth 2')
        assert p.until('bestmove ')[-1]=='bestmove 0000'
    finally:p.close()
    assert p.proc.returncode==0
